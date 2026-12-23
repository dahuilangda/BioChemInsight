import argparse
import csv
import json
import math
import random
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from training.long_graphs.train import digest
from utils.MolNexTR.model import MolnextrModel, resize_small_image_to_long_edge


def sample(model, row):
    path = Path(row['file_path'])
    if digest(path) != row['sha256']:
        raise ValueError(path)
    image = resize_small_image_to_long_edge(cv2.imread(str(path)), model.preprocess_long_edge)
    points = np.array(json.loads(row['node_coords'])) * image.shape[1::-1]
    data = model.transform(image=image, keypoints=points)
    xy = torch.tensor(data['keypoints']) / model._args.input_size
    if not ((xy >= 0) & (xy < 1)).all():
        raise ValueError(path)
    x, y = (xy * 96).long().T
    target = torch.zeros(96, 96)
    target[y, x] = 1
    return data['image'], target


def patches(features):
    batch, cells, channels = features.shape
    side = math.isqrt(cells)
    if side ** 2 != cells or 96 % side:
        raise ValueError(features.shape)
    vectors = F.layer_norm(features.float(), (channels,)).reshape(-1, channels)
    return F.pad(vectors, (0, 1), value=1.), 96 // side


def design(target, scale):
    return F.pixel_unshuffle(target[:, None], scale).movedim(1, -1).reshape(-1, scale ** 2)


def reconstruct(values, scale):
    side = 96 // scale
    grid = values.reshape(-1, side, side, scale ** 2).movedim(-1, 1)
    return F.pixel_shuffle(grid, scale).squeeze(1)


def batches(model, rows):
    for group in batched(rows, 8):
        images, targets = zip(*(sample(model, row) for row in group))
        _, layers = model.encoder(torch.stack(images).cuda())
        yield layers, torch.stack(targets).cuda()


def fit(model, rows, ridge):
    stats = {}
    for layers, targets in batches(model, rows):
        for layer in layers:
            x, scale = patches(layer)
            y = design(targets, scale)
            if scale not in stats:
                stats[scale] = [x.T @ x, x.T @ y, len(x)]
            else:
                a, b, count = stats[scale]
                a.addmm_(x.T, x)
                b.addmm_(x.T, y)
                stats[scale][2] = count + len(x)
    weights = {}
    for scale, (a, b, count) in stats.items():
        a.diagonal()[:-1].add_(ridge * count)
        weights[scale] = torch.linalg.solve(a, b)
    return weights


def calibrate(model, rows, weights):
    scores = {scale: [] for scale in weights}
    targets = []
    for layers, target in batches(model, rows):
        targets.append(target.flatten())
        for layer in layers:
            x, scale = patches(layer)
            scores[scale].append(reconstruct(x @ weights[scale], scale).flatten())
    truth = torch.cat(targets)
    thresholds = {}
    for scale, values in scores.items():
        ranked, order = torch.cat(values).sort(descending=True)
        predicted = torch.arange(1, len(order) + 1, device=truth.device)
        f1 = 2 * truth[order].cumsum(0) / (predicted + truth.sum())
        f1[:-1].masked_fill_(ranked[:-1] == ranked[1:], 0.)
        thresholds[scale] = ranked[f1.argmax()]
    return thresholds


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('train', type=Path)
    parser.add_argument('dev', type=Path)
    parser.add_argument('--count', type=int, default=1024)
    parser.add_argument('--ridge', type=float, default=0.001)
    parser.add_argument('--calibration', type=int, default=128)
    args = parser.parse_args()
    with args.train.open() as stream:
        pool = [row for row in csv.DictReader(stream) if len(json.loads(row['node_coords'])) >= 135]
    with args.dev.open() as stream:
        dev = list(csv.DictReader(stream))
    if {row['sha256'] for row in pool} & {row['sha256'] for row in dev}:
        raise ValueError('Overlapping images')
    if min(args.calibration, args.count) < 1 or not dev or args.ridge <= 0:
        raise ValueError('Expected positive sample counts, ridge and nonempty development set')
    subset = random.Random(130).sample(pool, args.count + args.calibration)
    train = subset[:args.count]
    model = MolnextrModel(args.model, torch.device('cuda'))
    weights = fit(model, train, args.ridge)
    thresholds = calibrate(model, subset[args.count:], weights)
    results = {scale: [] for scale in weights}
    totals = {scale: torch.zeros(3, device='cuda') for scale in weights}
    for layers, target in batches(model, dev):
        counts = target.sum((1, 2)).int().tolist()
        for layer in layers:
            x, scale = patches(layer)
            scores = reconstruct(x @ weights[scale], scale)
            detected = scores >= thresholds[scale]
            totals[scale] += torch.stack(((detected * target).sum(), detected.sum(), target.sum()))
            for truth, values, k in zip(target, scores, counts, strict=True):
                hits = truth.flatten()[values.flatten().topk(k).indices].sum()
                results[scale].append(float(hits) / k)
    for scale, values in results.items():
        hits, detections, positives = totals[scale].tolist()
        print(json.dumps(dict(side=96 // scale, count=len(values), recall_at_k=np.mean(values),
                              f1=2 * hits / (detections + positives), threshold=float(thresholds[scale]),
                              stderr=np.std(values, ddof=1) / math.sqrt(len(values)))))


if __name__ == '__main__':
    main()
