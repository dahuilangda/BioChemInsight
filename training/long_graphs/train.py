import argparse
import csv
import hashlib
import json
import random
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.notation import sequence_text
from utils.MolNexTR.components import decode_limits
from utils.MolNexTR.model import MolnextrModel, resize_small_image_to_long_edge
from utils.MolNexTR.models.decoder import LongContext
from utils.MolNexTR.tokenization import PAD_ID, UNK_ID
from utils.MolNexTR.utils import FORMAT_INFO


def configure_length(model, max_tokens):
    if max_tokens is not None:
        if max_tokens < 1:
            raise ValueError('Expected a positive token limit')
        model._args.chartok_max_len = max_tokens
    return decode_limits(model._args)


def prepare(model, row, *, syntax_atoms=None, with_points=False):
    raw = Path(row['file_path']).read_bytes()
    if row.get('sha256') and hashlib.sha256(raw).hexdigest() != row['sha256']:
        raise ValueError(row['file_path'])
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(row['file_path'])
    image = resize_small_image_to_long_edge(image, model.preprocess_long_edge)
    points = np.asarray(json.loads(row['node_coords'])).reshape(-1, 2)
    data = model.transform(image=image, keypoints=points * image.shape[1::-1])
    coords = np.asarray(data['keypoints']) / model._args.input_size
    if not np.all((coords >= 0) & (coords <= 1)):
        raise ValueError(row['file_path'])
    labels, indices = model.tokenizer['chartok_coords'].smiles_to_sequence(
        sequence_text(row), coords, syntax_atoms=syntax_atoms)
    max_tokens, max_atoms = decode_limits(model._args)
    if len(indices) != len(points) or UNK_ID in labels or len(labels) > max_tokens or len(indices) > max_atoms:
        raise ValueError(row['file_path'])
    edges = torch.zeros(len(indices), len(indices), dtype=torch.long)
    for i, j, bond in json.loads(row['edges']):
        if not (0 <= i < len(indices) and 0 <= j < len(indices) and i != j and 1 <= bond <= 6):
            raise ValueError(row['file_path'])
        edges[i, j] = bond
        edges[j, i] = bond if bond <= 4 else 11 - bond
    targets = torch.tensor(labels), torch.tensor(indices), edges
    if with_points:
        targets += (torch.as_tensor(coords, dtype=torch.float32),)
    return data['image'], targets


@torch.no_grad()
def encode(model, path):
    samples = []
    with path.open() as stream:
        for rows in batched(csv.DictReader(stream), 16):
            images, targets = zip(*(prepare(model, row) for row in rows))
            features, _ = model.encoder(torch.stack(images).cuda())
            samples.extend((f.cpu(), *target) for f, target in zip(features, targets, strict=True))
    if not samples:
        raise ValueError('Empty training set')
    return samples


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def adjacent_coordinates(targets, predictions, tokenizer):
    if not tokenizer.sep_xy:
        raise ValueError('Separate coordinate tokens required')
    start = tokenizer.offset
    boundary = start + tokenizer.maxx
    end = boundary + tokenizer.maxy
    x = (targets >= start) & (targets < boundary) & (predictions >= start) & (predictions < boundary)
    y = (targets >= boundary) & (targets < end) & (predictions >= boundary) & (predictions < end)
    return (x | y) & (targets - predictions).abs().eq(1)


@torch.no_grad()
def coordinate_inputs(head, features, labels, probability, **context):
    with torch.autocast(features.device.type, enabled=torch.is_autocast_enabled(), cache_enabled=False):
        logits, targets, _ = head(features, labels, None, **context)
    predictions = logits.argmax(-1)
    adjacent = adjacent_coordinates(targets, predictions, head.tokenizer)
    replace = adjacent & (torch.rand(targets.shape, device=targets.device) < probability)
    inputs = labels.clone()
    inputs[:, 1:] = torch.where(replace, predictions, targets)
    return inputs


def supervised(decoder, batch, *, coordinate_sampling=0., local_features=None):
    features, tokens, positions, bonds = zip(*batch)
    labels = pad_sequence(tokens, batch_first=True, padding_value=PAD_ID).cuda()
    memory = torch.stack(features).cuda()
    head = decoder['chartok_coords']
    inputs = labels
    if coordinate_sampling:
        inputs = coordinate_inputs(head, memory, labels, coordinate_sampling, local_features=local_features)
    logits, _, hidden = head(memory, inputs, None, local_features=local_features)
    targets = labels[:, 1:]
    indices = pad_sequence(positions, batch_first=True).cuda()
    size = indices.shape[1]
    edges = torch.stack([
        F.pad(e, (0, size - len(e), 0, size - len(e)), value=-100) for e in bonds
    ]).cuda()
    scores = decoder['edges'](hidden, indices)['edges']
    weights = scores.new_tensor([0.01, 1, 1, 1, 1, 2, 2])
    return (F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=PAD_ID)
            + F.cross_entropy(scores, edges, weight=weights))


def train(args):
    torch.manual_seed(42)
    rng = random.Random(42)
    model = MolnextrModel(args.model, torch.device('cuda'))
    decoder = model.decoder.decoder
    transformer = decoder['chartok_coords'].decoder
    if transformer.long_context is not None:
        raise ValueError('Expected a base checkpoint')
    if not 0 < args.start < FORMAT_INFO['chartok_coords']['max_len']:
        raise ValueError('Invalid context start')
    args.output.mkdir(parents=True, exist_ok=False)
    samples = encode(model, args.data)
    metadata = dict(base=digest(args.model), data=digest(args.data), start=args.start,
                    examples=len(samples), epochs=args.epochs, lr=args.lr, seed=42)
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2))
    decoder.requires_grad_(False)
    transformer.long_context = torch.nn.ModuleList(
        LongContext(model._args.dec_hidden_size, args.start) for _ in transformer.transformer_layers
    ).cuda()
    config = dict(vars(model._args), long_context_start=args.start)
    encoder = model.encoder.cpu().state_dict()
    del model
    optimizer = torch.optim.AdamW(transformer.long_context.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        rng.shuffle(samples)
        losses = []
        for batch in batched(samples, 3):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = supervised(decoder, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(transformer.long_context.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        print(json.dumps(dict(epoch=epoch + 1, loss=np.mean(losses))), flush=True)
        state = {
            'encoder': encoder,
            'decoder': {f'decoder.{k}': v.cpu() for k, v in decoder.state_dict().items()},
            'args': config,
            'epoch': epoch + 1,
        }
        path = args.output / f'epoch-{epoch + 1}.pth'
        torch.save(state, path.with_suffix('.tmp'))
        path.with_suffix('.tmp').rename(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--start', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=0.0004)
    train(parser.parse_args())
