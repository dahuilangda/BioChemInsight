import argparse
import csv
import json
from collections import Counter
from itertools import batched

import cv2
import numpy as np
import torch
from rdkit import rdBase
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.evaluate import canonical
from training.long_graphs.train import adjacent_coordinates, prepare
from utils.MolNexTR.chemical import _convert_graph_to_smiles
from utils.MolNexTR.components import get_edge_prediction
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.tokenization import PAD_ID


def compare(expected, predicted):
    i, j = np.triu_indices(len(expected), 1)
    truth = expected[i, j]
    found = np.asarray(predicted)[i, j]
    counts = Counter(matrix_exact=int(np.array_equal(truth, found)))
    for name, mask in [('next', j == i + 1), ('branch', (j > i + 1) & (j <= i + 10)), ('far', j > i + 10)]:
        counts[name] = int(np.count_nonzero(mask & (truth != 0)))
        counts[name + '_incorrect'] = int(np.count_nonzero(mask & (truth != 0) & (truth != found)))
        counts[name + '_extra'] = int(np.count_nonzero(mask & (truth == 0) & (found != 0)))
    return counts


def permute_points(labels, refs, generator):
    altered = labels.clone()
    for i, ref in enumerate(refs):
        indices = ref[1]
        order = torch.randperm(len(indices), generator=generator)
        for axis in (-1, 0):
            altered[i, indices + axis] = labels[i, indices[order] + axis]
    return altered


def coordinate_errors(coords, truth, scale):
    delta = (coords - truth.to(coords.device)) * scale
    return dict(atoms=len(truth), distance=delta.norm(dim=-1).sum().item(),
                beyond_half=int((delta.abs() > .5).any(-1).sum()))


def measure(rows, refs, labels, hidden, tokenizer, graph, *, matrix_only=False, refinement=None, local=None):
    counts = Counter()
    for i, (row, (tokens, indices, edges, points)) in enumerate(zip(rows, refs, strict=True)):
        seq = tokenizer.sequence_to_smiles(labels[i, 1:len(tokens)].tolist())
        prediction = graph(hidden[i:i + 1], indices[None].to(hidden.device))
        scores = prediction['edges'][0].movedim(0, -1)
        predicted, _ = get_edge_prediction(scores.softmax(-1).cpu().numpy())
        counts.update(compare(edges.numpy(), predicted))
        if matrix_only:
            continue
        target = canonical(row['SMILES'])
        image = cv2.imread(row['file_path'])
        if not target or len(seq['coords']) != len(indices):
            raise ValueError(row['file_path'])
        coords = torch.tensor(seq['coords'], device=hidden.device)
        variants = {'': coords}
        if refinement is not None:
            variants['refined_'] = refinement(
                hidden[i:i + 1], indices[None], local[i:i + 1], coords[None], prediction['edges'])[0]
        for prefix, locations in variants.items():
            errors = coordinate_errors(locations, points, tokenizer.maxx - 1)
            counts.update({prefix + key: value for key, value in errors.items()})
            positions = locations.tolist() if prefix else seq['coords']
            for name, bonds in [('reference', edges.tolist()), ('predicted', predicted)]:
                smiles, _, ok, _ = _convert_graph_to_smiles(positions, seq['symbols'], bonds, image=image)
                counts[prefix + name] += int(ok and canonical(smiles) == target)
    return counts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('data')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    if args.batch < 2:
        parser.error('Permutation comparisons require at least two images per batch')
    device = torch.device(args.device)
    model = MolnextrModel(args.model, device)
    refinement = model.decoder.decoder['atom_refinement'] if 'atom_refinement' in model.decoder.decoder else None
    tokenizer = model.tokenizer['chartok_coords']
    decoder = model.decoder.decoder['chartok_coords']
    graph = model.decoder.decoder['edges']
    if graph.local_image is not None:
        raise ValueError('Expected a hidden-state bond head')
    generator = torch.Generator().manual_seed(113)
    results = {name: Counter() for name in ('clean', 'shifted', 'wrong_image', 'wrong_points', 'both')}
    changed = total = 0
    with open(args.data) as stream, rdBase.BlockLogs():
        for rows in batched(csv.DictReader(stream), args.batch):
            images, refs = zip(*(prepare(model, row, with_points=True) for row in rows))
            features, layers = model.encoder(torch.stack(images).to(device))
            labels = pad_sequence([r[0] for r in refs], batch_first=True, padding_value=PAD_ID).to(device)
            context = dict(refinement=refinement, local=layers[1])
            logits, targets, hidden = decoder(features, labels, None, local_features=layers[1])
            results['clean'].update(measure(rows, refs, labels, hidden, tokenizer, graph, **context))
            predicted = logits.argmax(-1)
            mask = adjacent_coordinates(targets, predicted, tokenizer)
            altered = labels.clone()
            altered[:, 1:] = torch.where(mask, predicted, targets)
            _, _, hidden = decoder(features, altered, None, local_features=layers[1])
            results['shifted'].update(measure(rows, refs, altered, hidden, tokenizer, graph, **context))
            if len(rows) < 2:
                raise ValueError('Image permutation requires at least two images per batch')
            swapped = features.roll(1, dims=0)
            shuffled = permute_points(labels, refs, generator)
            swapped_local = layers[1].roll(1, dims=0)
            for name, memory, local, sequence in [
                ('wrong_image', swapped, swapped_local, labels),
                ('wrong_points', features, layers[1], shuffled),
                ('both', swapped, swapped_local, shuffled),
            ]:
                _, _, hidden = decoder(memory, sequence, None, local_features=local)
                results[name].update(measure(rows, refs, labels, hidden, tokenizer, graph, matrix_only=True))
            changed += int(mask.sum())
            total += len(rows)
    for name in ('clean', 'shifted'):
        for prefix in ('', 'refined_'):
            counts = results[name]
            if counts[prefix + 'atoms']:
                counts[prefix + 'mean_distance'] = counts.pop(prefix + 'distance') / counts[prefix + 'atoms']
    print(json.dumps(dict(total=total, changed=changed, **results)))


if __name__ == '__main__':
    main()
