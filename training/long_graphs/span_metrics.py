import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.train import adjacent_coordinates, configure_length, digest, prepare
from utils.MolNexTR.components import get_edge_prediction
from utils.MolNexTR.model import MolnextrModel


def validate_series(rows):
    families = {}
    factors = defaultdict(set)
    for row in rows:
        key = row['source']
        identity = row['split'], row['SMILES'], row['a'], row['b']
        factor = float(row['factor'])
        if families.setdefault(key, identity) != identity:
            raise ValueError('Inconsistent structure or endpoints')
        if not np.isfinite(factor) or factor <= 0 or factor in factors[key]:
            raise ValueError('Invalid or duplicate factor')
        factors[key].add(factor)
    sets = {frozenset(values) for values in factors.values()}
    if len(sets) != 1 or any(1. not in values or len(values) < 2 for values in sets):
        raise ValueError('Expected matched series including the original length')


def score(row, target, tokens, edges, tokenizer):
    labels, indices, truth = target
    a, b = int(row['a']), int(row['b'])
    if not 0 <= min(a, b) < max(a, b) < len(indices) or not truth[a, b]:
        raise ValueError('Expected bonded endpoints')
    end = indices[max(a, b)].item()
    xy = labels[end - 1:end + 1]
    predicted = tokens[end - 2:end]
    hit = predicted.eq(xy) | adjacent_coordinates(xy, predicted, tokenizer)
    truth = truth.numpy()
    found = np.asarray(edges)
    if found.shape != truth.shape:
        raise ValueError('Inconsistent bond dimensions')
    return Counter(
        n=1, local_coord=int(hit.all()), connected=int(found[a, b] != 0),
        correct=int(found[a, b] == truth[a, b]),
        bonds=int(np.triu(truth != 0, 1).sum()),
        matched=int(np.triu((truth == found) & (truth != 0), 1).sum()),
        extra=int(np.triu((truth == 0) & (found != 0), 1).sum()),
        full=int(np.array_equal(np.triu(truth, 1), np.triu(found, 1))),
    )


@torch.inference_mode()
def evaluate(args):
    with args.data.open() as stream:
        rows = list(csv.DictReader(stream))
    validate_series(rows)
    model = MolnextrModel(args.model, torch.device(args.device))
    configure_length(model, args.max_tokens)
    decoder = model.decoder.decoder
    head = decoder['chartok_coords']
    if decoder['edges'].local_image is not None:
        raise ValueError('Expected a hidden-state bond head')
    size = args.batch if getattr(model._args, 'batch_invariant_embedding', False) else 1
    totals = defaultdict(Counter)
    with args.output.open('x') as output:
        for group in batched(rows, args.batch):
            images, targets = zip(*(prepare(model, row) for row in group))
            memory, layers = model.encoder(torch.stack(images).to(model.device))
            for start in range(0, len(group), size):
                sl = slice(start, start + size)
                labels = pad_sequence([r[0] for r in targets[sl]], batch_first=True)
                positions = pad_sequence([r[1] for r in targets[sl]], batch_first=True)
                logits, _, hidden = head(memory[sl], labels.to(model.device), None, local_features=layers[1][sl])
                scores = decoder['edges'](hidden, positions.to(model.device))['edges']
                probs = scores.movedim(1, -1).softmax(-1).cpu().numpy()
                tokens = logits.argmax(-1).cpu()
                for row, ref, token, prob in zip(group[sl], targets[sl], tokens, probs, strict=True):
                    n = len(ref[1])
                    edges, _ = get_edge_prediction(prob[:n, :n])
                    counts = score(row, ref, token, edges, head.tokenizer)
                    totals[row['factor']].update(counts)
                    print(json.dumps(dict(source=row['source'], factor=row['factor'], **counts)), file=output)
    print(json.dumps(dict(model=digest(args.model), data=digest(args.data), totals=totals)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('model', 'data', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--batch', type=int, default=6)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cpu')
    parser.add_argument('--max-tokens', type=int)
    evaluate(parser.parse_args())
