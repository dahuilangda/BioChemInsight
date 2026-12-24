import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.evaluate import canonical, read_image
from training.long_graphs.graph_metrics import align_atoms
from training.long_graphs.train import adjacent_coordinates, configure_length, digest, prepare
from utils.MolNexTR.components import get_edge_prediction
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.tokenization import PAD_ID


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


def endpoints(row, truth):
    a, b = int(row['a']), int(row['b'])
    if not 0 <= min(a, b) < max(a, b) < len(truth) or not truth[a, b]:
        raise ValueError('Expected bonded endpoints')
    return a, b


def decoded_score(row, target, truth, prediction, bins):
    a, b = endpoints(row, truth)
    match, *_ = align_atoms(target, prediction['chartok_coords'], bins)
    aligned = a in match and b in match
    bond = prediction['edges'][match[a]][match[b]] if aligned else 0
    return Counter(n=1, aligned=int(aligned), connected=int(bool(bond)), correct=int(bond == truth[a, b]))


def decode(model, group, targets):
    outputs = model.predict_images([read_image(row) for row in group], return_graph=True)
    tokenizer = model.tokenizer['chartok_coords']
    for row, (labels, indices, truth), output in zip(group, targets, outputs, strict=True):
        target = tokenizer.sequence_to_smiles(labels[1:].tolist())
        reference = canonical(row['SMILES'])
        if not reference or len(target['coords']) != len(indices):
            raise ValueError(row['file_path'])
        if 'decoded_graph' not in output:
            if output.get('predicted_smiles') or not output.get('quality_issues'):
                raise ValueError('Missing decoded graph without a rejection')
            stats = Counter(n=1, rejected=1, aligned=0, connected=0, correct=0, exact=0)
            reason = output['quality_issues'][0].partition(':')[0]
            stats[f'rejection/{reason}'] = 1
            yield stats
            continue
        stats = decoded_score(row, target, truth, output['decoded_graph'], model._args.coord_bins)
        stats['rejected'] = 0
        stats['exact'] = int(canonical(output['predicted_smiles']) == reference)
        yield stats


def score(row, target, tokens, edges, tokenizer):
    labels, indices, truth = target
    a, b = endpoints(row, truth)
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


def predict_endpoint(head, memory, local, prefixes, steps):
    tokenizer = head.tokenizer
    if not tokenizer.sep_xy or tokenizer.continuous_coords:
        raise ValueError('Expected separate coordinate tokens')
    context = pad_sequence(prefixes, batch_first=True, padding_value=PAD_ID).to(memory.device)
    context = torch.nn.functional.pad(context, (0, steps), value=PAD_ID)
    rows = torch.arange(len(prefixes), device=memory.device)
    start = torch.tensor([len(prefix) for prefix in prefixes], device=memory.device)
    columns = start[:, None] + torch.arange(steps, device=memory.device)
    for column in columns.unbind(1):
        logits, *_ = head(memory, context, None, local_features=local)
        scores = logits[rows, column - 1]
        if tokenizer.output_constraint:
            previous = context[rows, column - 1].tolist()
            masks = [tokenizer.get_output_mask(token) for token in previous]
            scores.masked_fill_(torch.tensor(masks, dtype=torch.bool, device=scores.device), -torch.inf)
        if getattr(tokenizer, 'sep_id', None) is not None:
            scores[:, tokenizer.sep_id] = -torch.inf
        context[rows, column] = scores.argmax(-1)
    return context.gather(1, columns).cpu()


def locate(model, group, images, targets, *, predict_label=False):
    head = model.decoder.decoder['chartok_coords']
    prefixes, expected = [], []
    for row, (labels, indices, truth) in zip(group, targets, strict=True):
        atom = max(endpoints(row, truth))
        end = indices[atom].item()
        start = indices[atom - 1].item() + 1 if predict_label else end - 1
        prefixes.append(labels[:start])
        expected.append(labels[start:end + 1])
    memory, layers = model.encoder(torch.stack(images).to(model.device))
    size = len(group) if getattr(model._args, 'batch_invariant_embedding', False) else 1
    for start in range(0, len(group), size):
        sl = slice(start, start + size)
        steps = max(map(len, expected[sl]))
        found = predict_endpoint(head, memory[sl], layers[1][sl], prefixes[sl], steps)
        for target, tokens in zip(expected[sl], found, strict=True):
            label = target[:-2]
            matched = torch.equal(tokens[:len(label)], label)
            xy = tokens[len(label):len(target)]
            hit = xy.eq(target[-2:]) | adjacent_coordinates(target[-2:], xy, head.tokenizer)
            counts = Counter(n=1, x_near=int(matched and hit[0]), endpoint_near=int(matched and hit.all()))
            if predict_label:
                counts.update(first_token=int(tokens[0] == label[0]), label_exact=int(matched))
            yield counts


def teacher_forced(model, group, images, targets):
    decoder = model.decoder.decoder
    head = decoder['chartok_coords']
    if decoder['edges'].local_image is not None:
        raise ValueError('Expected a hidden-state bond head')
    size = len(group) if getattr(model._args, 'batch_invariant_embedding', False) else 1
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
            yield score(row, ref, token, edges, head.tokenizer)


@torch.inference_mode()
def evaluate(args):
    with args.data.open() as stream:
        rows = list(csv.DictReader(stream))
    crossings = bool(rows and 'crossed' in rows[0])
    if crossings:
        from training.long_graphs.crossings import validate_pairs

        validate_pairs(rows)
    else:
        validate_series(rows)
    model = MolnextrModel(args.model, torch.device(args.device), max_inference_batch_size=args.batch)
    configure_length(model, args.max_tokens)
    totals = defaultdict(Counter)
    with args.output.open('x') as output:
        for group in batched(rows, args.batch):
            images, targets = zip(*(prepare(model, row) for row in group))
            if args.decode:
                scores = decode(model, group, targets)
            elif args.locate or args.next_atom:
                scores = locate(model, group, images, targets, predict_label=args.next_atom)
            else:
                scores = teacher_forced(model, group, images, targets)
            for row, counts in zip(group, scores, strict=True):
                result = dict(source=row['source'], factor=row['factor'], **counts)
                key = row['factor']
                if crossings:
                    result['crossed'] = int(row['crossed'])
                    key = 'crossed' if result['crossed'] else 'control'
                totals[key].update(counts)
                print(json.dumps(result), file=output)
            output.flush()
    print(json.dumps(dict(model=digest(args.model), data=digest(args.data), totals=totals)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('model', 'data', 'output'):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--decode', action='store_true')
    mode.add_argument('--locate', action='store_true')
    mode.add_argument('--next-atom', action='store_true',
                      help='Predict branch tokens, atom label and coordinates from the previous atom')
    parser.add_argument('--batch', type=int, default=6)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cpu')
    parser.add_argument('--max-tokens', type=int)
    evaluate(parser.parse_args())
