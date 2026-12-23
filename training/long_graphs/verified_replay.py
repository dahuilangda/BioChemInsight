import argparse
import csv
import json
from collections import Counter
from itertools import batched
from pathlib import Path

import torch

from training.long_graphs.evaluate import canonical, read_image
from training.long_graphs.features import load_replay
from training.long_graphs.finetune import reference_model
from training.long_graphs.revisits import repeated_points
from training.long_graphs.train import digest
from utils.MolNexTR.chemical import _convert_graph_to_smiles, _repaired_edges
from utils.MolNexTR.components import get_edge_prediction
from utils.MolNexTR.tokenization import EOS_ID, PAD_ID, SOS_ID


def index_features(batches):
    cache = {}
    for memory, grid, labels, _, positions, probabilities in batches:
        offset = 0
        for i, indices in enumerate(positions):
            n = len(indices)
            end = offset + n * (n - 1)
            tokens = labels[i][labels[i].ne(PAD_ID)]
            key = tuple(tokens.tolist())
            if key in cache:
                cache[key] = None
            else:
                cache[key] = memory[i], grid[i], tokens, indices, probabilities[offset:end]
            offset = end
        if offset != len(probabilities):
            raise ValueError('Unaligned bond distributions')
    return cache


def cached_edges(probabilities, size):
    scores = probabilities.new_zeros(size, size, 7)
    weights = probabilities.square()
    scores[~torch.eye(size, dtype=torch.bool)] = weights / weights.sum(-1, keepdim=True)
    edges, _ = get_edge_prediction(scores.numpy())
    return edges


def verify(cache, tokenizer, image, prediction, target):
    if not target or canonical(prediction['predicted_smiles']) != target:
        return 'identity'
    graph = prediction['decoded_graph']
    atoms = graph['chartok_coords']
    tokens = (SOS_ID, *atoms['_token_sequence'])
    if (graph.get('decode_quality_issue') or tokens[-1] != EOS_ID or not atoms['indices']
            or repeated_points(tokens, tokenizer)):
        return 'sequence'
    entry = cache.get(tokens)
    if entry is None:
        return 'unmatched'
    memory, grid, labels, positions, pairs = entry
    decoded = tokenizer.sequence_to_smiles(list(tokens[1:]))
    if decoded['indices'] != positions.tolist() or decoded['indices'] != atoms['indices']:
        return 'alignment'
    edges = cached_edges(pairs, len(positions))
    predicted = torch.as_tensor(graph['edges']).clone()
    if predicted.shape != (len(positions), len(positions)):
        return 'bonds'
    expected = torch.tensor(edges)
    if not expected.any() or not torch.equal(expected, predicted.fill_diagonal_(0)):
        return 'bonds'
    coords, symbols = decoded['coords'], decoded['symbols']
    if _repaired_edges(coords, symbols, [row[:] for row in edges])[0] != edges:
        return 'post_edit'
    smiles, _, success, _ = _convert_graph_to_smiles(coords, symbols, [row[:] for row in edges], image=image)
    if not success or canonical(smiles) != target:
        return 'roundtrip'
    return memory.clone(), grid.clone(), labels, positions.clone(), expected


def export(args):
    data, info = load_replay(args.replay, args.feature_model)
    if digest(args.source) != info['data'] or digest(args.reference) != info['reference']:
        raise ValueError('Replay source or checkpoint changed')
    cache = index_features(data)
    model = reference_model(args.reference, torch.device('cuda'))
    tokenizer = model.tokenizer['chartok_coords']
    excluded = set()
    for path in args.exclude:
        with path.open() as stream:
            excluded.update(row['file_path'] for row in csv.DictReader(stream))
    args.output.mkdir(parents=True)
    stats = Counter()
    files = []
    samples = []
    used = set()
    accepted = args.output / 'accepted.jsonl'

    def save():
        path = args.output / f'{len(files):04d}.pt'
        torch.save(samples, path)
        files.append(path.name)
        samples.clear()

    with args.source.open() as source, accepted.open('x') as out:
        for batch in batched(csv.DictReader(source), 16):
            if any(row.get('split', 'train') != 'train' for row in batch):
                raise ValueError('Expected training examples only')
            images = [read_image(row) for row in batch]
            outputs = model.predict_images(images, return_graph=True)
            for row, image, result in zip(batch, images, outputs, strict=True):
                path = row['file_path']
                if path in excluded:
                    stats['excluded'] += 1
                    continue
                target = canonical(row['SMILES'])
                sample = verify(cache, tokenizer, image, result, target)
                if isinstance(sample, str):
                    stats[sample] += 1
                    continue
                _, _, tokens, indices, edges = sample
                key = tuple(tokens.tolist())
                if key in used:
                    raise ValueError('Repeated target sequence')
                used.add(key)
                links = [[i, j, int(edges[i, j])] for i, j in edges.triu(1).nonzero().tolist()]
                item = dict(file_path=path, sha256=digest(Path(path)), SMILES=target,
                            tokens=tokens.tolist(), indices=indices.tolist(), edges=links)
                print(json.dumps(item), file=out)
                samples.append(sample)
                stats['accepted'] += 1
                if len(samples) == 256:
                    save()
    if not used:
        raise ValueError('No verified replay examples')
    if samples:
        save()
    meta = dict(data=digest(accepted), model=info['model'], count=len(used), files=files,
                reference=info['reference'], source=info['data'], quality=stats, reference_batch_invariant=True)
    (args.output / 'manifest.json').write_text(json.dumps(meta, indent=2))
    print(dict(stats))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('reference', 'feature_model', 'source', 'replay', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--exclude', type=Path, nargs='+', default=[])
    export(parser.parse_args())
