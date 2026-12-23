import argparse
import csv
import json
from itertools import batched
from pathlib import Path

import torch
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

from training.long_graphs.train import configure_length, digest, prepare
from utils.MolNexTR.model import MolnextrModel


def check_encoder(encoder, checkpoint):
    reference = torch.load(checkpoint, weights_only=True, map_location='cpu', mmap=True)['encoder']
    current = encoder.state_dict()
    if reference.keys() != current.keys() and all(k.startswith('module.') for k in reference):
        consume_prefix_in_state_dict_if_present(reference, 'module.')
    if current.keys() != reference.keys() or any(not torch.equal(v, reference[k]) for k, v in current.items()):
        raise ValueError('Cached features require the same encoder')


@torch.no_grad()
def cache(args):
    device = torch.device('cpu' if args.positions_only else 'cuda')
    model = MolnextrModel(args.model, device)
    max_tokens, _ = configure_length(model, args.max_tokens)
    with args.data.open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(row.get('split', 'train') != 'train' for row in rows):
        raise ValueError('Expected training examples only')
    if args.positions_only:
        samples, info = load(args.output, args.model)
        if info['data'] != digest(args.data) or len(samples) != len(rows):
            raise ValueError('Feature manifest does not match training data')
        points = []
        for sample, row in zip(samples, rows, strict=True):
            _, (*targets, xy) = prepare(model, row, with_points=True)
            if not all(torch.equal(a, b) for a, b in zip(targets, sample[2:], strict=True)):
                raise ValueError(f"Changed graph labels: {row['file_path']}")
            points.append(xy)
        save_points(args.output, info, points)
        return
    args.output.mkdir(parents=True)
    files = []
    points = []
    for index, shard in enumerate(batched(rows, 256)):
        samples = []
        for batch in batched(shard, 16):
            images, targets = zip(*(prepare(model, row, with_points=True) for row in batch))
            memory, layers = model.encoder(torch.stack(images).cuda())
            local = layers[1].to(dtype=torch.bfloat16, device='cpu')
            for features, grid, target in zip(memory.cpu(), local, targets, strict=True):
                samples.append((features, grid, *target[:-1]))
                points.append(target[-1])
        path = args.output / f'{index:04d}.pt'
        torch.save(samples, path)
        files.append(path.name)
        print(path.name, len(samples), flush=True)
    info = dict(model=digest(args.model), data=digest(args.data), count=len(rows), files=files, max_tokens=max_tokens)
    save_points(args.output, info, points)
    (args.output / 'manifest.json').write_text(json.dumps(info, indent=2))


def save_points(directory, info, points):
    path = directory / 'points.pt'
    temporary = path.with_suffix('.tmp')
    with temporary.open('xb') as stream:
        torch.save(dict(data=info['data'], model=info['model'], points=points), stream)
    temporary.rename(path)


def load(directory, model, *, with_points=False):
    info = json.loads((directory / 'manifest.json').read_text())
    if info['model'] != digest(model):
        raise ValueError('Encoder checkpoint changed')
    examples = []
    for name in info['files']:
        examples.extend(torch.load(directory / name, mmap=True, weights_only=True, map_location='cpu'))
    if len(examples) != info['count']:
        raise ValueError('Incomplete feature set')
    if with_points:
        source = torch.load(directory / 'points.pt', weights_only=True, map_location='cpu')
        if any(source[key] != info[key] for key in ('data', 'model')):
            raise ValueError('Coordinate targets do not match features')
        for index, (sample, xy) in enumerate(zip(examples, source['points'], strict=True)):
            if xy.shape != (len(sample[3]), 2) or not ((xy >= 0) & (xy <= 1)).all():
                raise ValueError(f'Invalid coordinate targets at index {index}')
            examples[index] = (*sample, xy)
    return examples, info


def load_replay(directory, model):
    batches, info = load(directory, model)
    if not info.get('reference_batch_invariant'):
        raise ValueError('Rebuild replay with batch-independent reference positions')
    return batches, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('model', 'data', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--max-tokens', type=int)
    parser.add_argument('--positions-only', action='store_true')
    cache(parser.parse_args())
