import argparse
import csv
import json
from itertools import batched
from pathlib import Path

import torch

from training.long_graphs.train import configure_length, digest, prepare
from utils.MolNexTR.model import MolnextrModel


@torch.no_grad()
def cache(args):
    model = MolnextrModel(args.model, torch.device('cuda'))
    max_tokens, _ = configure_length(model, args.max_tokens)
    with args.data.open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(row.get('split', 'train') != 'train' for row in rows):
        raise ValueError('Expected training examples only')
    args.output.mkdir(parents=True)
    files = []
    for index, shard in enumerate(batched(rows, 256)):
        samples = []
        for batch in batched(shard, 16):
            images, targets = zip(*(prepare(model, row) for row in batch))
            memory, layers = model.encoder(torch.stack(images).cuda())
            local = layers[1].to(dtype=torch.bfloat16, device='cpu')
            for features, grid, target in zip(memory.cpu(), local, targets, strict=True):
                samples.append((features, grid, *target))
        path = args.output / f'{index:04d}.pt'
        torch.save(samples, path)
        files.append(path.name)
        print(path.name, len(samples), flush=True)
    info = dict(model=digest(args.model), data=digest(args.data), count=len(rows), files=files, max_tokens=max_tokens)
    (args.output / 'manifest.json').write_text(json.dumps(info, indent=2))


def load(directory, model):
    info = json.loads((directory / 'manifest.json').read_text())
    if info['model'] != digest(model):
        raise ValueError('Encoder checkpoint changed')
    examples = []
    for name in info['files']:
        examples.extend(torch.load(directory / name, mmap=True, weights_only=True, map_location='cpu'))
    if len(examples) != info['count']:
        raise ValueError('Incomplete feature set')
    return examples, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('model', 'data', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--max-tokens', type=int)
    cache(parser.parse_args())
