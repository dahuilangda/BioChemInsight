import argparse
import json
import random
from itertools import batched
from pathlib import Path

import torch
from torch.nn import functional as F

from training.long_graphs.features import check_encoder, load
from training.long_graphs.train import configure_length, digest
from utils.MolNexTR.atom_pointer import atom_cells
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.tokenization import SOS_ID


def rollout_targets(tokens, labels, indices, edges, tokenizer):
    cells, valid = atom_cells(tokens[None], tokenizer.offset, tokenizer.maxx, tokenizer.maxy)
    steps = valid[0].nonzero().flatten()
    if not len(steps):
        return steps, steps, steps
    reference, _ = atom_cells(labels[None], tokenizer.offset, tokenizer.maxx, tokenizer.maxy)
    target = reference[0, indices]
    unique = torch.bincount(target)[target].eq(1)
    equal = cells[0, steps, None] == target
    visited = equal.int().cumsum(0)
    source = equal.long().argmax(-1)
    first = unique[source] & (visited * equal).sum(-1).eq(1)
    previous = F.pad(first[:-1], (1, 0))
    previous_source = F.pad(source[:-1], (1, 0))
    pending = edges[source].ne(0) & visited.eq(0)
    dest = pending.long().argmax(-1)
    direct = edges[source, dest].eq(1) & edges[source, previous_source].ne(0)
    single = edges[source].ne(0).sum(-1).eq(2) & pending.sum(-1).eq(1)
    divergence = min(len(tokens), len(labels))
    mismatch = (tokens[:divergence] != labels[:divergence]).nonzero()
    if mismatch.numel():
        divergence = mismatch[0, 0]
    keep = first & previous & direct & single & unique[dest] & (steps >= divergence) & (steps + 1 < len(tokens))
    return steps[keep], source[keep], dest[keep]


def load_rollouts(directory, key, meta, count, length, vocab):
    path = directory / f'{key}.jsonl'
    if digest(path) != meta['sha256']:
        raise ValueError('Changed decoder trajectories')
    result = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            index, tokens = row['index'], row['tokens']
            if index in result or not 0 <= index < count:
                raise ValueError('Invalid trajectory index')
            if tokens and (tokens[0] != SOS_ID or len(tokens) > length + 1 or min(tokens) < 0 or max(tokens) >= vocab):
                raise ValueError('Invalid decoder trajectory')
            result[index] = torch.tensor(tokens[:length], dtype=torch.long)
    if len(result) != meta['count']:
        raise ValueError('Incomplete decoder trajectories')
    return result


@torch.inference_mode()
def collect(args):
    rng = random.Random(args.seed)
    model = MolnextrModel(args.model, torch.device('cuda'))
    check_encoder(model.encoder.cpu(), args.feature_model)
    length, _ = configure_length(model, args.max_tokens)
    head = model.decoder.decoder['chartok_coords']
    counts = {}
    args.output.mkdir(parents=True)
    for path, count in args.source:
        data, info = load(Path(path), args.feature_model)
        key = info['data']
        if key in counts or int(count) <= 0:
            raise ValueError('Expected distinct training sets and positive sample counts')
        order = rng.sample(range(len(data)), int(count))
        order.sort(key=lambda i: len(data[i][2]))
        path = args.output / f'{key}.jsonl'
        with path.open('x') as stream:
            for batch in batched(order, args.batch):
                features = torch.stack([data[i][0] for i in batch]).cuda()
                local = torch.stack([data[i][1] for i in batch]).cuda().float()
                outputs, *_ = head.decode(features, 1, 1, max_length=length, local_features=local)
                for index, beam in zip(batch, outputs, strict=True):
                    tokens = [SOS_ID, *beam[0].tolist()] if beam else []
                    print(json.dumps(dict(index=index, tokens=tokens)), file=stream)
                stream.flush()
        counts[key] = dict(count=len(order), sha256=digest(path))
        print(key, len(order), flush=True)
    meta = dict(model=digest(args.model), encoder=digest(args.feature_model), seed=args.seed,
                max_tokens=length, batch=args.batch, datasets=counts)
    (args.output / 'manifest.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('model', 'feature_model', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--source', nargs=2, action='append', metavar=('CACHE', 'COUNT'), required=True)
    parser.add_argument('--seed', type=int, default=229)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--max-tokens', type=int)
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error('Expected a positive batch size')
    collect(args)
