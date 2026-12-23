import argparse
import json
import random
from collections import Counter
from itertools import batched
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.features import check_encoder, load
from training.long_graphs.train import digest
from utils.MolNexTR.components import decode_limits
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.tokenization import EOS_ID, PAD_ID, SOS_ID


def repeated_points(tokens, tokenizer):
    if not tokenizer.sep_xy:
        raise ValueError('Separate coordinate tokens required')
    start = tokenizer.offset
    boundary = start + tokenizer.maxx
    end = boundary + tokenizer.maxy
    seen = set()
    duplicates = []
    for i, (x, y) in enumerate(zip(tokens, tokens[1:]), 1):
        if start <= x < boundary <= y < end:
            if (x, y) in seen:
                duplicates.append(i)
            seen.add((x, y))
    return duplicates


def unique_positions(sample):
    tokens, indices = sample[2:4]
    points = torch.stack((tokens[indices - 1], tokens[indices]), 1)
    return len(set(map(tuple, points.tolist()))) == len(indices)


@torch.inference_mode()
def collect(args):
    model = MolnextrModel(args.model, torch.device('cuda'))
    check_encoder(model.encoder.cpu(), args.feature_model)
    head = model.decoder.decoder['chartok_coords']
    limit = decode_limits(model._args)[0]
    rng = random.Random(args.seed)
    stats = Counter()
    with args.output.open('x') as stream:
        for directory, quota in args.source:
            data, info = load(Path(directory), args.feature_model)
            chosen = rng.sample(range(len(data)), int(quota))
            chosen.sort(key=lambda i: len(data[i][2]))
            for batch in batched(chosen, 16):
                memory = torch.stack([data[i][0] for i in batch]).cuda()
                local = torch.stack([data[i][1] for i in batch]).cuda().float()
                outputs, *_ = head.decode(memory, 1, 1, max_length=limit, local_features=local)
                for index, beam in zip(batch, outputs, strict=True):
                    stats['total'] += 1
                    if not beam:
                        stats['invalid'] += 1
                        continue
                    tokens = [SOS_ID, *beam[0].tolist()]
                    duplicates = repeated_points(tokens, head.tokenizer)
                    unique = unique_positions(data[index])
                    stats['duplicates'] += len(duplicates)
                    stats['images'] += int(bool(duplicates))
                    stats['refs'] += int(not unique)
                    stats['eos'] += int(EOS_ID in tokens)
                    if duplicates and unique:
                        stats['usable'] += 1
                        row = dict(data=info['data'], index=index, tokens=tokens[:duplicates[0] + 1])
                        print(json.dumps(row), file=stream)
            print(directory, stats, flush=True)
    meta = dict(model=digest(args.model), traces=digest(args.output), stats=stats,
                seed=args.seed, source=args.source)
    args.output.with_suffix('.json').write_text(json.dumps(meta, indent=2))


def load_prefixes(path, model_hash, datasets, tokenizer, limit):
    meta = json.loads(path.with_suffix('.json').read_text())
    if meta['model'] != model_hash or meta['traces'] != digest(path):
        raise ValueError('Trace checkpoint or checksum mismatch')
    prefixes = []
    seen = set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            data, index, tokens = row['data'], row['index'], row['tokens']
            if (data, index) in seen or data not in datasets or not 0 <= index < len(datasets[data]):
                raise ValueError('Expected a unique training example')
            seen.add((data, index))
            sample = datasets[data][index]
            repeats = repeated_points(tokens, tokenizer)
            if not repeats or not unique_positions(sample):
                raise ValueError('Ambiguous coordinate repetition')
            prefix = tokens[:repeats[0] + 1]
            if (prefix[0] != SOS_ID or len(prefix) > limit or EOS_ID in prefix
                    or any(t <= PAD_ID or t >= len(tokenizer) for t in prefix)):
                raise ValueError('Invalid atom prefix')
            prefixes.append((*sample[:2], torch.tensor(prefix)))
    if not prefixes or len(prefixes) != meta['stats']['usable']:
        raise ValueError('Incomplete trace set')
    return prefixes, meta['traces']


def pair_penalty(logits, labels, ends, tokenizer):
    batch = torch.arange(len(labels), device=labels.device)
    start = tokenizer.offset
    boundary = start + tokenizer.maxx
    x = logits[batch, ends - 2, start:boundary].float().log_softmax(-1)
    y = logits[batch, ends - 1, boundary:boundary + tokenizer.maxy].float().log_softmax(-1)
    u = labels[batch, ends - 1] - start
    v = labels[batch, ends] - boundary
    other_x = x.scatter(1, u[:, None], -torch.inf).logsumexp(-1)
    other_y = y.scatter(1, v[:, None], -torch.inf).logsumexp(-1)
    return -torch.logaddexp(other_x, x[batch, u] + other_y).mean()


def revisit_loss(head, prefixes):
    features, local, tokens = zip(*prefixes, strict=True)
    labels = pad_sequence(tokens, batch_first=True, padding_value=PAD_ID).cuda()
    ends = torch.tensor([len(seq) - 1 for seq in tokens], device=labels.device)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits, _, _ = head(torch.stack(features).cuda(), labels, None, local_features=torch.stack(local).cuda())
    return pair_penalty(logits, labels, ends, head.tokenizer)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('model', 'feature_model', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--source', nargs=2, action='append', required=True, metavar=('CACHE', 'COUNT'))
    parser.add_argument('--seed', type=int, default=9271)
    args = parser.parse_args()
    if args.output.suffix != '.jsonl' or args.output.with_suffix('.json').exists():
        parser.error('Expected a new .jsonl file and manifest')
    collect(args)
