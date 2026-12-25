import argparse
import json
from itertools import batched
from pathlib import Path
from typing import NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs import binding_data
from training.long_graphs.features import check_encoder, load
from training.long_graphs.rollout import load_rollouts
from training.long_graphs.train import digest
from utils.MolNexTR.atom_pointer import atom_cells
from utils.MolNexTR.branch_decoder import branch_inputs
from utils.MolNexTR.components import decode_limits
from utils.MolNexTR.model import MolnextrModel


class BranchBatch(NamedTuple):
    context: torch.Tensor
    bonds: torch.Tensor
    seen: torch.Tensor
    hidden: torch.Tensor
    logits: torch.Tensor
    gain: torch.Tensor
    action: torch.Tensor
    count: torch.Tensor
    offsets: torch.Tensor
    index: torch.Tensor


def location_states(xy, points):
    distances, order = torch.cdist(xy.float(), points).topk(2, largest=False)
    known = (distances[:, 0] < .9) & (distances[:, 1] - distances[:, 0] > .1)
    return order[:, 0], known


def history(source, known, atoms):
    visits = torch.zeros(len(source), atoms, dtype=torch.int32)
    visits.scatter_(1, source[:, None], known[:, None].int())
    return visits.cumsum(0)


def atom_initials(labels, indices, tokenizer):
    symbol = labels[indices - 2]
    symbol = torch.where(symbol == tokenizer.stoi[']'], tokenizer.stoi['['], symbol)
    previous = labels[indices - 3]
    for pair in ('Cl', 'Br'):
        a, b = pair
        if a in tokenizer.stoi and b in tokenizer.stoi:
            match = (previous == tokenizer.stoi[a]) & (symbol == tokenizer.stoi[b])
            symbol = torch.where(match, previous, symbol)
    return symbol


def branch_targets(tokens, labels, indices, edges, points, tokenizer, *, teacher):
    nx, ny = tokenizer.maxx, tokenizer.maxy
    cell, valid = atom_cells(tokens[None], tokenizer.offset, nx, ny)
    steps = valid[0].nonzero().flatten()
    cells = cell[0, steps]
    xy = torch.stack((cells // ny, cells % ny), -1)
    positions = points * points.new_tensor([nx - 1, ny - 1])
    if teacher:
        if not torch.equal(steps, indices) or (positions - xy).abs().max() > .50001:
            raise ValueError('Atom positions disagree with token sequence')
        source = torch.arange(len(indices))
        known = torch.ones_like(source, dtype=torch.bool)
    else:
        source, known = location_states(xy, positions)
    visits = history(source, known, len(indices))
    bonds = edges[source]
    remaining = bonds.ne(0) & visits.eq(0)
    degree = bonds.ne(0).sum(1)
    count = remaining.sum(1)
    first = known & visits.gather(1, source[:, None]).flatten().eq(1)
    if teacher:
        target = tokens[steps + 1]
    else:
        target = torch.full_like(count, -100)
        linked = torch.zeros_like(first)
        linked[1:] = known[:-1] & bonds[1:].gather(1, source[:-1, None]).flatten().ne(0)
        active = first & linked & (degree - count == 1)
        dest = remaining.long().argmax(1)
        symbol = atom_initials(labels, indices, tokenizer)[dest]
        kind = bonds.gather(1, dest[:, None]).flatten()
        symbol = torch.where(kind == 2, tokenizer.stoi['='], symbol)
        symbol = torch.where(kind == 3, tokenizer.stoi['#'], symbol)
        target = torch.where(active & count.eq(1), symbol, target)
        opening, closing = tokenizer.stoi['('], tokenizer.stoi[')']
        depth = ((tokens == opening).int() - (tokens == closing).int()).cumsum(0)
        branch = labels[indices[source] + 1] == opening
        target = torch.where(active & count.gt(1) & branch, opening, target)
        target = torch.where(active & count.eq(0) & (depth[steps] > 0), closing, target)
    available = remaining.float().topk(min(4, len(indices))).indices
    offset = positions[available] - xy[:, None]
    offset = offset.masked_fill(~remaining.gather(1, available)[..., None], -100)
    offset = torch.nn.functional.pad(offset, (0, 0, 0, 4 - offset.size(1)), value=-100)
    return steps, first, target, count.clamp_max(3), offset


@torch.no_grad()
def batch_states(head, samples, teacher):
    memory, local, tokens, refs = zip(*samples, strict=True)
    device = head.pointer.positions.device
    labels = pad_sequence(tokens, batch_first=True).to(device)
    memory = torch.stack(memory).to(device, dtype=torch.float32)
    features = torch.stack(local).to(device, dtype=torch.float32)
    collected = []
    targets = [branch_targets(t, *r, head.tokenizer, teacher=teacher) for t, r in zip(tokens, refs, strict=True)]
    steps, first, action, count, offset = [torch.cat(v) for v in zip(*targets, strict=True)]
    batch = torch.arange(len(tokens)).repeat_interleave(torch.tensor([len(r[0]) for r in targets]))
    rows, columns = batch[first].to(device), steps[first].to(device)

    def capture(module, args):
        logits, hidden, _, _, image, seen, scale, _ = args
        cells, _ = atom_cells(labels, module.start, module.nx, module.ny)
        inputs = branch_inputs(module, image, cells, seen)
        state = (*inputs, hidden, logits[..., :module.start])
        collected.extend(v[rows, columns].half().cpu() for v in state)
        strength = scale * module.response(scale)
        collected.append(strength.flatten()[rows].cpu())

    hook = head.neighborhood.register_forward_pre_hook(capture)
    try:
        head(memory, labels, None, local_features=features)
    finally:
        hook.remove()
    return BranchBatch(*collected, action[first], count[first], offset[first], batch[first])


def build(model, path, args, trace, info):
    head = model.decoder.decoder['chartok_coords']
    samples, meta = load(path, args.feature_model, with_points=True)
    key = meta['data']
    sequences = {}
    if trace and key in trace['datasets']:
        sequences = load_rollouts(args.rollouts, key, trace['datasets'][key], len(samples),
                                  trace['max_tokens'], len(head.tokenizer))
    if args.traces_only and not sequences:
        raise ValueError(f'Missing trajectories for {path}')
    collect = binding_data.batch_states if args.task == 'binding' else batch_states
    modes = (False,) if args.traces_only else (True, False)
    for teacher in modes:
        rows = []
        for i, (memory, local, labels, indices, edges, points) in enumerate(samples):
            tokens = labels if teacher else sequences.get(i)
            if tokens is not None and len(tokens) > 3 and len(indices) >= 2:
                rows.append((i, (memory, local, tokens, (labels, indices, edges, points))))
        if not rows:
            continue
        rows.sort(key=lambda r: len(r[1][2]))
        chunks = []
        for batch in batched(rows, args.batch):
            ids, data = zip(*batch, strict=True)
            states = collect(head, data, teacher)
            chunks.append(states._replace(index=torch.tensor(ids)[states.index]))
        states = type(chunks[0])(*(torch.cat(v) for v in zip(*chunks, strict=True)))
        filename = f'{key}-{"truth" if teacher else "trace"}.pt'
        dest = args.output / filename
        if filename in info:
            raise ValueError(f'Duplicate decoder states for {path}')
        torch.save(list(states), dest)
        info[filename] = {
            'sha256': digest(dest), 'data': key, 'teacher': teacher,
            'images': len(rows), 'steps': len(states.index),
        }
        print(path, dest.stem.split('-')[-1], len(rows), len(states.index), int(states.action.ge(0).sum()), flush=True)


def cache(args):
    model = MolnextrModel(args.model, torch.device('cuda'))
    model.decoder.requires_grad_(False).eval()
    check_encoder(model.encoder.cpu(), args.feature_model)
    signature = digest(args.model)
    trace = json.loads((args.rollouts / 'manifest.json').read_text()) if args.rollouts else None
    if trace and (trace['model'] != signature or trace['encoder'] != digest(args.feature_model)
                  or trace['max_tokens'] != decode_limits(model._args)[0]):
        raise ValueError('Incompatible decoder trajectories')
    if args.batch < 1:
        raise ValueError('Expected a positive batch size')
    if args.traces_only and not trace:
        raise ValueError('Expected decoder trajectories')
    head = model.decoder.decoder['chartok_coords']
    grid = head.neighborhood
    if grid is None or grid.response is None or grid.binding is not None:
        raise ValueError('Expected calibrated coordinate evidence without atom binding')
    if args.task == 'binding':
        affinity = head.transition.affinity
        if grid.branch is None or affinity is None or affinity.symbols is None:
            raise ValueError('Atom binding requires branch prediction and endpoint symbols')
        if head.tokenizer.offset > 256:
            raise ValueError('Endpoint labels exceed byte storage')
    elif grid.branch is not None:
        raise ValueError('Expected a decoder without branch prediction')
    args.output.mkdir(parents=True)
    info = {}
    for path in args.data:
        build(model, path, args, trace, info)
    if not info:
        raise ValueError('No decoder states')
    manifest = {'task': args.task, 'model': signature, 'rollouts': trace, 'files': info}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('model', 'feature_model', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('data', type=Path, nargs='+')
    parser.add_argument('--task', choices=('branch', 'binding'), default='branch')
    parser.add_argument('--rollouts', type=Path)
    parser.add_argument('--traces-only', action='store_true')
    parser.add_argument('--batch', type=int, default=6)
    cache(parser.parse_args())
