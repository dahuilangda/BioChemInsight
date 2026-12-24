import argparse
import json
from itertools import batched
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.features import check_encoder, load
from training.long_graphs.rollout import load_rollouts
from training.long_graphs.train import configure_length, digest
from utils.MolNexTR.atom_pointer import atom_cells
from utils.MolNexTR.bond_neighborhood import BondCoverage, parent_cells
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.tokenization import PAD_ID


def pending_ends(truth, edges, anchors, seen):
    unique = torch.bincount(truth)[truth].eq(1)
    match = (anchors[:, None] == truth) & unique
    source = match.long().argmax(-1)
    available = edges[source].ne(0) & seen.index_select(-1, truth).eq(0)
    dest = available.long().argmax(-1)
    reliable = match.any(-1) & available.sum(-1).eq(1) & unique[dest]
    return truth[dest].masked_fill(~reliable, -1)


def collect_steps(module, inputs, targets, bonds):
    logits, hidden, tokens, parents, image, seen, scale, _ = inputs
    cells, valid = atom_cells(tokens, module.start, module.nx, module.ny)
    batch, ends = valid.nonzero(as_tuple=True)
    steps = ends - 2
    anchor, confidence = parent_cells(parents, cells, valid)
    grid, edges, visited = module.evidence(image, hidden, anchor, seen)
    start = module.start
    mid = start + module.nx
    values = (
        logits[batch, steps, start:mid], logits[batch, steps + 1, mid:mid + module.ny],
        visited[batch, steps], edges[batch, steps], grid[batch, steps],
        scale[batch, 0] * confidence[batch, steps, None],
    )
    visits = seen[batch, steps].cpu()
    anchors = anchor[batch, steps].cpu()
    observed = cells[batch, ends].cpu()
    sizes = valid.sum(-1).tolist()
    destinations = [pending_ends(ref, edge, a, v) for ref, edge, a, v in
                    zip(targets, bonds, anchors.split(sizes), visits.split(sizes), strict=True)]
    repeated = visits.gather(1, observed[:, None]).squeeze(1).gt(0)
    return (*(v.float().cpu() for v in values), anchors, observed, torch.cat(destinations), repeated)


@torch.no_grad()
def trace_batch(head, batch):
    memory, local, tokens, targets, bonds = zip(*batch, strict=True)
    device = head.pointer.positions.device
    labels = pad_sequence(tokens, batch_first=True, padding_value=PAD_ID).to(device)
    memory = torch.stack(memory).to(device, dtype=torch.float32)
    features = torch.stack(local).to(device, dtype=torch.float32)
    values = []

    def capture(module, inputs):
        values.extend(collect_steps(module, inputs, targets, bonds))

    hook = head.neighborhood.register_forward_pre_hook(capture)
    try:
        head(memory, labels, None, local_features=features)
    finally:
        hook.remove()
    return values


def encoded_steps(head, data, rows, batch_size):
    tokenizer = head.tokenizer
    samples = []
    for i, tokens in rows.items():
        if len(tokens) < 4:
            continue
        memory, local, labels, indices, edges = data[i]
        x = labels[indices - 1] - tokenizer.offset
        y = labels[indices] - tokenizer.offset - tokenizer.maxx
        samples.append((memory, local, tokens, x * tokenizer.maxy + y, edges))
    if not samples:
        raise ValueError('No usable decoder trajectories')
    samples.sort(key=lambda row: len(row[2]))
    for batch in batched(samples, batch_size):
        yield trace_batch(head, batch)


def objective(head, states, retention):
    x, y, visits, edges, energy, scale, anchor, observed, target, repeated = states
    module = head.neighborhood
    grid = energy.unsqueeze(1)
    anchor = anchor.unsqueeze(1)
    column = observed.unsqueeze(1) // module.ny
    gx, gy = module.gain
    cols = module.columns(grid, anchor).squeeze(1)
    rows = module.rows(F.softplus(grid), anchor, column).squeeze(1)
    logits_x = x + cols * scale * gx
    logits_y = y + rows * scale * gy
    delta = module.coverage(grid, edges, visits)
    dx = module.columns(grid + delta, anchor).squeeze(1)
    dy = module.rows(delta, anchor, column).squeeze(1)
    ax = (x + dx * scale * gx).log_softmax(-1)
    ay = (logits_y + dy * scale * gy).log_softmax(-1)
    tx, ty = target.clamp_min(0) // module.ny, target.clamp_min(0) % module.ny
    same_column = tx == column.squeeze(1)
    supervised = F.nll_loss(ax, tx, reduction='none') + F.nll_loss(ay, ty, reduction='none') * same_column
    px, py = logits_x.log_softmax(-1), logits_y.log_softmax(-1)
    kl = (px.exp() * (px - ax) + py.exp() * (py - ay)).sum(1)
    ix, iy = observed // module.ny, observed % module.ny
    cost = F.nll_loss(ax, ix, reduction='none') + F.nll_loss(ay, iy, reduction='none')
    penalty = -torch.log1p(-(-cost).exp().clamp_max(1 - 1e-7))
    return (target.ge(0) * supervised + retention * kl + repeated * penalty).mean()


def train(args):
    torch.manual_seed(args.seed)
    model = MolnextrModel(args.model, torch.device('cpu'))
    check_encoder(model.encoder, args.feature_model)
    head = model.decoder.decoder['chartok_coords']
    neighborhood = head.neighborhood
    if neighborhood is None or neighborhood.coverage is not None or neighborhood.response is not None:
        raise ValueError('Expected a neighborhood without coverage or calibration')
    model.decoder.eval().requires_grad_(False)
    head.cuda()
    manifest = json.loads((args.rollouts / 'manifest.json').read_text())
    length, _ = configure_length(model, args.max_tokens)
    if manifest['encoder'] != digest(args.feature_model) or manifest['max_tokens'] != length:
        raise ValueError('Incompatible trajectory encoder or token limit')
    args.output.mkdir(parents=True)
    groups = {}
    for directory in args.data:
        data, info = load(directory, args.feature_model)
        key = info['data']
        if key not in manifest['datasets'] or key in groups:
            raise ValueError(f'Missing or duplicated trajectories for {directory}')
        rows = load_rollouts(args.rollouts, key, manifest['datasets'][key], len(data), length, len(head.tokenizer))
        groups[key] = list(encoded_steps(head, data, rows, args.context_batch))
    batches = [batch for key in sorted(groups) for batch in groups[key]]
    states = [torch.cat(v).cuda() for v in zip(*batches, strict=True)]
    if len(states[0]) < 12 or not states[-1].any() or not states[-2].ge(0).any():
        raise ValueError('Training requires repeated visits and unambiguous endpoints')
    config = dict(arguments=vars(args), model=digest(args.model), trajectories=manifest,
                  datasets=sorted(groups), steps=len(states[0]), repeats=int(states[-1].sum()))
    (args.output / 'config.json').write_text(json.dumps(config, indent=2, default=str))
    model._args.bond_coverage = True
    module = BondCoverage().cuda()
    head.neighborhood.coverage = module
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr / 10)
    order = torch.randperm(len(states[0]), device='cuda')
    split = len(order) // 12
    validation, training = order[:split], order[split:]
    for epoch in range(1, args.epochs + 1):
        shuffled = training[torch.randperm(len(training), device='cuda')]
        for batch in shuffled.split(args.batch):
            loss = objective(head, [v.index_select(0, batch) for v in states], args.retention)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        with torch.no_grad():
            total = sum(objective(head, [v.index_select(0, batch) for v in states], args.retention) * len(batch)
                        for batch in validation.split(args.batch))
        print(json.dumps(dict(epoch=epoch, step_loss=total.item() / len(validation))), flush=True)
    state = dict(encoder=model.encoder.state_dict(), decoder=model.decoder.state_dict(),
                 args=vars(model._args), epoch=args.epochs)
    torch.save(state, args.output / 'model.tmp')
    (args.output / 'model.tmp').rename(args.output / 'model.pth')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('model', 'feature_model', 'rollouts', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('data', nargs='+', type=Path)
    parser.add_argument('--seed', type=int, default=32)
    parser.add_argument('--lr', type=float, default=.005)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch', type=int, default=1536)
    parser.add_argument('--context-batch', type=int, default=8)
    parser.add_argument('--max-tokens', type=int, default=1728)
    parser.add_argument('--retention', type=float, default=.35)
    args = parser.parse_args()
    if args.retention < 0 or min(args.lr, args.epochs, args.batch, args.context_batch, args.max_tokens) <= 0:
        parser.error('Invalid training parameters')
    train(args)
