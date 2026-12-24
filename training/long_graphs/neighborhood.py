import argparse
import json
import math
import random
from itertools import batched
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.features import check_encoder, load
from training.long_graphs.train import configure_length, digest
from utils.MolNexTR.atom_pointer import atom_cells
from utils.MolNexTR.bond_neighborhood import BondNeighborhood, parent_cells
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.tokenization import PAD_ID


@torch.no_grad()
def decoder_states(head, batch):
    memory, local, tokens, positions, _, _ = zip(*batch, strict=True)
    device = head.pointer.positions.device
    labels = pad_sequence(tokens, batch_first=True, padding_value=PAD_ID).to(device)
    indices = pad_sequence(positions, batch_first=True).to(device)
    memory = torch.stack(memory).to(device, dtype=torch.float32)
    local = torch.stack(local).to(device, dtype=torch.float32)
    logits, _, hidden, parents, _ = head(memory, labels, None, local_features=local, return_transition=True)
    _, scale, _ = head.visual_context(memory, local)
    rows = torch.arange(len(batch), device=device)[:, None]
    steps = indices.clamp_min(2) - 2
    tokenizer = head.tokenizer
    start = tokenizer.offset
    boundary = start + tokenizer.maxx
    cells, valid = atom_cells(labels, start, tokenizer.maxx, tokenizer.maxy)
    if not torch.equal(valid.gather(1, indices), indices.ne(0)):
        raise ValueError('Invalid atom positions')
    anchors, confidence = parent_cells(parents[rows, steps], cells, valid)
    meta = torch.stack((anchors.float(), confidence, scale.flatten()[:, None].expand_as(indices)), -1)
    states = (
        logits[rows, steps, start:boundary].half().cpu(),
        logits[rows, steps + 1, boundary:boundary + tokenizer.maxy].half().cpu(),
        hidden[rows, steps].half().cpu(),
        meta.cpu(),
    )
    return [tuple(value[i, :len(pos)].clone() for value in states) for i, pos in enumerate(positions)]


def examples(head, data, batch_size, limits):
    max_tokens, max_atoms = limits
    if any(len(row[2]) > max_tokens or not 0 < len(row[3]) <= max_atoms for row in data):
        raise ValueError('Graph outside decoder limits')
    states = [None] * len(data)
    for indices in batched(sorted(range(len(data)), key=lambda i: len(data[i][2])), batch_size):
        encoded = decoder_states(head, [data[i] for i in indices])
        for i, state in zip(indices, encoded, strict=True):
            states[i] = state
    tokenizer = head.tokenizer
    for (_, local, labels, positions, edges, points), state in zip(data, states, strict=True):
        x = labels[positions - 1] - tokenizer.offset
        y = labels[positions] - tokenizer.offset - tokenizer.maxx
        yield local, points, edges, x * tokenizer.maxy + y, *state


def edge_targets(points, edges, atoms, side, ny):
    center_x, center_y = atoms // ny, atoms % ny
    base = points.floor().long()
    fraction = points - base
    target = points.new_zeros(*atoms.shape, side ** 2)
    for x, y in ((0, 0), (1, 0), (0, 1), (1, 1)):
        dx = base[:, None, :, 0] + x - center_x.unsqueeze(2) + side // 2
        dy = base[:, None, :, 1] + y - center_y.unsqueeze(2) + side // 2
        valid = (dx >= 0) & (dx < side) & (dy >= 0) & (dy < side)
        weight = (1 - (fraction[..., 0] - x).abs()) * (1 - (fraction[..., 1] - y).abs())
        slot = (dx * side + dy).masked_fill(~valid, 0)
        target.scatter_add_(2, slot, weight[:, None] * (valid & edges.ne(0)))
    return target.clamp_max_(1)


def collate(batch, device):
    local, points, edges, coords, x, y, hidden, meta = zip(*batch, strict=True)
    atoms = pad_sequence(coords, batch_first=True, padding_value=-1)
    n = atoms.size(1)
    bonds = torch.stack([F.pad(e, (0, n - len(e), 0, n - len(e))) for e in edges])
    values = [torch.stack(local), bonds, atoms]
    values.extend(pad_sequence(v, batch_first=True) for v in (points, x, y, hidden, meta))
    return tuple(v.to(device, non_blocking=True) for v in values)


def objective(module, positions, batch):
    local, bonds, atoms, points, x, y, hidden, meta = batch
    anchor, confidence, scale = meta.unbind(-1)
    anchor = anchor.long()
    active = atoms.ge(0)
    atoms = atoms.clamp_min(0)
    nx, ny = module.nx, module.ny
    column, row = atoms // ny, atoms % ny
    seen = points.new_zeros(*atoms.shape, nx * ny)
    seen.scatter_(2, atoms.unsqueeze(2), active.float().unsqueeze(2))
    seen = F.pad(seen[:, :-1].cumsum(1), (0, 0, 1, 0))
    image = module.encode(local, positions)
    cells, valid = module.window(atoms)
    logits = module.bonds(image[1], atoms, cells)
    targets = edge_targets(points * points.new_tensor([nx - 1, ny - 1]), bonds, atoms, module.side, ny)
    error = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    adjacency = (error * valid).sum(-1)
    grid, rows, strength = module.score(image, hidden.float(), anchor, confidence, seen, scale.unsqueeze(-1))
    dx = module.columns(grid, anchor)
    dy = module.rows(rows, anchor, column)
    lx = x.float() + dx * strength * module.gain[0]
    ly = y.float() + dy * strength * module.gain[1]
    loss_x = F.cross_entropy(lx.transpose(1, 2), column, reduction='none')
    loss_y = F.cross_entropy(ly.transpose(1, 2), row, reduction='none')
    base = (x.argmax(-1) == column) & (y.argmax(-1) == row)
    hit = (lx.argmax(-1) == column) & (ly.argmax(-1) == row)
    loss = (adjacency * .10 + loss_x + loss_y) * active
    return loss.sum() / active.sum(), torch.stack((
        (adjacency * active).sum(), ((loss_x + loss_y) * active).sum(), active.sum(),
        (base & active).sum(), (hit & active).sum(),
    )).detach()


def epoch_pass(module, positions, rows, batch_size, optimizer=None, schedule=None):
    training = optimizer is not None
    module.train(training)
    totals = torch.zeros(5, device=positions.device, dtype=torch.float64)
    for batch in batched(rows, batch_size):
        tensors = collate(batch, positions.device)
        with torch.set_grad_enabled(training), torch.autocast('cuda', dtype=torch.bfloat16):
            loss, metrics = objective(module, positions, tensors)
        totals += metrics
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
    bonds, coords, atoms, base, refined = totals.tolist()
    return dict(bond_loss=bonds / atoms, coordinate_loss=coords / atoms, atoms=int(atoms),
                baseline_hits=int(base), coordinate_hits=int(refined))


def train(args):
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    model = MolnextrModel(args.model, torch.device('cpu'))
    check_encoder(model.encoder, args.feature_model)
    limits = configure_length(model, args.max_tokens)
    head = model.decoder.decoder['chartok_coords']
    if head.transition is None or head.neighborhood is not None:
        raise ValueError('Expected an atom transition checkpoint without bond neighborhoods')
    args.output.mkdir(parents=True)
    model.decoder.requires_grad_(False).eval()
    module = BondNeighborhood(head.tokenizer, model._args.encoder_dim // 4, model._args.dec_hidden_size)
    head.cuda()
    samples, validation, datasets = [], [], {}
    for directory in args.data:
        data, info = load(directory, args.feature_model, with_points=True)
        if not data or info['data'] in datasets:
            raise ValueError(f'Empty or repeated dataset: {directory}')
        datasets[info['data']] = len(data)
        rows = list(examples(head, data, args.context_batch, limits))
        rng.shuffle(rows)
        size = len(rows) // 50
        validation.extend(rows[:size])
        samples.extend(rows[size:])
    if not validation:
        raise ValueError('Insufficient data for validation')
    config = dict(arguments=vars(args), model=digest(args.model), encoder=digest(args.feature_model),
                  datasets=datasets, training=len(samples), validation=len(validation))
    (args.output / 'config.json').write_text(json.dumps(config, indent=2, default=str))
    torch.backends.cuda.matmul.allow_tf32 = True
    head.neighborhood = module.cuda()
    model._args.bond_neighborhood = True
    model._args.repair_graph = False
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr, weight_decay=.02, fused=True)
    steps = math.ceil(len(samples) / args.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, epochs=args.epochs, steps_per_epoch=steps, pct_start=.09, cycle_momentum=False
    )
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(samples)
        train_stats = epoch_pass(module, head.pointer.positions, samples, args.batch, optimizer, schedule)
        val_stats = epoch_pass(module, head.pointer.positions, validation, args.batch)
        metrics = dict(epoch=epoch, training=train_stats, validation=val_stats)
        print(json.dumps(metrics), flush=True)
        state = dict(encoder=model.encoder.state_dict(), decoder=model.decoder.state_dict(),
                     args=vars(model._args), epoch=epoch)
        path = args.output / f'epoch-{epoch}.pth'
        torch.save(state, path.with_suffix('.tmp'))
        path.with_suffix('.tmp').rename(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    parser.add_argument('feature_model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('data', type=Path, nargs='+')
    parser.add_argument('--seed', type=int, default=3119)
    parser.add_argument('--lr', type=float, default=.0015)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--context-batch', type=int, default=10)
    parser.add_argument('--max-tokens', type=int, default=1728)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.context_batch, args.lr, args.max_tokens) <= 0:
        parser.error('Expected positive epochs, batch sizes, learning rate and token limit')
    train(args)
