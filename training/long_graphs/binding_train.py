import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from training.long_graphs.binding_data import BindingBatch
from training.long_graphs.branch_train import calibrate, image_errors
from training.long_graphs.train import digest
from utils.MolNexTR.atom_binding import AtomBinding
from utils.MolNexTR.model import MolnextrModel


def dataset(path, signature, groups, device):
    manifest = json.loads((path / 'manifest.json').read_text())
    if manifest['model'] != signature or manifest['task'] != 'binding':
        raise ValueError('Incompatible decoder states')
    partitions = json.loads(groups.read_text())
    if partitions.keys() != {v['data'] for v in manifest['files'].values()}:
        raise ValueError('Training sources do not match validation groups')
    chunks, errors, held = [], [], []
    for name, meta in sorted(manifest['files'].items()):
        expected = f"{meta['data']}-{'truth' if meta['teacher'] else 'trace'}.pt"
        if name != expected or digest(path / name) != meta['sha256']:
            raise ValueError(f'Corrupt states in {name}')
        batch = BindingBatch(*torch.load(path / name, weights_only=True, mmap=True, map_location='cpu'))
        if any(len(v) != meta['steps'] for v in batch):
            raise ValueError(f'Incomplete states in {name}')
        partition = partitions[meta['data']]
        mask = torch.zeros(partition['count'], dtype=torch.bool)
        mask[partition['held']] = True
        if meta['teacher'] and len(mask) != meta['images']:
            raise ValueError(f'Unexpected image count in {name}')
        valid = mask[batch.index]
        if meta['teacher']:
            train = ~valid
            errors.append(image_errors(batch.gain[train], batch.logits[train], batch.action[train], batch.index[train]))
        held.append(valid)
        chunks.append(batch)
    if not errors:
        raise ValueError('Expected reference sequences')
    held = torch.cat(held).to(device)
    if not held.any() or held.all():
        raise ValueError('Expected separate training and validation images')
    states = BindingBatch(*(torch.cat(v).to(device) for v in zip(*chunks, strict=True)))
    return states, (~held).nonzero().flatten(), held.nonzero().flatten(), torch.cat(errors)


def link_targets(anchor, target, kind, module):
    side = module.side
    x = target // module.ny - anchor // module.ny + side // 2
    y = target % module.ny - anchor % module.ny + side // 2
    inside = (x >= 0) & (x < side) & (y >= 0) & (y < side)
    cell = (x * side + y).masked_fill(~inside, side * side)
    return cell * module.bond_types + kind


def loss_terms(base, updated, target):
    reference = base.log_softmax(1)
    prediction = updated.log_softmax(1)
    kl = (reference.exp() * (reference - prediction)).sum(1)
    return F.nll_loss(prediction, target, reduction='none'), kl


def objective(module, batch, retention, coordinate_retention):
    delta, links, local, axes = module.predict(
        batch.context, batch.edges, batch.visited, batch.energy, batch.prior,
        batch.probabilities, batch.symbols, batch.hidden, batch.logits,
    )
    strength = (batch.gain * batch.confidence).unsqueeze(1)
    logits = module.adjust_symbols(batch.logits, delta, strength)
    column, row = batch.target // module.ny, batch.target % module.ny
    x, y = module.coordinates(batch.x, batch.y, column, batch.action, local, axes, batch.anchor,
                              batch.probabilities, batch.symbols, strength)
    target = link_targets(batch.anchor, batch.target, batch.kind, module)
    spatial = F.cross_entropy(links.flatten(1), target, reduction='none')
    symbol, divergence = loss_terms(batch.logits, logits, batch.action)
    x_loss, x_kl = loss_terms(batch.x, x, column)
    y_loss, y_kl = loss_terms(batch.y, y, row)
    coords = (x_loss + y_loss) * batch.axes
    drift = (x_kl + y_kl) * batch.axes
    loss = (symbol + retention * divergence + .25 * (coords + coordinate_retention * drift) + .06 * spatial).mean()
    with torch.no_grad():
        def misses(a, b):
            return ((a.argmax(1).ne(column) | b.argmax(1).ne(row)) & batch.axes).sum()

        stats = torch.stack((symbol.sum(), coords.sum(), (divergence + .25 * drift).sum(), spatial.sum(),
                             logits.argmax(1).ne(batch.action).sum(), batch.logits.argmax(1).ne(batch.action).sum(),
                             misses(x, y), misses(batch.x, batch.y), batch.axes.sum(),
                             links.flatten(1).argmax(1).ne(target).sum()))
    return loss, stats


def epoch(module, states, indices, args, optimizer=None):
    module.train(optimizer is not None)
    total = torch.zeros(10, device=indices.device, dtype=torch.float64)
    with torch.set_grad_enabled(optimizer is not None):
        for ids in indices.split(args.batch):
            values = (v.index_select(0, ids) for v in states)
            batch = BindingBatch(*(v.float() if v.is_floating_point() else v for v in values))
            loss, stats = objective(module, batch, args.retention, args.coordinate_retention)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(module.parameters(), 1.)
                optimizer.step()
            total += stats
    nll, coord, kl, spatial, errors, base, misses, original, count, links = total.tolist()
    n = len(indices)
    if not count or not math.isfinite(nll + coord + kl + spatial):
        raise ValueError('Invalid binding supervision or nonfinite loss')
    return {
        'nll': nll / n, 'xy': coord / count, 'kl': kl / n, 'spatial': spatial / n,
        'errors': int(errors), 'base': int(base), 'misses': int(misses),
        'original': int(original), 'count': int(count), 'links': int(links),
    }


def train(args):
    if (args.epochs < 1 or args.batch < 1 or args.lr <= 0 or args.replay_weight <= 0
            or min(args.retention, args.coordinate_retention) < 0):
        raise ValueError('Invalid optimizer settings')
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    model = MolnextrModel(args.model, torch.device('cpu'))
    head = model.decoder.decoder['chartok_coords']
    grid = head.neighborhood
    if (grid is None or grid.branch is None or grid.binding is not None
            or head.transition.affinity is None or head.transition.affinity.symbols is None):
        raise ValueError('Expected a branch decoder without atom binding')
    signature = digest(args.model)
    states, training, validation, errors = dataset(args.data, signature, args.groups, 'cuda')
    args.output.mkdir(parents=True)
    config = {
        'arguments': vars(args), 'model': signature, 'manifest': digest(args.data / 'manifest.json'),
        'groups': digest(args.groups), 'training': len(training), 'validation': len(validation),
    }
    (args.output / 'config.json').write_text(json.dumps(config, indent=2, default=str))
    print(signature, len(training), len(validation), flush=True)
    module = AtomBinding(head.tokenizer, model._args.dec_hidden_size, grid.width, grid.side).cuda()
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr / 10)
    best = math.inf
    for step in range(1, args.epochs + 1):
        order = torch.randperm(len(training), device=training.device)
        fit = epoch(module, states, training[order], args, optimizer)
        dev = epoch(module, states, validation, args)
        schedule.step()
        print(json.dumps({'epoch': step, 'fit': fit, 'dev': dev}), flush=True)
        score = dev['nll'] + .25 * dev['xy']
        if score < best:
            best = score
            torch.save({'epoch': step, 'weights': module.state_dict()}, args.output / 'best.pt')
    chosen = torch.load(args.output / 'best.pt', weights_only=True, map_location='cpu')
    grid.binding = module.cpu()
    grid.binding.load_state_dict(chosen['weights'])
    grid.binding_response = calibrate(errors, args.replay_weight)
    model._args.atom_binding = True
    model._args.repair_graph = False
    state = {
        'encoder': model.encoder.state_dict(), 'decoder': model.decoder.state_dict(),
        'args': vars(model._args), 'epoch': chosen['epoch'],
    }
    torch.save(state, args.output / 'model.tmp')
    (args.output / 'model.tmp').replace(args.output / 'model.pth')
    print(chosen['epoch'], digest(args.output / 'model.pth'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('groups', type=Path)
    parser.add_argument('--epochs', type=int, default=28)
    parser.add_argument('--batch', type=int, default=8192)
    parser.add_argument('--lr', type=float, default=.002)
    parser.add_argument('--retention', type=float, default=.1)
    parser.add_argument('--coordinate-retention', type=float, default=.6)
    parser.add_argument('--replay-weight', type=float, default=2.)
    parser.add_argument('--seed', type=int, default=4817)
    train(parser.parse_args())
