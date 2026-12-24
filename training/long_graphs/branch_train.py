import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from training.long_graphs.branch_data import BranchBatch
from training.long_graphs.coordinate_gain import fit_response
from training.long_graphs.train import digest
from utils.MolNexTR.bond_neighborhood import CoordinateGain
from utils.MolNexTR.branch_decoder import BranchDecoder
from utils.MolNexTR.model import MolnextrModel


def density(offsets, side):
    points = offsets + side // 2
    base = points.floor()
    corners = points.new_tensor([[0, 0], [0, 1], [1, 0], [1, 1]]) + base.unsqueeze(-2)
    weights = (1 - (points.unsqueeze(-2) - corners).abs()).prod(-1)
    inside = ((corners >= 0) & (corners < side)).all(-1)
    indices = corners[..., 0] * side + corners[..., 1]
    target = offsets.new_zeros(len(points), side * side)
    target.scatter_add_(1, indices.masked_fill(~inside, 0).long().flatten(1), (weights * inside).flatten(1))
    return target.clamp_max_(1)


def image_errors(gain, logits, action, index):
    count = torch.bincount(index)
    miss = torch.bincount(index, weights=(logits.argmax(1) != action).float())
    strength = gain.new_zeros(count.size()).scatter_(0, index, gain)
    return torch.stack((strength, miss), 1)[count > 0]


def calibrate(errors, weight):
    strength, miss = errors.double().unbind(1)
    update = torch.stack((strength, miss.square()), 1)[miss > 0]
    replay = torch.stack((strength, torch.ones_like(strength)), 1)[miss == 0]
    response = CoordinateGain().double()
    fit_response(response, update, replay, weight)
    return response.float()


def dataset(paths, signature):
    files, chunks, errors = {}, [], []
    for path in paths:
        manifest = json.loads((path / 'manifest.json').read_text())
        if manifest['model'] != signature or manifest['task'] != 'branch':
            raise ValueError(f'Incompatible model for {path}')
        for name, meta in sorted(manifest['files'].items()):
            expected = f"{meta['data']}-{'truth' if meta['teacher'] else 'trace'}.pt"
            if name != expected or name in files or digest(path / name) != meta['sha256']:
                raise ValueError(f'Duplicate or corrupt states in {name}')
            files[name] = meta
            batch = BranchBatch(*torch.load(path / name, weights_only=True, mmap=True, map_location='cpu'))
            if any(len(v) != meta['steps'] for v in batch):
                raise ValueError(f'Incomplete states in {name}')
            if meta['teacher']:
                errors.append(image_errors(batch.gain, batch.logits, batch.action, batch.index))
            held = (batch.index + int(meta['data'][:8], 16)) % 37 == 0
            chunks.append((*batch[:-1], held))
    if not errors:
        raise ValueError('Calibration requires reference sequences')
    *states, held = [torch.cat(v).cuda() for v in zip(*chunks, strict=True)]
    if not held.any() or held.all():
        raise ValueError('Expected separate training and validation images')
    return states, (~held).nonzero().flatten(), held.nonzero().flatten(), files, torch.cat(errors)


def objective(module, batch, retention):
    features, bonds, seen, hidden, logits, gain, action, count, offsets = batch
    delta, pred = module(features, bonds, seen, hidden, logits)
    base = logits.log_softmax(1)
    updated = (logits + gain[:, None] * delta).log_softmax(1)
    kl = (base.exp() * (base - updated)).sum(1)
    nll = F.nll_loss(updated, action, reduction='none')
    degree = F.cross_entropy(pred[:, :4], count, reduction='none')
    target = density(offsets, math.isqrt(bonds.size(-1)))
    local = F.binary_cross_entropy_with_logits(pred[:, 4:], target, reduction='none').sum(1)
    loss = (nll + retention * kl + .15 * degree + .035 * local).mean()
    with torch.no_grad():
        valid = action >= 0
        errors = (updated.argmax(1) != action) & valid
        original = (base.argmax(1) != action) & valid
        metrics = torch.stack((nll.sum(), valid.sum(), errors.sum(), original.sum(), kl.sum(),
                               (pred[:, :4].argmax(1) != count).sum(), local.sum()))
    return loss, metrics.detach()


def epoch(module, states, indices, args, optimizer=None):
    module.train(optimizer is not None)
    total = torch.zeros(7, device=indices.device)
    with torch.set_grad_enabled(optimizer is not None):
        for ids in indices.split(args.batch):
            samples = (v.index_select(0, ids) for v in states)
            batch = [v.float() if v.is_floating_point() else v for v in samples]
            loss, metrics = objective(module, batch, args.retention)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(module.parameters(), 1.)
                optimizer.step()
            total += metrics
    nll, valid, errors, base, kl, count, local = total.tolist()
    if not valid or not math.isfinite(nll + kl + local):
        raise ValueError('Invalid branch supervision or nonfinite loss')
    return dict(nll=nll / valid, errors=int(errors), base=int(base), actions=int(valid),
                kl=kl / len(indices), count=int(count), local=local / len(indices))


def train(args):
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    if args.epochs < 1 or args.batch < 1 or args.retention < 0 or args.replay_weight <= 0:
        raise ValueError('Invalid optimizer settings')
    model = MolnextrModel(args.model, torch.device('cpu'))
    head = model.decoder.decoder['chartok_coords']
    grid = head.neighborhood
    if grid is None or grid.response is None or grid.branch is not None:
        raise ValueError('Expected a calibrated neighborhood without branch prediction')
    signature = digest(args.model)
    states, training, validation, files, errors = dataset(args.data, signature)
    args.output.mkdir(parents=True)
    config = dict(arguments=vars(args), model=signature, files=files,
                  training=len(training), validation=len(validation))
    (args.output / 'config.json').write_text(json.dumps(config, indent=2, default=str))
    print(signature, len(training), len(validation), flush=True)
    module = BranchDecoder(grid.start, model._args.dec_hidden_size, grid.width, grid.side).cuda()
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr / 10)
    best = math.inf
    for step in range(1, args.epochs + 1):
        order = torch.randperm(len(training), device=training.device)
        fit = epoch(module, states, training[order], args, optimizer)
        dev = epoch(module, states, validation, args)
        schedule.step()
        print(json.dumps(dict(epoch=step, fit=fit, dev=dev)), flush=True)
        if dev['nll'] < best:
            best = dev['nll']
            torch.save(dict(epoch=step, weights=module.state_dict()), args.output / 'best.pt')
    chosen = torch.load(args.output / 'best.pt', weights_only=True, map_location='cpu')
    grid.branch = module.cpu()
    grid.branch.load_state_dict(chosen['weights'])
    model._args.repair_graph = False
    model._args.branch_decoder = True
    grid.branch_response = calibrate(errors, args.replay_weight)
    model._args.branch_calibrated = True
    state = dict(encoder=model.encoder.state_dict(), decoder=model.decoder.state_dict(),
                 args=vars(model._args), epoch=chosen['epoch'])
    torch.save(state, args.output / 'model.tmp')
    (args.output / 'model.tmp').replace(args.output / 'model.pth')
    print(chosen['epoch'], digest(args.output / 'model.pth'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('data', type=Path, nargs='+')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=8192)
    parser.add_argument('--lr', type=float, default=.002)
    parser.add_argument('--retention', type=float, default=.4)
    parser.add_argument('--replay-weight', type=float, default=4.)
    parser.add_argument('--seed', type=int, default=3409)
    train(parser.parse_args())
