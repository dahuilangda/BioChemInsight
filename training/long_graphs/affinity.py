import argparse
import json
import random
from itertools import batched
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.features import check_encoder, load
from training.long_graphs.train import digest
from utils.MolNexTR.bond_affinity import BondAffinity
from utils.MolNexTR.model import MolnextrModel


def span_segments(points, edges):
    i, j = edges.triu(1).nonzero(as_tuple=True)
    segments = torch.stack((points[i], points[j]), 1)
    if not len(segments):
        return segments
    lengths = (segments[:, 0] - segments[:, 1]).norm(dim=-1)
    return segments[lengths >= 3 * lengths.median()]


def segment_targets(points, segments, valid):
    start, end = segments.unbind(2)
    delta = end - start
    relative = points[:, None] - start[:, :, None]
    length = delta.square().sum(-1, keepdim=True)
    t = (relative * delta[:, :, None]).sum(-1) / length.clamp_min(1e-6)
    distance = (relative - t.clamp(0, 1)[..., None] * delta[:, :, None]).square().sum(-1)
    trace = torch.exp(-distance).masked_fill(~valid[:, :, None], 0).amax(1)
    ends = segments.flatten(1, 2)
    active = valid.repeat_interleave(2, 1)
    squared = (points[:, None] - ends[:, :, None]).square().sum(-1)
    nearest = squared.argmin(-1)
    heat = torch.exp(-squared).scatter(2, nearest.unsqueeze(-1), 1.)
    confidence = heat.masked_fill(~active[:, :, None], 0).amax(1)
    return nearest, active, confidence, trace


def heat_loss(logits, targets):
    logits = logits.float()
    probability = logits.sigmoid()
    positive = F.softplus(-logits) * (1 - probability).square() * targets
    negative = F.softplus(logits) * probability.square() * (1 - targets).pow(4)
    return (positive + negative).sum() / targets.sum().clamp_min(len(targets))


def affinity_loss(module, local, segments, valid):
    scale = segments.new_tensor((module.nx - 1, module.ny - 1))
    positions = module.positions.flatten(1, 2)
    indices, active, confidence, trace = segment_targets((positions + 1) * scale / 2, segments * scale, valid)
    query, key, presence, destination, support = module.project(local)
    batch = torch.arange(len(local), device=local.device)[:, None]
    scores = torch.bmm(query[batch, indices], key)
    partner = indices.unflatten(1, (-1, 2)).flip(2).flatten(1)
    link = F.cross_entropy(scores.transpose(1, 2), partner.masked_fill(~active, -100), reduction='sum')
    expected = segments.flip(2).flatten(1, 2) * 2 - 1
    error = F.smooth_l1_loss(destination[batch, indices], expected, beta=.05, reduction='none')
    vectors = (error.sum(-1) * active).sum()
    heat = heat_loss(presence.squeeze(-1), confidence)
    lines = heat_loss(support.squeeze(-1), trace)
    return heat + lines + (link + 2 * vectors) / active.sum().clamp_min(1)


def attach(model):
    args = model._args
    head = model.decoder.decoder['chartok_coords']
    if not getattr(args, 'bounded_transition', False) or head.transition is None:
        raise ValueError('Bond affinity requires bounded atom transitions')
    if head.transition.affinity is not None:
        raise ValueError('Expected atom transitions without bond affinity')
    model.decoder.decoder.requires_grad_(False)
    args.bond_affinity = True
    module = BondAffinity(args.encoder_dim // 4, head.tokenizer.maxx, head.tokenizer.maxy)
    head.transition.affinity = module.to(model.device)
    return module


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    rng = random.Random(args.seed)
    model = MolnextrModel(args.model, torch.device('cuda'))
    model.encoder.cpu()
    check_encoder(model.encoder, args.feature_model)
    module = attach(model)
    samples = []
    datasets = {}
    for directory in args.data:
        features, info = load(directory, args.feature_model, with_points=True)
        if info['data'] in datasets:
            raise ValueError('Duplicate feature manifest')
        datasets[info['data']] = len(features)
        samples.extend((local, span_segments(points, bonds)) for _, local, _, _, bonds, points in features)
    positives = sum(len(segments) for _, segments in samples)
    if not positives:
        raise ValueError('Expected at least one elongated bond')
    config = dict(model=digest(args.model), encoder=digest(args.feature_model), datasets=datasets,
                  examples=len(samples), spans=positives, epochs=args.epochs, batch=args.batch,
                  seed=args.seed, lr=args.lr)
    args.output.mkdir(parents=True)
    (args.output / 'run.json').write_text(json.dumps(config, indent=2))
    print(json.dumps(config), flush=True)
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr)
    steps = (len(samples) + args.batch - 1) // args.batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, epochs=args.epochs, steps_per_epoch=steps)
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(samples)
        for step, group in enumerate(batched(samples, args.batch), 1):
            local, segments = zip(*group, strict=True)
            image = torch.stack(local).cuda()
            padded = pad_sequence(segments, batch_first=True)
            if not padded.size(1):
                padded = padded.new_zeros(len(group), 1, 2, 2)
            padded = padded.cuda()
            mask = padded[:, :, 0].ne(padded[:, :, 1]).any(-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = affinity_loss(module, image, padded, mask)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step % 100 == 0 or step == steps:
                print(json.dumps(dict(epoch=epoch, step=step, loss=loss.item(), norm=norm.item())), flush=True)
        path = args.output / f'epoch-{epoch}.pth'
        state = dict(encoder=model.encoder.state_dict(), decoder=model.decoder.state_dict(),
                     args=vars(model._args), epoch=epoch)
        torch.save(state, path.with_suffix('.tmp'))
        path.with_suffix('.tmp').rename(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    parser.add_argument('feature_model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('data', type=Path, nargs='+')
    parser.add_argument('--seed', type=int, default=113)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch', type=int, default=32)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.lr) <= 0:
        parser.error('Expected positive epochs, batch size and learning rate')
    train(args)
