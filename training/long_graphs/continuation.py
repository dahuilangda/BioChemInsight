import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from training.long_graphs.policy import attach
from training.long_graphs.train import configure_length, digest
from utils.MolNexTR.model import MolnextrModel


def read(path, info):
    if digest(path) != info['sha256']:
        raise ValueError(f'Changed policy data: {path.name}')
    return torch.load(path, weights_only=True, map_location='cpu', mmap=True)


def data(directory, manifest, device):
    rows = [read(directory / f'{key}.pt', info) for key, info in manifest['datasets'].items()]
    return tuple(torch.cat(xs).to(device) for xs in zip(*rows, strict=True))


def scores(module, states):
    symbols = (states.size(-1) - 4) // 3
    prior, evidence, state, logits = states.float().split((symbols, symbols, 4, symbols), -1)
    return logits + module(prior, evidence, state, logits), logits


def objective(module, samples, index, *, conditional=False):
    states, labels, weights = (x[index] for x in samples)
    logits, _ = scores(module, states)
    if conditional:
        logits = logits.index_select(-1, module.indices)
        labels = torch.searchsorted(module.indices, labels)
    losses = F.cross_entropy(logits, labels, reduction='none')
    return (losses * weights).sum() / weights.sum()


def train(args):
    torch.manual_seed(args.seed)
    configs = [json.loads((d / 'manifest.json').read_text()) for d in (args.teacher, args.rollouts)]
    teacher, rollout = configs
    mismatch = any(teacher[k] != rollout[k] for k in ('model', 'encoder', 'max_tokens'))
    if mismatch or digest(args.model) != teacher['model']:
        raise ValueError('Policy features require matching checkpoints and sequence lengths')
    shared = rollout['datasets'].keys() <= teacher['datasets'].keys()
    if 'trajectories' in teacher or 'trajectories' not in rollout or not shared:
        raise ValueError('Expected decoder trajectories from the same training set')
    device = torch.device(args.device)
    model = MolnextrModel(args.model, device)
    model.encoder.cpu()
    configure_length(model, teacher['max_tokens'])
    _, module = attach(model)
    supervised = data(args.teacher, teacher, device)
    generated = data(args.rollouts, rollout, device)
    replay = read(args.teacher / 'replay.pt', teacher['replay']).to(device)
    if not torch.isin(generated[1], module.indices).all():
        raise ValueError('Expected only atom labels along generated trajectories')
    n, m = len(supervised[0]), len(generated[0])
    batches = math.ceil(n / args.batch)
    if m < batches:
        raise ValueError('Too few trajectory targets for the requested batch size')
    config = dict(model=teacher['model'], device=args.device, teacher=digest(args.teacher / 'manifest.json'),
                  rollouts=digest(args.rollouts / 'manifest.json'), teacher_steps=n,
                  rollout_steps=m, replay_steps=len(replay), epochs=args.epochs, batch=args.batch,
                  lr=args.lr, seed=args.seed, retention=args.retention, rollout_weight=args.rollout_weight)
    args.output.mkdir(parents=True)
    (args.output / 'run.json').write_text(json.dumps(config, indent=2))
    print(json.dumps(config), flush=True)
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, epochs=args.epochs, steps_per_epoch=batches, pct_start=.1)
    for epoch in range(1, args.epochs + 1):
        metrics = torch.zeros(3, device=device)
        order = torch.randperm(n, device=device).split(args.batch)
        trajectories = torch.randperm(m, device=device).tensor_split(batches)
        for index, sampled in zip(order, trajectories, strict=True):
            optimizer.zero_grad(set_to_none=True)
            reference = replay[torch.randint(len(replay), (len(index),), device=device)]
            updated, original = scores(module, reference)
            kl = F.kl_div((updated / 2).log_softmax(-1), (original / 2).softmax(-1), reduction='batchmean') * 4
            gold = objective(module, supervised, index)
            free = objective(module, generated, sampled, conditional=True)
            loss = gold + args.rollout_weight * free + args.retention * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            metrics += torch.stack((gold, free, kl)).detach()
        gm, fm, km = (metrics / batches).tolist()
        print(json.dumps(dict(epoch=epoch, supervised=gm, trajectories=fm, retention=km)), flush=True)
    path = args.output / 'model.pth'
    torch.save(dict(encoder=model.encoder.state_dict(), decoder=model.decoder.state_dict(),
                    args=vars(model._args), epoch=args.epochs), path.with_suffix('.tmp'))
    path.with_suffix('.tmp').rename(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('model', 'teacher', 'rollouts', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--seed', type=int, default=131)
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--batch', type=int, default=4096)
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--retention', type=float, default=1.)
    parser.add_argument('--rollout-weight', type=float, default=.5)
    args = parser.parse_args()
    if min(args.batch, args.epochs, args.lr, args.rollout_weight) <= 0 or args.retention < 0:
        parser.error('Expected positive training parameters and nonnegative retention')
    train(args)
