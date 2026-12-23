import argparse
import json
import random
from itertools import batched
from pathlib import Path

import torch

from training.long_graphs.features import load
from training.long_graphs.finetune import retention_loss
from training.long_graphs.train import supervised
from utils.MolNexTR.atom_history import AtomHistory
from utils.MolNexTR.model import MolnextrModel


def attach(model):
    decoder = model.decoder.decoder
    head = decoder['chartok_coords']
    if head.history is not None:
        raise ValueError('Checkpoint already uses atom history')
    decoder.requires_grad_(False)
    args = model._args
    args.atom_history = True
    head.history = AtomHistory(head.tokenizer, args.dec_hidden_size, args.encoder_dim // 4).cuda()
    return head.history


def update(decoder, batch, replay, sampling, retention):
    features, grid, labels, indices, edges = zip(*batch)
    examples = list(zip(features, labels, indices, edges, strict=True))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = supervised(decoder, examples, coordinate_sampling=sampling, local_features=torch.stack(grid).cuda())
    loss.backward()
    memory, local, *targets = replay
    with torch.autocast('cuda', dtype=torch.bfloat16):
        kl = retention_loss(decoder, memory.cuda(), *targets, local_features=local.cuda())
    (retention * kl).backward()
    return loss.detach(), kl.detach()


def train(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    samples, train_info = load(args.data, args.model)
    replay, replay_info = load(args.replay, args.model)
    model = MolnextrModel(args.model, torch.device('cuda'))
    history = attach(model)
    model.encoder.cpu()
    steps = (len(samples) + args.batch - 1) // args.batch
    config = dict(model=train_info['model'], data=train_info['data'], replay=replay_info['data'],
                  reference=replay_info['reference'], examples=len(samples), replay_batches=len(replay),
                  steps=steps, epochs=args.epochs, seed=args.seed, batch=args.batch, lr=args.lr,
                  retention=args.retention, coordinate_sampling=args.coordinate_sampling)
    args.output.mkdir(parents=True)
    (args.output / 'run.json').write_text(json.dumps(config, indent=2))
    optimizer = torch.optim.AdamW(history.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, epochs=args.epochs, steps_per_epoch=steps, pct_start=0.1)
    print(json.dumps(config), flush=True)
    for epoch in range(args.epochs):
        order = rng.sample(samples, len(samples))
        for step, batch in enumerate(batched(order, args.batch)):
            index = (epoch * steps + step) % len(replay)
            if index == 0:
                rng.shuffle(replay)
            optimizer.zero_grad(set_to_none=True)
            loss, kl = update(model.decoder.decoder, batch, replay[index], args.coordinate_sampling, args.retention)
            norm = torch.nn.utils.clip_grad_norm_(history.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step % 100 == 0:
                print(json.dumps(dict(epoch=epoch + 1, step=step, supervised=loss.item(),
                                      retention=kl.item(), norm=norm.item())), flush=True)
        state = dict(encoder=model.encoder.state_dict(), decoder=model.decoder.state_dict(),
                     args=vars(model._args), epoch=epoch + 1)
        path = args.output / f'epoch-{epoch + 1}.pth'
        torch.save(state, path.with_suffix('.tmp'))
        path.with_suffix('.tmp').rename(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('model', 'data', 'replay', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--seed', type=int, default=113)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--retention', type=float, default=5.)
    parser.add_argument('--coordinate-sampling', type=float, default=0.8)
    args = parser.parse_args()
    if not 0 <= args.coordinate_sampling <= 1:
        parser.error('--coordinate-sampling must be between 0 and 1')
    train(args)
