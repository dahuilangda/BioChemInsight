import argparse
import json
import random
from itertools import batched
from pathlib import Path

import torch

from training.long_graphs.features import load
from training.long_graphs.train import digest
from utils.MolNexTR.model import MolnextrModel


def check_encoder(encoder, checkpoint):
    reference = torch.load(checkpoint, weights_only=True, map_location='cpu', mmap=True)['encoder']
    current = encoder.state_dict()
    if current.keys() != reference.keys() or any(not torch.equal(v, reference[k]) for k, v in current.items()):
        raise ValueError('Cached features require the same encoder')


def train(args, attach, update):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    feature_model = getattr(args, 'feature_model', args.model)
    samples, train_info = load(args.data, feature_model)
    replay, replay_info = load(args.replay, feature_model)
    model = MolnextrModel(args.model, torch.device('cuda'))
    model.encoder.cpu()
    if feature_model != args.model:
        check_encoder(model.encoder, feature_model)
    module = attach(model)
    steps = (len(samples) + args.batch - 1) // args.batch
    config = dict(model=digest(args.model), feature_model=train_info['model'],
                  data=train_info['data'], replay=replay_info['data'],
                  reference=replay_info['reference'], examples=len(samples), replay_batches=len(replay),
                  steps=steps, epochs=args.epochs, seed=args.seed, batch=args.batch, lr=args.lr,
                  retention=args.retention, coordinate_sampling=args.coordinate_sampling)
    args.output.mkdir(parents=True)
    (args.output / 'run.json').write_text(json.dumps(config, indent=2))
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr)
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
            loss, kl = update(model.decoder.decoder, batch, replay[index],
                              args.coordinate_sampling, args.retention)
            norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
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


def arguments(*, epochs, lr, retention, feature_model=False):
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    if feature_model:
        parser.add_argument('feature_model', type=Path)
    for name in ('data', 'replay', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--epochs', type=int, default=epochs)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--seed', type=int, default=113)
    parser.add_argument('--lr', type=float, default=lr)
    parser.add_argument('--retention', type=float, default=retention)
    parser.add_argument('--coordinate-sampling', type=float, default=0.8)
    args = parser.parse_args()
    if not 0 <= args.coordinate_sampling <= 1:
        parser.error('--coordinate-sampling must be between 0 and 1')
    if min(args.batch, args.epochs, args.lr) <= 0 or args.retention < 0:
        parser.error('Expected positive batch size, epochs and learning rate, and nonnegative retention')
    return args
