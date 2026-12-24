import argparse
import json
import random
from collections import defaultdict
from itertools import batched
from pathlib import Path

import torch

from training.long_graphs.features import check_encoder, load, load_replay
from training.long_graphs.revisits import load_prefixes, revisit_loss
from training.long_graphs.train import configure_length, digest
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.utils import FORMAT_INFO


def batch_groups(samples, batch, max_tokens, max_atoms):
    if not samples:
        raise ValueError('Empty feature set')
    groups = defaultdict(list)
    budget = batch * FORMAT_INFO['chartok_coords']['max_len'] ** 2
    for sample in samples:
        length, atoms = len(sample[2]), len(sample[3])
        if not length or length > max_tokens or atoms > max_atoms:
            raise ValueError(f'Unsupported graph with {length} tokens and {atoms} atoms')
        size = max(1, min(batch, budget // length ** 2))
        groups[size].append(sample)
    return groups


def batches(groups, rng):
    result = []
    for size, samples in groups.items():
        result.extend(batched(rng.sample(samples, len(samples)), size))
    if len(groups) > 1:
        rng.shuffle(result)
    return result


def train(args, attach, update, *, with_points=False, parameter_groups=None):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    feature_model = getattr(args, 'feature_model', args.model)
    samples, train_info = load(args.data, feature_model, with_points=with_points)
    datasets = {train_info['data']: samples}
    for path in args.additional_data:
        additional, info = load(path, feature_model, with_points=with_points)
        if info['data'] in datasets:
            raise ValueError('Duplicate training set')
        datasets[info['data']] = additional
    samples = [sample for dataset in datasets.values() for sample in dataset]
    replay, replay_info = load_replay(args.replay, feature_model)
    model = MolnextrModel(args.model, torch.device('cuda'))
    model.encoder.cpu()
    if feature_model != args.model:
        check_encoder(model.encoder, feature_model)
    module = attach(model)
    max_tokens, max_atoms = configure_length(model, args.max_tokens)
    groups = batch_groups(samples, args.batch, max_tokens, max_atoms)
    steps = sum((len(rows) + size - 1) // size for size, rows in groups.items())
    params = parameter_groups(module, args.lr) if parameter_groups else [dict(params=module.parameters(), lr=args.lr)]
    rates = [group['lr'] for group in params]
    config = dict(model=digest(args.model), feature_model=train_info['model'],
                  with_points=with_points, learning_rates=rates,
                  data=train_info['data'], additional_data=list(datasets)[1:], replay=replay_info['data'],
                  max_tokens=max_tokens, max_atoms=max_atoms,
                  reference=replay_info['reference'], reference_batch_invariant=True,
                  examples=len(samples), replay_batches=len(replay),
                  steps=steps, epochs=args.epochs, seed=args.seed, batch=args.batch, lr=args.lr,
                  retention=args.retention, coordinate_sampling=args.coordinate_sampling)
    if hasattr(args, 'span_weight'):
        config['span_weight'] = args.span_weight
    for key in ('adaptive_transition', 'transition_coverage', 'bounded_transition', 'bond_forecast',
                'bond_affinity', 'endpoint_symbols', 'sparse_decay'):
        if hasattr(model._args, key):
            config[key] = getattr(model._args, key)
    prefixes = []
    if getattr(args, 'traces', None):
        prefixes, checksum = load_prefixes(args.traces, config['model'], datasets,
                                           module['chartok_coords'].tokenizer, max_tokens)
        config.update(traces=checksum, prefixes=len(prefixes), revisit_weight=args.revisit_weight)
        prefix_rng = random.Random(args.seed)
    args.output.mkdir(parents=True)
    (args.output / 'run.json').write_text(json.dumps(config, indent=2))
    optimizer = torch.optim.AdamW(params)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, rates, epochs=args.epochs, steps_per_epoch=steps, pct_start=0.1)
    print(json.dumps(config), flush=True)
    for epoch in range(args.epochs):
        for step, batch in enumerate(batches(groups, rng)):
            index = (epoch * steps + step) % len(replay)
            if index == 0:
                rng.shuffle(replay)
            optimizer.zero_grad(set_to_none=True)
            loss, kl = update(model.decoder.decoder, batch, replay[index],
                              args.coordinate_sampling, args.retention)
            if prefixes:
                offset = (epoch * steps + step) % len(prefixes)
                if offset == 0:
                    prefix_rng.shuffle(prefixes)
                penalty = revisit_loss(module['chartok_coords'], [prefixes[offset]])
                (args.revisit_weight * penalty).backward()
            norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step % 100 == 0:
                metrics = dict(epoch=epoch + 1, step=step, supervised=loss.item(),
                               retention=kl.item(), norm=norm.item())
                if prefixes:
                    metrics['revisit'] = penalty.item()
                print(json.dumps(metrics), flush=True)
        state = dict(encoder=model.encoder.state_dict(), decoder=model.decoder.state_dict(),
                     args=vars(model._args), epoch=epoch + 1)
        path = args.output / f'epoch-{epoch + 1}.pth'
        torch.save(state, path.with_suffix('.tmp'))
        path.with_suffix('.tmp').rename(path)


def arguments(*, epochs, lr, retention, feature_model=False, refinement=False, spans=False, parser=None):
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    if feature_model:
        parser.add_argument('feature_model', type=Path)
    for name in ('data', 'replay', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--additional-data', type=Path, nargs='+', default=[])
    parser.add_argument('--max-tokens', type=int)
    parser.add_argument('--epochs', type=int, default=epochs)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--seed', type=int, default=113)
    parser.add_argument('--lr', type=float, default=lr)
    parser.add_argument('--retention', type=float, default=retention)
    parser.add_argument('--coordinate-sampling', type=float, default=0.8)
    if spans:
        parser.add_argument('--span-weight', type=float, default=0.)
    if refinement:
        parser.add_argument('--traces', type=Path)
        parser.add_argument('--revisit-weight', type=float, default=.005)
        parser.add_argument('--refinement-lr', type=float, default=3e-4)
    args = parser.parse_args()
    if spans and not 0 <= args.span_weight < float('inf'):
        parser.error('Expected a finite nonnegative span weight')
    if refinement and min(args.refinement_lr, args.revisit_weight) <= 0:
        parser.error('Expected a positive refinement rate and revisit weight')
    if not 0 <= args.coordinate_sampling <= 1:
        parser.error('--coordinate-sampling must be between 0 and 1')
    if min(args.batch, args.epochs, args.lr) <= 0 or args.retention < 0:
        parser.error('Expected positive batch size, epochs and learning rate, and nonnegative retention')
    return args
