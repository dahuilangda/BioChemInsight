import argparse
import csv
import gc
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.features import check_encoder, load
from training.long_graphs.train import configure_length, digest, prepare
from utils.MolNexTR.atom_refiner import AtomRefiner
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.tokenization import PAD_ID

SIDE = 96
MODES = ('truth', 'emitted')
TRUST = (.25, .5, 1.)
GROUPS = ('all', 'near', *(f'trust<{limit}' for limit in TRUST))


def sources(items):
    groups = {}
    for item in items:
        name, _, path = item.partition('=')
        if not name or not path:
            raise ValueError(f'Expected DOMAIN=SOURCE, got {item}')
        groups.setdefault(name, []).append(Path(path))
    return groups


def coordinate_mask(tokenizer, tokens):
    start = tokenizer.offset
    return (tokens >= start) & (tokens < start + tokenizer.maxx + tokenizer.maxy)


def nearest(reference, target, valid):
    others = torch.where(valid[..., None], target, torch.full_like(target, 1e3))
    distance = (reference[:, :, None] - others[:, None, :]).norm(dim=-1) * SIDE
    distance = distance.masked_fill(torch.eye(distance.size(1), dtype=torch.bool, device=distance.device), torch.inf)
    return (reference - target).norm(dim=-1) * SIDE < distance.min(dim=-1).values


def grouped(samples, sizes, budget, limit):
    order = sorted(range(len(samples)), key=lambda index: sizes[index])
    groups, current, tokens = [], [], 0
    for index in order:
        if current and (len(current) == limit or tokens + sizes[index] > budget):
            groups.append([samples[position] for position in current])
            current, tokens = [], 0
        current.append(index)
        tokens += sizes[index]
    if current:
        groups.append([samples[position] for position in current])
    return groups


def prepared(model, row):
    try:
        return prepare(model, row, with_points=True)
    except ValueError:
        return None


def imaged(model, rows, device, workers, fine):
    with ThreadPoolExecutor(workers) as pool:
        items = [item for item in pool.map(lambda row: prepared(model, row), rows) if item is not None]
    if not items:
        return []
    with torch.no_grad():
        memory, layers = model.encoder(torch.stack([image for image, _ in items]).to(device))
    return [(memory[index].cpu(), layers[1][index].float().cpu(),
             layers[0][index].half().cpu() if fine else None, *target[:2], target[3])
            for index, (_, target) in enumerate(items)]


def extract(module, samples, device):
    labels = pad_sequence([sample[3] for sample in samples], batch_first=True, padding_value=PAD_ID).to(device)
    indices = pad_sequence([sample[4] for sample in samples], batch_first=True).to(device)
    memory = torch.stack([sample[0] for sample in samples]).to(device)
    stages = [torch.stack([sample[level] for sample in samples]).to(device).float()
              for level in ((2,) if samples[0][2] is not None else ()) + (1,)]
    target = pad_sequence([sample[5] for sample in samples], batch_first=True).to(device)
    head = module.decoder['chartok_coords']
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        logits, truth, hidden = head(memory, labels, None, local_features=stages[-1])
        tokens = labels.clone()
        tokens[:, 1:] = torch.where(coordinate_mask(head.tokenizer, truth), logits.argmax(-1), truth)
        emitted = head(memory, tokens, None, local_features=stages[-1])[2]
    valid = indices.ne(0)
    item = {'stages': tuple(stage.half().cpu() for stage in stages), 'indices': indices.cpu(), 'target': target.cpu(),
            'valid': valid.cpu(), 'states': {}, 'near': {}}
    for mode, sequence, states in zip(MODES, (labels, tokens), (hidden, emitted), strict=True):
        reference = module.atom_context(states, indices, sequence, stages)[2]
        item['states'][mode] = (sequence.cpu(), states.half().cpu())
        item['near'][mode] = nearest(reference, target, valid).cpu()
    return item


def context(module, item, mode, device):
    sequence, states = item['states'][mode]
    return module.atom_context(states.to(device), item['indices'], sequence, [stage.to(device) for stage in item['stages']])


def features(module, model, samples, args, device, sizes):
    batches = []
    for group in grouped(samples, sizes, args.budget, min(args.samples, 16) if args.images else args.samples):
        group = (imaged(model, group, device, args.workers, args.fine) if args.images
                   else [(sample[0], sample[1], None, sample[2], sample[3], sample[5]) for sample in group])
        if group:
            batches.append(extract(module, group, device))
    return batches


def refine(refiner, atoms, scales, reference):
    return refiner(atoms, [scale.float() for scale in scales], reference)


def objective(position, spread, target, valid):
    if spread is None:
        return F.smooth_l1_loss(position[valid] * SIDE, target[valid] * SIDE)
    error, scale = (position - target).abs()[valid] * (SIDE // 2), spread[valid]
    return (error / scale + scale.log()).sum(-1).mean()


def summarize(error, reference, trusted=None):
    report = {'within_half': float((error <= .5).double().mean()), 'within_1': float((error <= 1).double().mean()),
              'within_2': float((error <= 2).double().mean()), 'far': float((error > 16).double().mean()),
              'median': float(error.median()), 'p99': float(error.quantile(.99)),
              'reference_median': float(reference.median()), 'reference_far': float((reference > 16).double().mean()),
              'atoms': error.numel()}
    if trusted is not None:
        report['trusted'] = float(trusted.mean())
    return report


def evaluate(module, batches, device):
    totals = {mode: {group: [] for group in GROUPS} for mode in MODES}
    module.eval()
    with torch.inference_mode():
        for batch in batches:
            for mode in MODES:
                sequence, states = batch['states'][mode]
                states, sequence = states.to(device), sequence.to(device)
                indices = batch['indices'].to(device)
                stages = [stage.to(device) for stage in batch['stages']]
                target, valid = batch['target'].to(device), batch['valid'].to(device)
                atoms, scales, reference = module.atom_context(states, indices, sequence, stages)
                position = module.atom_refiner(atoms, scales, reference)[0]
                error = ((position - target) * SIDE).norm(dim=-1)
                distance = ((reference - target) * SIDE).norm(dim=-1)
                totals[mode]['all'].append((error[valid], distance[valid]))
                near = valid & batch['near'][mode].to(device)
                totals[mode]['near'].append((error[near], distance[near]))
                for limit in TRUST if module.atom_refiner.uncertainty else ():
                    module.atom_refiner_trust = limit
                    kept, _, trusted = module.refine_atoms(states, indices, sequence, stages)
                    totals[mode][f'trust<{limit}'].append((((kept - target) * SIDE).norm(dim=-1)[valid], distance[valid],
                                                          (trusted & valid).sum().reshape(1) / valid.sum()))
    return {mode: {group: summarize(*[torch.cat(part).cpu() for part in zip(*rows, strict=True)])
                   for group, rows in groups.items() if rows} for mode, groups in totals.items()}


def train(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda')
    model = MolnextrModel(args.model, torch.device('cpu'))
    check_encoder(model.encoder.cpu(), args.feature_model)
    configure_length(model, args.max_tokens)
    module = model.decoder.to(device).eval().requires_grad_(False)
    head = module.decoder['chartok_coords']
    if not head.tokenizer.sep_xy:
        raise ValueError('Separate coordinate tokens required')
    widths = [model._args.encoder_dim // 4]
    if args.fine:
        widths.insert(0, model._args.encoder_dim // 8)
    module.atom_refiner_fine = args.fine
    module.atom_refiner = AtomRefiner(model._args.dec_hidden_size, widths, layers=args.layers,
                                      uncertainty=args.uncertainty).to(device).requires_grad_(True)
    if args.images:
        model.encoder.to(device).eval().requires_grad_(False)
    training, validation, sizes = {}, {}, {}
    for name, paths in sources(args.data).items():
        samples = []
        for path in paths:
            if args.images:
                with path.open() as stream:
                    part = [row for row in csv.DictReader(stream) if row.get('split', 'train') == 'train']
                key = str(path.resolve())
            else:
                part, info = load(path, args.feature_model, with_points=True)
                key = info['data']
            if key in sizes:
                raise ValueError(f'Repeated dataset: {path}')
            sizes[key] = {'path': str(path), 'count': len(part)}
            samples.extend(part)
        rng.shuffle(samples)
        validation[name] = samples[::args.validation_stride]
        training[name] = [sample for index, sample in enumerate(samples) if index % args.validation_stride]
    quota = {name: int(size) for name, _, size in (item.partition('=') for item in args.quota)}
    if (set(args.holdout) | set(quota)) - training.keys():
        raise ValueError('Held-out domains and quotas must name datasets')
    pool = []
    for name, samples in training.items():
        if name not in args.holdout:
            pool.extend(rng.sample(samples, min(quota.get(name, args.per_domain), len(samples))))

    def lengths(samples):
        return [len(json.loads(sample['node_coords'])) * 3 + 2 if args.images else len(sample[2]) for sample in samples]

    fitting = features(module, model, pool, args, device, lengths(pool))
    held = {name: features(module, model, samples, args, device, lengths(samples)) for name, samples in validation.items()}
    counts = {name: len(samples) for name, samples in training.items()}
    del model, pool, training, validation
    gc.collect()
    torch.cuda.empty_cache()
    refiner = module.atom_refiner
    optimizer = torch.optim.AdamW(refiner.parameters(), lr=args.lr, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, epochs=args.epochs, steps_per_epoch=len(fitting),
                                                   pct_start=.1)
    args.output.mkdir(parents=True)
    (args.output / 'config.json').write_text(json.dumps(
        {'arguments': vars(args), 'model': digest(args.model), 'encoder': digest(args.feature_model), 'datasets': sizes,
         'training': counts, 'widths': widths,
         'validation': {name: sum(int(batch['valid'].sum()) for batch in batches) for name, batches in held.items()},
         'fitting': sum(int(batch['valid'].sum()) for batch in fitting)}, indent=2, default=str))
    print(json.dumps({'fitting': sum(int(batch['valid'].sum()) for batch in fitting), 'steps': len(fitting)}), flush=True)
    mode = 'truth' if args.teacher_forced else 'emitted'
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(fitting)
        refiner.train()
        total = torch.zeros((), device=device, dtype=torch.float64)
        for batch in fitting:
            atoms, scales, reference = context(module, batch, mode, device)
            position, _, _, spread = refine(refiner, atoms, scales, reference)
            loss = objective(position, spread, batch['target'].to(device), batch['valid'].to(device) & batch['near'][mode].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            total += loss.detach()
        report = {name: evaluate(module, batches, device) for name, batches in held.items()}
        print(json.dumps({'epoch': epoch, 'loss': float(total / len(fitting)), 'held': report}), flush=True)
        torch.save({'decoder': {'atom_refiner.' + key: value for key, value in refiner.state_dict().items()},
                    'epoch': epoch,
                    'args': {'atom_refiner': True, 'atom_refiner_fine': args.fine, 'atom_refiner_layers': args.layers}},
                   args.output / f'epoch-{epoch}.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('model', 'feature_model', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('data', nargs='+')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--budget', type=int, default=8192)
    parser.add_argument('--samples', type=int, default=96)
    parser.add_argument('--per-domain', type=int, default=4000)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--layers', type=int, default=3)
    parser.add_argument('--images', action='store_true')
    parser.add_argument('--fine', action='store_true')
    parser.add_argument('--uncertainty', action='store_true')
    parser.add_argument('--teacher-forced', action='store_true')
    parser.add_argument('--holdout', nargs='*', default=[])
    parser.add_argument('--quota', nargs='*', default=[])
    parser.add_argument('--validation-stride', type=int, default=20)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--max-tokens', type=int)
    parser.add_argument('--seed', type=int, default=97)
    args = parser.parse_args()
    if (min(args.epochs, args.budget, args.samples, args.per_domain, args.lr) <= 0
            or not 1 <= args.layers <= 5 or args.max_tokens is not None and args.max_tokens < 1 or args.workers < 1
            or args.validation_stride < 2 or args.fine and not args.images
            or any(not item.partition('=')[2].isdigit() for item in args.quota)):
        parser.error('Expected positive epochs, budget, sample limit, domain quota and learning rate, one to five layers, '
                     'and image sources for the fine scale')
    train(args)
