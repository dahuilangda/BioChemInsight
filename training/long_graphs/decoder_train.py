import argparse
import copy
import json
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.bonds import pair_nll, pair_targets
from training.long_graphs.features import check_encoder, load
from training.long_graphs.train import (
    adjacent_coordinates,
    configure_length,
    coordinate_inputs,
    digest,
)
from utils.MolNexTR.domain_adapter import DomainAdapter
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.tokenization import PAD_ID


class OpenGate:
    def __init__(self, density):
        self.rows = None
        self.hook = density.register_forward_hook(self.apply)

    def apply(self, module, args, output):
        delta, scale, maps = output
        if self.rows is not None and self.rows.any():
            scale = torch.where(self.rows.view(-1, 1, 1), torch.ones_like(scale), scale)
        return delta, scale, maps

    def remove(self):
        self.hook.remove()


def partition(samples, budget, limit):
    order = sorted(samples, key=lambda sample: len(sample[2]))
    groups, start = [], 0
    while start < len(order):
        size = min(limit, max(1, budget // len(order[start][2])))
        groups.append(order[start:start + size])
        start += size
    return groups


def objective(decoder, batch, sampling, device, reference=None, retention=0., gate=None, routing=0.):
    head = decoder['chartok_coords']
    if gate is not None:
        gate.rows = torch.tensor([sample[6] for sample in batch], device=device)
    labels = pad_sequence([sample[2] for sample in batch], batch_first=True, padding_value=PAD_ID).to(device)
    indices = pad_sequence([sample[3] for sample in batch], batch_first=True).to(device)
    memory = torch.stack([sample[0] for sample in batch]).to(device)
    local = torch.stack([sample[1] for sample in batch]).to(device).float()
    truth, pairs = pair_targets([sample[4] for sample in batch], indices.size(1), labels.device)
    anchors = torch.tensor([sample[5] for sample in batch], device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        inputs = coordinate_inputs(head, memory, labels, sampling, local_features=local) if sampling else labels
        logits, _, hidden = head(memory, inputs, None, local_features=local)
        scores = decoder['edges'](hidden, indices)['edges']
        if reference is not None and retention and anchors.any():
            rows = anchors.nonzero().flatten()
            with torch.no_grad():
                base, _, _ = reference(memory[rows], labels[rows], None, local_features=local[rows])
            target = base.float().softmax(-1)
            output = logits.float()[rows].log_softmax(-1)
            valid = labels[rows, 1:].ne(PAD_ID)
            anchored = valid.sum()
            drift = (F.kl_div(output, target, reduction='none').sum(-1) * valid).sum() / anchored.clamp_min(1)
        else:
            anchored, drift = torch.zeros((), device=device), logits.sum() * 0.
        token_loss = F.cross_entropy(logits.float().transpose(1, 2), labels[:, 1:], ignore_index=PAD_ID)
        bond_loss = pair_nll(scores, truth, pairs)
        if routing and head.domain is not None:
            domains = torch.tensor([sample[7] for sample in batch], device=device)
            known = domains.ge(0)
            guide = (F.cross_entropy(head.domain.logits(head.enc_transform(memory))[known].float(), domains[known])
                     if known.any() else memory.sum() * 0.)
        else:
            guide = memory.sum() * 0.
    with torch.no_grad():
        target = labels[:, 1:]
        chosen = logits.argmax(-1)
        valid = target.ne(PAD_ID)
        wrong = chosen.ne(target) & valid
        adjacent = adjacent_coordinates(target, chosen, head.tokenizer)
        linked = (pairs & truth.ne(0)).sum()
        stats = (token_loss * valid.sum(), bond_loss * linked, valid.sum(), linked, wrong.sum(), (wrong & adjacent).sum(),
                 drift.detach() * anchored, anchored)
    return token_loss + bond_loss + retention * drift + routing * guide, torch.stack(stats)


def epoch_pass(module, groups, args, device, optimizer=None, schedule=None, reference=None, gate=None):
    training = optimizer is not None
    totals = torch.zeros(8, device=device, dtype=torch.float64)
    module.train(training)
    try:
        with torch.set_grad_enabled(training):
            for batch in groups:
                loss, stats = objective(module.decoder, batch, args.sampling, device, reference, args.retention, gate,
                                      args.routing)
                totals += stats
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    if schedule is not None:
                        schedule.step()
    finally:
        module.eval()
    nll, links, count, bonded, wrong, adjacent, drift, anchored = totals.tolist()
    if not count or not bonded or not math.isfinite(nll + links + drift):
        raise ValueError('Invalid decoder loss')
    return {'nll': nll / count, 'links': links / bonded, 'wrong': int(wrong), 'adjacent': int(adjacent),
            'tokens': int(count), 'drift': drift / max(anchored, 1.), 'anchored': int(anchored)}


def split(samples, held):
    mask = torch.zeros(len(samples), dtype=torch.bool)
    mask[held] = True
    return [sample for sample, keep in zip(samples, mask, strict=True) if not keep], \
           [sample for sample, keep in zip(samples, mask, strict=True) if keep]


def dataset(paths, feature_model, groups, anchors=(), short=0, opened=(), free=(), domains=None):
    training, held, sizes = [], [], {}
    for path in paths:
        samples, info = load(path, feature_model)
        if info['data'] in sizes:
            raise ValueError(f'Repeated dataset: {path}')
        part = groups[info['data']]
        if part['count'] != len(samples):
            raise ValueError(f'Validation groups do not match {path}')
        sizes[info['data']] = len(samples)
        train, valid = split(samples, part['held'])
        path = path.resolve()
        opened_ = path in opened
        pinned = path in free or not short
        domain = next((label for source, label in (domains or {}).items() if source.resolve() == path), -1)
        training.extend((*sample, path in anchors or not pinned and len(sample[2]) <= short, opened_, domain)
                        for sample in train)
        held.extend((*sample, path in anchors or not pinned and len(sample[2]) <= short, opened_, domain)
                    for sample in valid)
    if not training or not held:
        raise ValueError('Expected separate training and validation images')
    return training, held, sizes


def head_parameters(module):
    head = module.decoder['chartok_coords']
    if head.domain is not None:
        yield from head.domain.parameters()
    for name in ('pointer', 'transition', 'neighborhood', 'history'):
        yield from getattr(head, name).parameters()
    yield from head.decoder.long_context.parameters()


def trainable(module, heads_only):
    module.requires_grad_(not heads_only)
    if heads_only:
        for parameter in head_parameters(module):
            parameter.requires_grad_(True)
    return [parameter for parameter in module.parameters() if parameter.requires_grad]


def parameter_groups(module, args):
    parameters = trainable(module, args.heads_only)
    if args.trunk_lr is None or args.heads_only:
        return [{'params': parameters, 'lr': args.lr}]
    heads = {id(parameter) for parameter in head_parameters(module)}
    return [{'params': [p for p in parameters if id(p) in heads], 'lr': args.lr},
            {'params': [p for p in parameters if id(p) not in heads], 'lr': args.trunk_lr}]


def train(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda')
    model = MolnextrModel(args.model, torch.device('cpu'))
    check_encoder(model.encoder.cpu(), args.feature_model)
    configure_length(model, args.max_tokens)
    anchors = {path.resolve() for path in args.anchor}
    if anchors - {path.resolve() for path in args.data}:
        raise ValueError('Retention anchors must be training datasets')
    chosen = {path.resolve() for path in args.data}
    opened, free = {path.resolve() for path in args.open_gate}, {path.resolve() for path in args.free}
    if (anchors | opened | free) - chosen:
        raise ValueError('Anchors, opened gates and free datasets must be training datasets')
    labels = {}
    for index, name in enumerate(args.domain_labels, 1):
        for path in Path(name).read_text().split():
            labels[Path(path).resolve()] = index
    if set(labels) - chosen:
        raise ValueError('Domain labels must name training datasets')
    if labels and max(labels.values()) > args.domain_routes:
        raise ValueError('More domain labels than routes')
    training, held, sizes = dataset(args.data, args.feature_model, json.loads(args.groups.read_text()), anchors,
                                    args.anchor_tokens, opened, free, labels)
    args.output.mkdir(parents=True)
    config = {'arguments': vars(args), 'model': digest(args.model), 'encoder': digest(args.feature_model),
              'learning_rates': [args.lr] if args.trunk_lr is None or args.heads_only else [args.lr, args.trunk_lr],
              'groups': digest(args.groups), 'datasets': sizes, 'training': len(training), 'validation': len(held)}
    (args.output / 'config.json').write_text(json.dumps(config, indent=2, default=str))
    print(json.dumps({'training': len(training), 'validation': len(held)}), flush=True)
    model._args.repair_graph = False
    encoder, module = model.encoder.state_dict(), model.decoder.to(device)
    head = module.decoder['chartok_coords']
    reference = None
    if args.retention:
        reference = copy.deepcopy(head).eval().requires_grad_(False)
    if args.domain:
        if head.domain is not None:
            raise ValueError('The starting decoder already has a domain adapter')
        head.domain = DomainAdapter(model._args.dec_hidden_size, args.domain_rank, args.domain_routes)
        head.domain.attach(head.decoder.transformer_layers)
        model._args.domain_adapter, model._args.domain_rank = True, args.domain_rank
        model._args.domain_routes = args.domain_routes
    groups = parameter_groups(module, args)
    gate = OpenGate(head.density)
    fitting = partition(training, args.budget, args.samples)
    validation = partition(held, args.budget, args.samples)
    optimizer = torch.optim.AdamW(groups, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [group['lr'] for group in groups], epochs=args.epochs, steps_per_epoch=len(fitting), pct_start=.1,
        cycle_momentum=False)
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(fitting)
        fit = epoch_pass(module, fitting, args, device, optimizer, schedule, reference, gate)
        dev = epoch_pass(module, validation, args, device, reference=reference, gate=gate)
        print(json.dumps({'epoch': epoch, 'fit': fit, 'dev': dev,
                          'memory': round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)
        state = {'encoder': encoder, 'decoder': {k: v.cpu() for k, v in module.state_dict().items()},
                 'args': vars(model._args), 'epoch': epoch}
        path = args.output / f'epoch-{epoch}.pth'
        torch.save(state, path.with_suffix('.tmp'))
        path.with_suffix('.tmp').rename(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('model', 'feature_model', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('data', type=Path, nargs='+')
    parser.add_argument('--groups', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--budget', type=int, default=8192)
    parser.add_argument('--samples', type=int, default=96)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--trunk-lr', type=float)
    parser.add_argument('--sampling', type=float, default=0.)
    parser.add_argument('--heads-only', action='store_true')
    parser.add_argument('--retention', type=float, default=0.)
    parser.add_argument('--anchor', type=Path, nargs='*', default=[])
    parser.add_argument('--anchor-tokens', type=int, default=0)
    parser.add_argument('--open-gate', type=Path, nargs='*', default=[])
    parser.add_argument('--free', type=Path, nargs='*', default=[])
    parser.add_argument('--domain', action='store_true')
    parser.add_argument('--domain-rank', type=int, default=16)
    parser.add_argument('--domain-routes', type=int, default=1)
    parser.add_argument('--routing', type=float, default=0.)
    parser.add_argument('--domain-labels', type=Path, nargs='*', default=[])
    parser.add_argument('--max-tokens', type=int)
    parser.add_argument('--seed', type=int, default=5017)
    args = parser.parse_args()
    if (min(args.epochs, args.budget, args.samples, args.lr) <= 0 or not 0 <= args.sampling <= 1
            or args.trunk_lr is not None and args.trunk_lr <= 0 or min(args.domain_rank, args.domain_routes) < 1
            or args.routing < 0 or args.routing and not args.domain_labels
            or args.retention < 0 or args.anchor_tokens < 0
            or args.retention and not args.anchor and not args.anchor_tokens):
        parser.error('Expected positive epochs, budget, sample limit and learning rate, nonnegative sampling and '
                     'retention rates and trunk learning rate, and anchors when retention is positive')
    train(args)
