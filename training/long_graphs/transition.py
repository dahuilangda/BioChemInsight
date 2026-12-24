import argparse
from functools import partial

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.bonds import pair_nll, pair_targets
from training.long_graphs.cached import arguments, train
from training.long_graphs.finetune import retention_loss
from training.long_graphs.frontier import previous_neighbor, span_weights
from training.long_graphs.train import coordinate_inputs
from utils.MolNexTR.atom_transition import AtomTransition
from utils.MolNexTR.tokenization import PAD_ID


def attach(model, *, adaptive=False, coverage=False, bounded=False, forecast=False):
    decoder = model.decoder.decoder
    head = decoder['chartok_coords']
    if head.pointer is None or head.transition is not None:
        raise ValueError('Expected an atom pointer checkpoint without transitions')
    if bounded and not head.density.decay:
        raise ValueError('Bounded transitions require calibrated sparse decay')
    coverage = coverage or bounded
    args = model._args
    args.bond_forecast = forecast
    args.bounded_transition = bounded
    args.atom_transition = True
    args.adaptive_transition = adaptive or coverage
    args.transition_coverage = coverage
    decoder.requires_grad_(False)
    head.transition = AtomTransition(
        head.tokenizer, args.dec_hidden_size, args.encoder_dim // 4,
        adaptive=args.adaptive_transition, coverage=coverage, forecast=forecast,
    )
    return head.transition.to(model.device)


def targets(tokenizer, labels, indices, edges):
    previous = previous_neighbor(edges)
    parent = F.pad(indices, (1, 0)).gather(1, previous + 1)
    completed = torch.zeros_like(labels).scatter_(1, indices, indices.ne(0).long()).cumsum(1)
    atom = completed.clamp_max(indices.size(1) - 1)
    end = indices.gather(1, atom)
    active = torch.arange(labels.size(1), device=labels.device) <= end - 2
    x = labels.gather(1, (end - 1).clamp_min(0)) - tokenizer.offset
    y = labels.gather(1, end) - tokenizer.offset - tokenizer.maxx
    cells = x * tokenizer.maxy + y
    return parent.gather(1, atom).masked_fill(~active, -100), cells.masked_fill(~active, -100)


def forecast_targets(tokenizer, labels, inputs, indices, edges):
    previous = previous_neighbor(edges)
    source = previous.clamp_min(0)
    start = indices.gather(1, source).clamp_min(2)
    end = indices.clamp_min(2)
    kind = edges.gather(1, source[:, None]).squeeze(1).masked_fill(previous.lt(0), 0)
    dx = labels.gather(1, end - 1) - inputs.gather(1, start - 1) + tokenizer.maxx - 1
    dy = labels.gather(1, end) - inputs.gather(1, start) + tokenizer.maxy - 1
    return kind.masked_fill(indices.eq(0), -100), dx.masked_fill(kind.eq(0), -100), dy.masked_fill(kind.eq(0), -100)


def forecast_loss(prediction, targets, indices):
    def loss(logits, labels, position):
        scores = logits.gather(1, position.unsqueeze(-1).expand(-1, -1, logits.size(-1)))
        total = F.cross_entropy(scores.transpose(1, 2), labels, reduction='sum')
        return total / labels.ne(-100).sum().clamp_min(1)

    kind, dx, dy = prediction
    edge, x, y = targets
    start = indices.clamp_min(2) - 2
    return loss(kind, edge, start) + loss(dx, x, start) + loss(dy, y, start + 1)


def update(decoder, batch, replay, sampling, retention, *, span_weight):
    head = decoder['chartok_coords']
    features, local, tokens, positions, bonds = zip(*batch, strict=True)
    labels = pad_sequence(tokens, batch_first=True, padding_value=PAD_ID).cuda()
    indices = pad_sequence(positions, batch_first=True).cuda()
    memory, grid = torch.stack(features).cuda(), torch.stack(local).cuda()
    edges, pairs = pair_targets(bonds, indices.size(1), indices.device)
    weights = span_weights(labels, indices, edges, span_weight) if span_weight else None
    parent, cell = targets(head.tokenizer, labels, indices, edges)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        inputs = coordinate_inputs(head, memory, labels, sampling, local_features=grid) if sampling else labels
        forecast = head.transition.forecast is not None
        logits, _, hidden, parents, cells, *auxiliary = head(
            memory, inputs, None, local_features=grid, return_transition=True, return_forecast=forecast
        )
        scores = decoder['edges'](hidden, indices)['edges']
        symbols = F.cross_entropy(logits.transpose(1, 2), labels[:, 1:], ignore_index=PAD_ID)
        links = F.cross_entropy(parents.transpose(1, 2), parent)
        locations = F.cross_entropy(cells.transpose(1, 2), cell)
        loss = symbols + pair_nll(scores, edges, pairs, weights) + .1 * (links + locations)
        if forecast:
            truth = forecast_targets(head.tokenizer, labels, inputs, indices, edges)
            loss = loss + .1 * forecast_loss(auxiliary[0], truth, indices)
    loss.backward()
    memory, local, *reference = replay
    with torch.autocast('cuda', dtype=torch.bfloat16):
        kl = retention_loss(decoder, memory.cuda(), *reference, local_features=local.cuda())
    (retention * kl).backward()
    return loss.detach(), kl.detach()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--adaptive-transition', action='store_true')
    parser.add_argument('--transition-coverage', action='store_true')
    parser.add_argument('--bounded-transition', action='store_true')
    parser.add_argument('--bond-forecast', action='store_true')
    args = arguments(epochs=4, lr=4e-4, retention=2., feature_model=True, spans=True, parser=parser)
    setup = partial(attach, adaptive=args.adaptive_transition, coverage=args.transition_coverage,
                    bounded=args.bounded_transition, forecast=args.bond_forecast)
    train(args, setup, partial(update, span_weight=args.span_weight))
