from functools import partial

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.bonds import pair_nll, pair_targets
from training.long_graphs.cached import arguments, train
from training.long_graphs.finetune import retention_loss
from training.long_graphs.train import coordinate_inputs
from utils.MolNexTR.tokenization import PAD_ID


def previous_neighbor(edges):
    order = torch.arange(edges.size(-1), device=edges.device)
    return torch.where(edges.ne(0).tril(-1), order, -1).amax(-1)


def remaining_neighbors(edges):
    parent = previous_neighbor(edges)
    neighbors = edges.gather(1, parent.clamp_min(0).unsqueeze(-1).expand_as(edges))
    return neighbors.ne(0).triu() & parent.unsqueeze(-1).ge(0)


def axis_support(points, candidates, bins):
    counts = points.new_zeros((*points.shape, bins))
    counts.scatter_add_(2, points[:, None].expand_as(candidates), candidates.long())
    return F.max_pool1d(counts.float(), 3, stride=1, padding=1).bool()


def coordinate_support(tokenizer, labels, inputs, indices, edges):
    y_position = indices.clamp_min(2)
    x_start = tokenizer.offset
    y_start = x_start + tokenizer.maxx
    x = (labels.gather(1, y_position - 1) - x_start).masked_fill(indices.eq(0), 0)
    y = (labels.gather(1, y_position) - y_start).masked_fill(indices.eq(0), 0)
    emitted_x = inputs.gather(1, y_position - 1) - x_start
    emitted_y = (inputs.gather(1, y_position) - y_start).masked_fill(indices.eq(0), 0)

    pending = remaining_neighbors(edges)
    columns = axis_support(x, pending, tokenizer.maxx)
    near = (emitted_x[:, :, None] - x[:, None]).abs() <= 1
    rows = axis_support(y, pending & near, tokenizer.maxy)
    previous = (emitted_x[:, :, None] == emitted_x[:, None]).tril(-1)
    taken = emitted_y.new_zeros(rows.shape)
    taken.scatter_add_(2, emitted_y[:, None].expand_as(previous), previous.long())
    rows &= taken.eq(0)
    rows.scatter_(2, y.unsqueeze(-1), True)
    columns.scatter_(2, x.unsqueeze(-1), True)
    return columns, rows, pending.any(-1)


def region_loss(logits, positions, start, support):
    bins = support.size(-1)
    values = logits[..., start:start + bins]
    scores = values.gather(1, positions.unsqueeze(-1).expand_as(support)).float()
    return scores.logsumexp(-1) - scores.masked_fill(~support, -torch.inf).logsumexp(-1)


def span_weights(labels, indices, edges, strength):
    end = indices.clamp_min(2)
    x = labels.gather(1, end - 1).float()
    y = labels.gather(1, end).float()
    lengths = (x[:, None] - x[:, :, None]).square() + (y[:, None] - y[:, :, None]).square()
    bonded = edges.ne(0)
    lengths = lengths.masked_fill(~bonded, 0.)
    count = bonded.sum((1, 2), keepdim=True)
    mean = lengths.sum((1, 2), keepdim=True) / count.clamp_min(1)
    return 1. + strength * (lengths / mean.clamp_min(1.) - 1.).clamp_min(0.)


def frontier_loss(logits, tokenizer, labels, inputs, indices, edges, weights=None):
    columns, rows, active = coordinate_support(tokenizer, labels, inputs, indices, edges)
    x = region_loss(logits, (indices - 2).clamp_min(0), tokenizer.offset, columns)
    y = region_loss(logits, (indices - 1).clamp_min(0), tokenizer.offset + tokenizer.maxx, rows)
    if weights is not None:
        active = active * weights.triu(1).amax(1)
    return ((x + y) * active).sum() / active.sum().clamp_min(1)


def attach(model, *, refine=False):
    decoder = model.decoder.decoder
    if decoder['chartok_coords'].history is None:
        raise ValueError('Expected an atom history checkpoint')
    decoder.requires_grad_(True)
    if 'atom_refinement' in decoder:
        decoder['atom_refinement'].requires_grad_(refine)
    return decoder


def position_loss(refinement, tokenizer, grid, inputs, hidden, indices, scores, points):
    position = indices.clamp_min(1)
    x = inputs.gather(1, position - 1) - tokenizer.offset
    y = inputs.gather(1, position) - tokenizer.offset - tokenizer.maxx
    valid = indices.ne(0)
    cells = torch.stack((x, y), -1).masked_fill(~valid.unsqueeze(-1), 0)
    prediction = refinement(hidden, indices, grid, cells.float() / refinement.scale, scores)
    target = pad_sequence(points, batch_first=True).to(indices.device)
    distances = F.smooth_l1_loss(prediction * refinement.scale, target * refinement.scale,
                                 beta=.2, reduction='none')
    return (distances.mean(-1) * valid).sum() / valid.sum().clamp_min(1)


def pointer_loss(scores, tokenizer, labels, indices):
    end = indices.clamp_min(2)
    x = labels.gather(1, end - 1) - tokenizer.offset
    y = labels.gather(1, end) - tokenizer.offset - tokenizer.maxx
    cells = x * tokenizer.maxy + y
    batch = torch.arange(len(labels), device=labels.device)[:, None]
    logits = scores[batch, end - 2].flatten(2)
    valid = indices.ne(0)
    loss = F.cross_entropy(logits.transpose(1, 2), cells.masked_fill(~valid, -100), reduction='sum')
    return loss / valid.sum().clamp_min(1)


def update(decoder, batch, replay, sampling, retention, *, span_weight=0., density_loss=None):
    head = decoder['chartok_coords']
    features, local, tokens, positions, bonds, *targets = zip(*batch, strict=True)
    refine = 'atom_refinement' in decoder and any(p.requires_grad for p in decoder['atom_refinement'].parameters())
    if bool(targets) != refine:
        raise ValueError('Refinement requires continuous coordinate targets')
    if density_loss is not None and (not refine or head.density is None):
        raise ValueError('Density supervision requires spatial maps and continuous coordinates')
    labels = pad_sequence(tokens, batch_first=True, padding_value=PAD_ID).cuda()
    indices = pad_sequence(positions, batch_first=True).cuda()
    memory, grid = torch.stack(features).cuda(), torch.stack(local).cuda()
    edges, pairs = pair_targets(bonds, indices.size(1), indices.device)
    weights = span_weights(labels, indices, edges, span_weight) if span_weight else None
    with torch.autocast('cuda', dtype=torch.bfloat16):
        inputs = coordinate_inputs(head, memory, labels, sampling, local_features=grid) if sampling else labels
        logits, _, hidden, maps, attention = head(memory, inputs, None, local_features=grid, return_spatial=True)
        scores = decoder['edges'](hidden, indices)['edges']
        tokens_loss = F.cross_entropy(logits.transpose(1, 2), labels[:, 1:], ignore_index=PAD_ID)
        locations = frontier_loss(logits, head.tokenizer, labels, inputs, indices, edges, weights)
        loss = tokens_loss + locations + pair_nll(scores, edges, pairs, weights)
        if density_loss is not None:
            loss = loss + .1 * density_loss(maps, targets[0], indices, edges)
        if attention is not None:
            loss = loss + .15 * pointer_loss(attention, head.tokenizer, labels, indices)
        if targets:
            loss = loss + position_loss(decoder['atom_refinement'], head.tokenizer, grid,
                                        inputs, hidden, indices, scores, *targets)
    loss.backward()
    memory, local, *targets = replay
    with torch.autocast('cuda', dtype=torch.bfloat16):
        kl = retention_loss(decoder, memory.cuda(), *targets, local_features=local.cuda())
    (retention * kl).backward()
    return loss.detach(), kl.detach()


if __name__ == '__main__':
    args = arguments(epochs=4, lr=5e-6, retention=10., feature_model=True, spans=True)
    train(args, attach, partial(update, span_weight=args.span_weight))
