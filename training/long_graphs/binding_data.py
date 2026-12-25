from typing import NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.rollout import rollout_targets
from utils.MolNexTR.atom_binding import binding_inputs, endpoint_labels
from utils.MolNexTR.atom_pointer import atom_cells
from utils.MolNexTR.bond_neighborhood import parent_cells


class BindingBatch(NamedTuple):
    context: torch.Tensor
    edges: torch.Tensor
    visited: torch.Tensor
    energy: torch.Tensor
    prior: torch.Tensor
    probabilities: torch.Tensor
    symbols: torch.Tensor
    hidden: torch.Tensor
    logits: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor
    gain: torch.Tensor
    confidence: torch.Tensor
    anchor: torch.Tensor
    action: torch.Tensor
    target: torch.Tensor
    kind: torch.Tensor
    axes: torch.Tensor
    index: torch.Tensor


def binding_targets(tokens, labels, indices, edges, tokenizer, teacher):
    is_atom = torch.tensor([tokenizer.is_atom(i) for i in range(len(tokenizer))])
    symbols = is_atom[labels].nonzero().flatten()
    offsets = torch.searchsorted(symbols, indices[:-1] + 1)
    if (offsets == len(symbols)).any() or (symbols[offsets] >= indices[1:] - 1).any():
        raise ValueError('Missing atom symbol')
    starts = symbols[offsets]
    if teacher:
        dest = torch.arange(1, len(indices))
        src = (edges.tril(-1).ne(0) * torch.arange(len(indices))).amax(1)[1:]
        steps = starts - 1
        axes = indices[1:] - 2
    else:
        steps, src, dest = rollout_targets(tokens, labels, indices, edges, tokenizer)
        axes = torch.full_like(steps, -1)
    kinds = edges[src, dest]
    cells, valid = atom_cells(labels[None], tokenizer.offset, tokenizer.maxx, tokenizer.maxy)
    if not valid[0, indices].all():
        raise ValueError('Missing atom coordinates')
    keep = kinds != 0
    return (steps[keep], labels[starts[dest[keep] - 1]], cells[0, indices[dest[keep]]],
            kinds[keep] - 1, axes[keep])


@torch.no_grad()
def batch_states(head, samples, teacher):
    memory, local, tokens, refs = zip(*samples, strict=True)
    device = head.pointer.positions.device
    targets = [binding_targets(t, *ref[:3], head.tokenizer, teacher) for t, ref in zip(tokens, refs, strict=True)]
    steps, action, target, kind, axes = (torch.cat(v) for v in zip(*targets, strict=True))
    index = torch.arange(len(tokens)).repeat_interleave(torch.tensor([len(r[0]) for r in targets]))
    row, step, axis = index.to(device), steps.to(device), axes.clamp_min(0).to(device)
    labels = pad_sequence(tokens, batch_first=True).to(device)
    collected = []
    image_labels = prior = None

    def endpoints(module, args, output):
        nonlocal image_labels, prior
        image_labels = endpoint_labels(module.affinity.symbols.readout, args[-1])
        prior = output[3]

    def capture(module, args, output):
        _, hidden, _, parents, image, seen, scale, _ = args
        cells, valid = atom_cells(labels, module.start, module.nx, module.ny)
        anchor, confidence = parent_cells(parents, cells, valid)
        grid, _, _ = module.score(image, hidden, anchor, confidence, seen, scale)
        inputs = binding_inputs(module, image, anchor, seen, grid, prior, image_labels)
        logits = output[0]
        start = module.start
        mid = start + module.nx
        values = (*inputs, hidden, logits[..., :start])
        collected.extend(v[row, step].to(torch.float16 if v.is_floating_point() else torch.uint8).cpu()
                         for v in values)
        gain = scale * module.response(scale)
        collected.extend((logits[row, axis, start:mid].half().cpu(),
                          logits[row, axis + 1, mid:mid + module.ny].half().cpu(),
                          gain.flatten()[row].cpu(), confidence[row, step].cpu(), anchor[row, step].cpu()))

    hooks = [head.transition.register_forward_hook(endpoints), head.neighborhood.register_forward_hook(capture)]
    try:
        head(torch.stack(memory).float().to(device), labels, None, local_features=torch.stack(local).float().to(device))
    finally:
        for hook in hooks:
            hook.remove()
    return BindingBatch(*collected, action, target, kind, axes.ge(0), index)
