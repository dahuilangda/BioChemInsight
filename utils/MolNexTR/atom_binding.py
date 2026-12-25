import torch
from torch import nn
from torch.nn import functional as F

from .atom_pointer import _adjust_axis


def endpoint_labels(readout, features):
    return readout(features).float().softmax(-1).topk(2, dim=-1)


def binding_inputs(module, image, anchor, seen, grid, transition, labels):
    features, field = image
    cells, valid = module.window(anchor)
    context = features.gather(1, anchor[..., None].expand(-1, -1, module.width))
    edges = module.bonds(field, anchor, cells).sigmoid().masked_fill(~valid, -1.)
    visits = seen.gather(2, cells) * valid
    prior = transition.gather(2, cells).masked_fill(~valid, -torch.inf).softmax(-1)
    batch = torch.arange(len(cells), device=cells.device)[:, None, None]
    probabilities, indices = (values[batch, cells] for values in labels)
    return context, edges, visits, grid.flatten(-2).sigmoid(), prior, probabilities, indices


class AtomBinding(nn.Module):
    bond_types = 6

    def __init__(self, tokenizer, hidden, context, side):
        super().__init__()
        self.start = tokenizer.offset
        self.nx, self.ny = tokenizer.maxx, tokenizer.maxy
        self.side = side
        atoms = torch.tensor([tokenizer.is_atom(i) for i in range(len(tokenizer))])
        self.register_buffer('atoms', atoms, persistent=False)
        self.register_buffer('indices', atoms[:self.start].nonzero().flatten(), persistent=False)
        family = torch.arange(len(tokenizer))
        for symbol in 'bcnops':
            if symbol in tokenizer.stoi and symbol.upper() in tokenizer.stoi:
                family[tokenizer.stoi[symbol]] = tokenizer.stoi[symbol.upper()]
        elements, groups = family[self.indices].unique(return_inverse=True)
        self.register_buffer('family', family, persistent=False)
        self.register_buffer('elements', elements, persistent=False)
        self.register_buffer('groups', groups, persistent=False)
        self.register_buffer('offsets', torch.arange(side) - side // 2, persistent=False)
        size = side ** 2
        width = 256
        self.context = nn.LayerNorm(context)
        self.hidden = nn.LayerNorm(hidden)
        self.query = nn.Sequential(
            nn.Linear(context + hidden + self.start + 4 * size, width), nn.SiLU(), nn.Dropout(.1),
            nn.Linear(width, width), nn.SiLU(),
        )
        self.links = nn.Linear(width, (size + 1) * self.bond_types)
        self.fusion = nn.Sequential(
            nn.Linear(width + 2 * self.start + self.bond_types + 2, 128), nn.SiLU(),
            nn.Linear(128, self.elements.numel() + 4),
        )
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def predict(self, context, edges, visited, energy, prior, probabilities, symbols, hidden, logits):
        language = logits.float().softmax(-1)
        features = (self.context(context), self.hidden(hidden), language, edges, visited, energy, prior)
        query = self.query(torch.cat(features, -1))
        links = self.links(query).float().unflatten(-1, (-1, self.bond_types))
        invalid = F.pad(edges < 0, (0, 1))
        links = links.masked_fill(invalid.unsqueeze(-1), -torch.inf)
        joint = links.flatten(-2).softmax(-1).view_as(links)
        locations = joint.sum(-1)
        bonds = joint.sum(-2)
        local = locations[..., :-1]
        weights = local.unsqueeze(-1) * probabilities
        groups = self.family[symbols.long()]
        visual = torch.zeros_like(language).scatter_add(-1, groups.flatten(-2), weights.flatten(-2))
        evidence = torch.cat((query, language, visual, bonds, locations[..., -1:], local.amax(-1, True)), -1)
        bias, gain, axes = self.fusion(evidence).float().split((self.elements.numel(), 1, 3), -1)
        delta = bias + gain * torch.log1p(100 * visual.index_select(-1, self.elements))
        return delta.index_select(-1, self.groups), links, local, axes

    def adjust_symbols(self, logits, delta, strength):
        base = logits.index_select(-1, self.indices)
        updated = _adjust_axis(base, delta, strength)
        return logits.index_copy(-1, self.indices, updated)

    def coordinates(self, x, y, column, initial, local, axes, anchor, probabilities, symbols, strength):
        same = self.family[symbols.long()] == self.family[initial][..., None, None]
        match = (probabilities * same).sum(-1)
        weight = F.softplus(axes[..., 2:])
        aligned = local * match
        conditional = (local + weight * aligned) / (1 + weight * aligned.sum(-1, keepdim=True))
        grid = conditional.unflatten(-1, (self.side, self.side))
        left = anchor // self.ny
        i = left.unsqueeze(-1) + self.offsets
        j = (anchor % self.ny).unsqueeze(-1) + self.offsets
        row = (grid * i.eq(column.unsqueeze(-1)).unsqueeze(-1)).sum(-2)
        dx = grid.sum(-1)
        dx = dx.new_zeros(x.shape).scatter_add(-1, i.clamp(0, self.nx - 1), dx)
        dy = row.new_zeros(y.shape).scatter_add(-1, j.clamp(0, self.ny - 1), row)
        gain = axes[..., :2] * strength
        return (_adjust_axis(x, torch.log1p(self.nx * dx), gain[..., :1]),
                _adjust_axis(y, torch.log1p(self.ny * dy), gain[..., 1:]))

    def spans(self, tokens):
        steps = torch.arange(tokens.size(1), device=tokens.device)
        complete = tokens.ge(self.start + self.nx) & tokens.lt(self.start + self.nx + self.ny)
        last_atom = (self.atoms[tokens] * steps).cummax(1).values
        last_end = (complete * steps).cummax(1).values
        ready = last_end >= last_atom
        origin = (ready * steps).cummax(1).values
        initial = tokens.gather(1, torch.minimum(origin + 1, steps))
        return ready, origin, initial

    def forward(self, logits, tokens, hidden, inputs, anchor, strength, previous):
        delta, _, local, axes = self.predict(*inputs, hidden, logits[..., :self.start])
        ready, origin, initial = self.spans(tokens)
        length = hidden.size(1)
        ready = ready[:, -length:, None]
        end = self.start + self.nx + self.ny
        symbols = self.adjust_symbols(logits[..., :self.start], delta, strength * ready)
        state = local, axes, anchor, *inputs[-2:], strength
        if previous is None:
            batch = torch.arange(len(tokens), device=tokens.device)[:, None]
            carried = tuple(v[batch, origin] for v in state)
        else:
            carried = tuple(torch.where(ready.view(*ready.shape[:2], *([1] * (v.ndim - 2))), v, old)
                            for v, old in zip(state, previous, strict=True))
        x, y = logits[..., self.start:end].split((self.nx, self.ny), -1)
        column = tokens[:, -length:] - self.start
        cx, cy = self.coordinates(x, y, column, initial[:, -length:], *carried)
        x = torch.where(~ready & (column < 0).unsqueeze(-1), cx, x)
        y = torch.where(((column >= 0) & (column < self.nx)).unsqueeze(-1), cy, y)
        return torch.cat((symbols, x, y, logits[..., end:]), -1), carried
