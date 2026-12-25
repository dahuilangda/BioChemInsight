import torch
from torch import nn
from torch.nn import functional as F

from .atom_binding import AtomBinding, binding_inputs
from .atom_pointer import _adjust_axis, atom_cells
from .bond_affinity import SpatialBlock
from .branch_decoder import BranchDecoder, branch_inputs
from .image_pose import ImageAtomPose


def parent_cells(parents, cells, valid):
    confidence, index = parents.float().softmax(-1).max(-1)
    return cells.gather(1, index), confidence * valid.gather(1, index)


class CoordinateGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, scale):
        return (self.weight * torch.logit(scale, eps=1e-6) + self.bias).sigmoid()


class BondCoverage(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 1, 1)
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, grid, edges, visited):
        inputs = torch.stack((grid.sigmoid(), edges.view_as(grid).sigmoid(), visited.view_as(grid)), 2)
        delta = self.layers(inputs.flatten(0, 1)).view_as(grid).float()
        return delta.masked_fill(grid.isneginf(), 0.)


class BondNeighborhood(nn.Module):
    radius = 5
    width = 96

    def __init__(self, tokenizer, image_width, hidden_width, *, coverage=False, calibrated=False,
                 branch=False, binding=False):
        super().__init__()
        if binding and not branch:
            raise ValueError('Atom binding requires branch prediction')
        if branch and not calibrated:
            raise ValueError('Branch prediction requires calibrated coordinates')
        self.start = tokenizer.offset
        self.nx, self.ny = tokenizer.maxx, tokenizer.maxy
        self.side = 2 * self.radius + 1
        size = self.side ** 2
        width = self.width
        self.project = nn.Sequential(nn.LayerNorm(image_width), nn.Linear(image_width, width))
        self.context = nn.Sequential(
            *(SpatialBlock(width, dilation) for dilation in (1, 2, 3, 2, 1)),
            nn.GroupNorm(8, width),
            nn.Conv2d(width, width * 4, 1),
            nn.PixelShuffle(2),
            nn.GELU(),
        )
        self.lattice = nn.Sequential(
            SpatialBlock(width, 1), SpatialBlock(width, 2), SpatialBlock(width, 1),
            nn.GroupNorm(8, width), nn.Conv2d(width, width + size, 1),
        )
        self.state = nn.Sequential(nn.LayerNorm(hidden_width), nn.Linear(hidden_width, width))
        self.next_bond = nn.Sequential(
            nn.Linear(2 * width + 2 * size, 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, size),
        )
        self.coverage = BondCoverage() if coverage else None
        self.response = CoordinateGain() if calibrated else None
        self.branch = BranchDecoder(self.start, hidden_width, width, self.side) if branch else None
        self.branch_response = CoordinateGain() if branch else None
        self.binding = AtomBinding(tokenizer, hidden_width, width, self.side) if binding else None
        self.binding_response = CoordinateGain() if binding else None
        self.gain = nn.Parameter(torch.ones(2))
        axis = torch.arange(-self.radius, self.radius + 1)
        self.register_buffer('offsets', axis, persistent=False)
        self.register_buffer('reverse', torch.arange(size).flip(0), persistent=False)

    def encode(self, features, positions):
        image = self.project(ImageAtomPose.image_grid(features)).permute(0, 3, 1, 2)
        maps = self.context(image)
        grid = positions.expand(len(image), -1, -1, -1)
        lattice = F.grid_sample(maps.float(), grid, padding_mode='border', align_corners=False)
        values = self.lattice(lattice).flatten(2).transpose(1, 2)
        features, field = values.split((self.width, self.side ** 2), -1)
        return features.contiguous(), field.contiguous()

    def window(self, anchor):
        x = anchor.unsqueeze(-1) // self.ny + self.offsets
        y = anchor.unsqueeze(-1) % self.ny + self.offsets
        valid_x = (x >= 0) & (x < self.nx)
        valid_y = (y >= 0) & (y < self.ny)
        valid = (valid_x.unsqueeze(-1) & valid_y.unsqueeze(-2)).flatten(-2)
        cells = (x.unsqueeze(-1) * self.ny + y.unsqueeze(-2)).flatten(-2)
        return cells.masked_fill(~valid, 0), valid

    def bonds(self, field, anchor, cells):
        size = field.size(-1)
        outgoing = field.gather(1, anchor.unsqueeze(-1).expand(-1, -1, size))
        indices = cells * size + self.reverse
        incoming = field.flatten(1).gather(1, indices.flatten(1)).view_as(outgoing)
        return outgoing.float() + incoming.float()

    def evidence(self, image, hidden, anchor, seen):
        features, field = image
        cells, valid = self.window(anchor)
        edges = self.bonds(field, anchor, cells)
        visited = seen.gather(2, cells) * valid
        context = features.gather(1, anchor.unsqueeze(-1).expand(-1, -1, self.width))
        inputs = torch.cat((self.state(hidden), context, edges.sigmoid() * valid, visited), -1)
        energy = edges + self.next_bond(inputs).float()
        grid = energy.masked_fill(~valid, -torch.inf).unflatten(-1, (self.side, self.side))
        return grid, edges, visited

    def score(self, image, hidden, anchor, confidence, seen, scale):
        grid, edges, visited = self.evidence(image, hidden, anchor, seen)
        rows = F.softplus(grid)
        if self.coverage is not None:
            delta = self.coverage(grid, edges, visited)
            grid = grid + delta
            rows = rows + delta
        if self.response is not None:
            scale = scale * self.response(scale)
        return grid, rows, scale * confidence.unsqueeze(-1)

    def columns(self, grid, anchor):
        x = anchor.unsqueeze(-1) // self.ny + self.offsets
        values = F.softplus(grid.logsumexp(-1))
        return values.new_zeros(*anchor.shape, self.nx).scatter_add_(2, x.clamp(0, self.nx - 1), values)

    def rows(self, grid, anchor, column):
        x = column - anchor // self.ny + self.radius
        y = anchor.unsqueeze(-1) % self.ny + self.offsets
        index = x.clamp(0, self.side - 1)[..., None, None]
        values = grid.gather(2, index.expand(-1, -1, 1, self.side)).squeeze(2)
        values = values * ((x >= 0) & (x < self.side)).unsqueeze(-1)
        return values.new_zeros(*anchor.shape, self.ny).scatter_add_(2, y.clamp(0, self.ny - 1), values)

    def forward(self, logits, hidden, tokens, parents, image, seen, scale, previous=None, endpoints=None):
        cells, valid = atom_cells(tokens, self.start, self.nx, self.ny)
        anchor, confidence = parent_cells(parents, cells, valid)
        grid, rows, strength = self.score(image, hidden, anchor, confidence, seen, scale)
        state = rows, anchor, strength
        current = tokens[:, -hidden.size(1):]
        column = current - self.start
        end = self.start + self.nx + self.ny
        x, y = logits[..., self.start:end].split((self.nx, self.ny), -1)
        dx = self.columns(grid, anchor)
        x = _adjust_axis(x, dx, strength * self.gain[0] * (column < 0).unsqueeze(-1))
        if previous is None:
            previous = tuple(torch.roll(v, 1, 1) for v in state)
            active = torch.arange(current.size(1), device=current.device) > 0
        else:
            active = True
        previous_rows, previous_anchor, previous_strength = previous[:3]
        dy = self.rows(previous_rows, previous_anchor, column)
        active = active & (column >= 0) & (column < self.nx)
        y = _adjust_axis(y, dy, previous_strength * self.gain[1] * active.unsqueeze(-1))
        symbols = logits[..., :self.start]
        if self.branch is not None:
            length = hidden.size(1)
            inputs = branch_inputs(self, image, cells[:, -length:], seen)
            delta, _ = self.branch(*inputs, hidden, symbols)
            density = scale * self.response(scale)
            gain = density * self.branch_response(density) * valid[:, -length:, None]
            symbols = _adjust_axis(symbols, delta, gain)
        logits = torch.cat((symbols, x, y, logits[..., end:]), -1)
        if self.binding is not None:
            transition, labels = endpoints
            inputs = binding_inputs(self, image, anchor, seen, grid, transition, labels)
            strength = strength * self.binding_response(density)
            logits, joint = self.binding(logits, tokens, hidden, inputs, anchor, strength, previous[3:] or None)
            state = (*state, *joint)
        return logits, state
