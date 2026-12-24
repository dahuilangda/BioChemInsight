import torch
from torch import nn
from torch.nn import functional as F

from .atom_pointer import _adjust_axis, atom_cells
from .bond_affinity import SpatialBlock
from .image_pose import ImageAtomPose


def parent_cells(parents, cells, valid):
    confidence, index = parents.float().softmax(-1).max(-1)
    return cells.gather(1, index), confidence * valid.gather(1, index)


class BondNeighborhood(nn.Module):
    radius = 5
    width = 96

    def __init__(self, tokenizer, image_width, hidden_width):
        super().__init__()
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

    def score(self, image, hidden, anchor, confidence, seen, scale):
        features, field = image
        cells, valid = self.window(anchor)
        edges = self.bonds(field, anchor, cells)
        visited = seen.gather(2, cells) * valid
        context = features.gather(1, anchor.unsqueeze(-1).expand(-1, -1, self.width))
        inputs = torch.cat((self.state(hidden), context, edges.sigmoid() * valid, visited), -1)
        energy = edges + self.next_bond(inputs).float()
        grid = energy.masked_fill(~valid, -torch.inf).unflatten(-1, (self.side, self.side))
        return grid, scale * confidence.unsqueeze(-1)

    def columns(self, grid, anchor):
        x = anchor.unsqueeze(-1) // self.ny + self.offsets
        values = F.softplus(grid.logsumexp(-1))
        return values.new_zeros(*anchor.shape, self.nx).scatter_add_(2, x.clamp(0, self.nx - 1), values)

    def rows(self, grid, anchor, column):
        x = column - anchor // self.ny + self.radius
        y = anchor.unsqueeze(-1) % self.ny + self.offsets
        index = x.clamp(0, self.side - 1)[..., None, None]
        values = F.softplus(grid.gather(2, index.expand(-1, -1, 1, self.side)).squeeze(2))
        values = values * ((x >= 0) & (x < self.side)).unsqueeze(-1)
        return values.new_zeros(*anchor.shape, self.ny).scatter_add_(2, y.clamp(0, self.ny - 1), values)

    def forward(self, logits, hidden, tokens, parents, image, seen, scale, previous=None):
        cells, valid = atom_cells(tokens, self.start, self.nx, self.ny)
        anchor, confidence = parent_cells(parents, cells, valid)
        grid, strength = self.score(image, hidden, anchor, confidence, seen, scale)
        state = grid, anchor, strength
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
        grid, anchor, strength = previous
        dy = self.rows(grid, anchor, column)
        active = active & (column >= 0) & (column < self.nx)
        y = _adjust_axis(y, dy, strength * self.gain[1] * active.unsqueeze(-1))
        return torch.cat((logits[..., :self.start], x, y, logits[..., end:]), -1), state
