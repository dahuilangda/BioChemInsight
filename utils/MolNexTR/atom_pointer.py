import math

import torch
from torch import nn
from torch.nn import functional as F

from .image_pose import ImageAtomPose


def atom_cells(tokens, start, nx, ny):
    x = F.pad(tokens[:, :-1], (1, 0)) - start
    y = tokens - (start + nx)
    valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
    return (x * ny + y).masked_fill(~valid, 0), valid


class AtomPointer(nn.Module):
    channels = 64

    def __init__(self, tokenizer, width, image_width):
        super().__init__()
        if not tokenizer.sep_xy or tokenizer.continuous_coords:
            raise ValueError('Atom pointer requires separate coordinate tokens')
        self.nx, self.ny = tokenizer.maxx, tokenizer.maxy
        self.start = tokenizer.offset
        self.boundary = self.start + self.nx
        self.end = self.boundary + self.ny
        x = torch.linspace(-1, 1, self.nx)
        y = torch.linspace(-1, 1, self.ny)
        positions = torch.stack(torch.meshgrid(x, y, indexing='ij'), -1)
        self.register_buffer('positions', positions[None], persistent=False)
        self.image = nn.Sequential(nn.LayerNorm(image_width), nn.Linear(image_width, self.channels))
        self.keys = nn.Sequential(
            nn.Conv2d(self.channels + 2, self.channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(self.channels, self.channels, 3, padding=1),
        )
        self.query = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, self.channels + self.nx + self.ny)
        )
        self.penalty = nn.Parameter(torch.tensor(4.))
        self.gain = nn.Parameter(torch.zeros(2))

    def project(self, features, maps):
        local = self.image(ImageAtomPose.image_grid(features)).permute(0, 3, 1, 2)
        keys = self.keys(torch.cat((local, maps.to(local.dtype)), 1))
        grid = self.positions.expand(len(keys), -1, -1, -1)
        values = F.grid_sample(torch.cat((keys.float(), maps[:, :1]), 1), grid,
                               padding_mode='border', align_corners=False)
        keys, atoms = values.split((self.channels, 1), dim=1)
        return keys.flatten(2).to(local.dtype), atoms.flatten(2).clamp_min(1e-6).log()

    def visits(self, tokens, incremental):
        cells, valid = atom_cells(tokens, self.start, self.nx, self.ny)
        if incremental:
            seen = torch.zeros(len(tokens), self.nx * self.ny, device=tokens.device)
            return seen.scatter_add_(1, cells, valid.float()).unsqueeze(1)
        seen = torch.zeros(*tokens.shape, self.nx * self.ny, device=tokens.device)
        seen.scatter_(2, cells.unsqueeze(-1), valid.float().unsqueeze(-1))
        return seen.cumsum(1)

    def scores(self, hidden, visited, image):
        keys, prior = image
        query, x, y = self.query(hidden).split((self.channels, self.nx, self.ny), dim=-1)
        visual = torch.bmm(query, keys) / math.sqrt(self.channels)
        scores = visual + prior - F.softplus(self.penalty) * visited
        return scores.unflatten(2, (self.nx, self.ny)) + x.unsqueeze(-1) + y.unsqueeze(-2)

    def forward(self, logits, hidden, tokens, image, scale, visited=None):
        if visited is None:
            visited = self.visits(tokens, hidden.size(1) == 1)
        scores = self.scores(hidden, visited, image)
        return refine_coordinates(logits, tokens, scores, scale * self.gain, self.start), scores


def refine_coordinates(logits, tokens, scores, weights, start):
    nx, ny = scores.shape[-2:]
    current = tokens[:, -scores.size(1):]
    column = (current - start).clamp(0, nx - 1)
    rows = scores.gather(2, column[..., None, None].expand(-1, -1, 1, ny)).squeeze(2)
    columns = scores.logsumexp(-1)
    end = start + nx + ny
    x, y = logits[..., start:end].split((nx, ny), -1)
    x = _adjust_axis(x, columns, weights[..., :1] * (current < start).unsqueeze(-1))
    y = _adjust_axis(y, rows, weights[..., 1:] * ((current >= start) & (current < start + nx)).unsqueeze(-1))
    return torch.cat((logits[..., :start], x, y, logits[..., end:]), -1)


def _adjust_axis(base, scores, weight):
    updated = base.float() + weight * scores
    shift = base.float().logsumexp(-1, keepdim=True) - updated.logsumexp(-1, keepdim=True)
    return (updated + shift).to(base.dtype)
