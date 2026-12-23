import torch
from torch import nn
from torch.nn import functional as F

from .image_pose import ImageAtomPose


class AtomHistory(nn.Module):
    radius = 4
    channels = 16

    def __init__(self, tokenizer, width, image_width):
        super().__init__()
        if not tokenizer.sep_xy or tokenizer.continuous_coords:
            raise ValueError('Atom history requires separate x and y tokens')
        self.start = tokenizer.offset
        self.boundary = self.start + tokenizer.maxx
        self.end = self.boundary + tokenizer.maxy
        self.side = 2 * self.radius + 1
        axis = torch.arange(-self.radius, self.radius + 1)
        self.register_buffer('offsets', torch.cartesian_prod(axis, axis).flip(-1), persistent=False)
        self.register_buffer('scale', torch.tensor([tokenizer.maxx - 1, tokenizer.maxy - 1]), persistent=False)
        self.image = nn.Sequential(nn.LayerNorm(image_width), nn.Linear(image_width, self.channels))
        self.visual = nn.Sequential(nn.Linear(self.channels * self.side ** 2, width), nn.LayerNorm(width))
        self.visits = nn.Sequential(nn.Linear(3 * self.side ** 2, width, bias=False), nn.LayerNorm(width))
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width))
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def project(self, features):
        if features is None:
            raise ValueError('Atom history requires a local feature grid')
        return self.image(ImageAtomPose.image_grid(features)).permute(0, 3, 1, 2).float()

    def points(self, tokens):
        x = F.pad(tokens[:, :-1], (1, 0)) - self.start
        y = tokens - self.boundary
        valid = (x >= 0) & (x < self.boundary - self.start) & (y >= 0) & (tokens < self.end)
        return x, y, valid

    def occupancy(self, x, y, valid, index):
        dx = x[:, None, :] - x.gather(1, index)[:, :, None]
        dy = y[:, None, :] - y.gather(1, index)[:, :, None]
        rank = valid.long().cumsum(1)
        age = rank.gather(1, index)[:, :, None] - rank[:, None, :]
        visible = valid[:, None, :] & (age > 0) & (dx.abs() <= self.radius) & (dy.abs() <= self.radius)
        group = (age > 1).long() + (age > 8).long()
        cell = (group * self.side + dy + self.radius) * self.side + dx + self.radius
        result = torch.zeros((*index.shape, 3 * self.side ** 2), device=x.device)
        return result.scatter_add_(2, cell.masked_fill(~visible, 0), visible.float())

    def forward(self, embedding, tokens, grid, scale=None):
        x, y, valid = self.points(tokens)
        incremental = embedding.size(1) == 1
        if incremental:
            index = tokens.new_full((tokens.size(0), 1), tokens.size(1) - 1)
        else:
            positions = torch.arange(tokens.size(1), device=tokens.device) * valid
            positions = positions.sort().values[:, -(tokens.size(1) // 2):]
            x, y, valid = (values.gather(1, positions) for values in (x, y, valid))
            index = torch.arange(x.size(1), device=tokens.device).expand_as(x)
        points = torch.stack((x.gather(1, index), y.gather(1, index)), dim=-1)
        patch = (points[:, :, None] + self.offsets) * 2. / self.scale - 1.
        pixels = F.grid_sample(grid, patch, align_corners=False).transpose(1, 2).flatten(2)
        visual = self.visual(pixels)
        visited = self.visits(self.occupancy(x, y, valid, index))
        delta = self.update(torch.cat((visual, visited), dim=-1)).to(embedding.dtype)
        if scale is not None:
            delta = delta * scale.to(delta.dtype)
        delta = delta * valid.gather(1, index).unsqueeze(-1)
        if incremental:
            return embedding + delta
        return embedding.scatter_add(1, positions.unsqueeze(-1).expand_as(delta), delta)
