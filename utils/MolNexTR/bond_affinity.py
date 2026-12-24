import math

import torch
from torch import nn
from torch.nn import functional as F

from .atom_pointer import refine_coordinates
from .image_pose import ImageAtomPose


class SpatialBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(8, width),
            nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation),
            nn.GELU(),
            nn.Conv2d(width, width, 1),
        )

    def forward(self, image):
        return image + self.layers(image)


class BondAffinity(nn.Module):
    width = 64
    channels = 24

    def __init__(self, image_width, nx, ny):
        super().__init__()
        self.nx, self.ny = nx, ny
        x, y = torch.linspace(-1, 1, nx), torch.linspace(-1, 1, ny)
        grid = torch.stack(torch.meshgrid(x, y, indexing='ij'), -1)
        self.register_buffer('positions', grid[None], persistent=False)
        self.input = nn.Sequential(nn.LayerNorm(image_width), nn.Linear(image_width, self.width))
        self.context = nn.Sequential(
            *(SpatialBlock(self.width, dilation) for dilation in (1, 2, 4, 8, 4, 2, 1)),
            nn.GroupNorm(8, self.width),
            nn.Conv2d(self.width, self.width * 4, 1),
            nn.PixelShuffle(2),
            nn.GELU(),
        )
        self.output = nn.Conv2d(self.width, self.channels * 2 + 4, 1)
        self.gain = nn.Parameter(torch.ones(2))

    def project(self, features):
        image = self.input(ImageAtomPose.image_grid(features)).permute(0, 3, 1, 2)
        maps = self.output(self.context(image))
        grid = self.positions.expand(len(image), -1, -1, -1)
        outputs = F.grid_sample(maps.float(), grid, padding_mode='border', align_corners=False)
        query, key, offset, active, trace = outputs.flatten(2).transpose(1, 2).split(
            (self.channels, self.channels, 2, 1, 1), -1
        )
        xy = grid.flatten(1, 2)
        destination = xy + offset
        query = torch.cat((query / math.sqrt(self.channels), destination, torch.ones_like(active)), -1)
        key = torch.cat((key, 32 * xy, active - 16 * xy.square().sum(-1, keepdim=True)), -1)
        return query, key.transpose(1, 2), active, destination, trace

    def encode(self, features):
        query, key, active, _, _ = self.project(features)
        return torch.cat((query, active.sigmoid()), -1), key

    def forward(self, logits, tokens, cells, valid, weights, scale, start, anchors, key):
        visits = anchors.gather(1, cells.unsqueeze(-1).expand(-1, -1, anchors.size(-1)))
        mass = weights * valid[:, None]
        context = torch.bmm(mass, visits.to(mass.dtype))
        scores = torch.bmm(context[..., :-1], key.to(context.dtype)).float()
        scores = scores - scores.amax(-1, keepdim=True)
        seen = scores.gather(2, cells[:, None].expand(-1, scores.size(1), -1))
        steps = torch.arange(cells.size(1), device=cells.device)
        past = steps <= steps[-scores.size(1):, None]
        occupied = seen.masked_fill(~(past & valid[:, None]), -torch.inf).amax(-1, keepdim=True).exp()
        scores = scores.clamp_min(-16).unflatten(-1, (self.nx, self.ny))
        strength = context[..., -1:].float().square() * (1 - occupied) * self.gain * scale
        return refine_coordinates(logits, tokens, scores, strength, start)
