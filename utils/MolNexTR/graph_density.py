import math

import torch
from torch import nn
from torch.nn import functional as F

from .image_pose import ImageAtomPose


def sparse_attenuation(occupancy, decay):
    return torch.exp(-decay * occupancy.clamp(1e-6, 1).log().square())


def density_scale(atoms, patches, decay=0.):
    occupancy = atoms.float() / patches
    ratio = occupancy.pow(4)
    scale = ratio / (1 + ratio)
    if decay:
        scale = scale * sparse_attenuation(occupancy, decay)
    return scale


class GraphDensity(nn.Module):
    stride = 4

    def __init__(self, encoder_width, width, *, decay=0., min_atoms=0):
        super().__init__()
        if not math.isfinite(decay) or decay < 0:
            raise ValueError('Sparse decay must be finite and nonnegative')
        if not math.isfinite(min_atoms) or min_atoms < 0:
            raise ValueError('The long-graph floor must be finite and nonnegative')
        self.decay = decay
        self.min_atoms = float(min_atoms)
        self.local = nn.Sequential(nn.LayerNorm(encoder_width // 4), nn.Linear(encoder_width // 4, 32))
        self.fuse = nn.Sequential(
            nn.Linear(encoder_width + 32 * self.stride ** 2, width), nn.GELU(), nn.LayerNorm(width)
        )
        self.counts = nn.Linear(width, 2 * self.stride ** 2)
        self.update = nn.Linear(width + self.counts.out_features, width)
        nn.init.constant_(self.counts.bias, -3.)
        nn.init.zeros_(self.update.weight)
        nn.init.zeros_(self.update.bias)

    def forward(self, features, local):
        image = self.local(ImageAtomPose.image_grid(local)).permute(0, 3, 1, 2)
        tiles = F.pixel_unshuffle(image, self.stride)
        batch, _, height, width = tiles.shape
        if features.ndim != 3 or features.shape[:2] != (batch, height * width):
            raise ValueError('Local and global feature grids disagree')
        context = self.fuse(torch.cat((features, tiles.flatten(2).transpose(1, 2)), -1))
        rates = F.softplus(self.counts(context).float())
        maps = F.pixel_shuffle(rates.transpose(1, 2).reshape(batch, -1, height, width), self.stride)
        atoms = maps[:, 0].detach().sum((1, 2), keepdim=True)
        scale = density_scale(atoms, height * width, self.decay)
        if self.min_atoms:
            scale = scale * (atoms >= self.min_atoms).to(scale.dtype)
        delta = self.update(torch.cat((context, rates.to(context.dtype)), -1))
        return delta, scale, maps
