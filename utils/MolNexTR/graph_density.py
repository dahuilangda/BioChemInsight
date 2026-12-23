import torch
from torch import nn
from torch.nn import functional as F

from .image_pose import ImageAtomPose


def density_scale(atoms, patches):
    ratio = (atoms.float() / patches).pow(4)
    return ratio / (1 + ratio)


class GraphDensity(nn.Module):
    stride = 4

    def __init__(self, encoder_width, width):
        super().__init__()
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
        scale = density_scale(maps[:, 0].detach().sum((1, 2), keepdim=True), height * width)
        delta = self.update(torch.cat((context, rates.to(context.dtype)), -1))
        return delta, scale, maps
