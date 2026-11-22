"""Engineered detection/readout head (production model.py untouched).

Limitations of the DenseHead being replaced:
- center/offset are 1×1 convs totalling 291 parameters with a 0.63-bond
  receptive field; 38.9M backbone capacity is truncated by the head
  (head-level fine-tuning peak plateau 0.43-0.63)
- AtomTransformer is geometry-blind (equivariance probe max|Δ|=4.8e-7;
  coordinates never enter attention)

Changes (all other structure/weights fully compatible with DenseHead,
loaded with strict=False):
1. center/offset become CenterNet-style 2×(3×3 conv-256+GN+GELU) + 1×1 output
2. read() concatenates 2D Fourier coordinates into node features
   (8 bands × sin/cos × 2 coordinates = 32 dims), so the node MLP input is
   c+32 — ring-membership/functional-group coordination moves from implicit
   in content to explicit
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from training.molsight_dense.model import DenseHead, sample_points

FOURIER_BANDS = 8
FOURIER_DIM = 4 * FOURIER_BANDS   # 2 coordinates × 8 bands × (sin+cos)


def coord_fourier(points: torch.Tensor) -> torch.Tensor:
    """Normalized coordinates (B,N,2) to Fourier features (B,N,FOURIER_DIM)."""
    bands = 2 ** torch.arange(FOURIER_BANDS, device=points.device) * math.pi
    ang = points.unsqueeze(-1) * bands          # (B,N,2,BANDS)
    return torch.cat([ang.sin(), ang.cos()], dim=-1).reshape(
        points.shape[0], points.shape[1], -1)


class DetectionHead(DenseHead):
    """Engineered head: compatible load (strict=False) + deep detection
    trunk + geometric readout. Shared detection trunk (original CenterNet
    design): a single trunk feeding two 1×1 output heads; encode() is
    overridden to route through the shared trunk (saves half the activations
    and compute)."""

    def __init__(self, config):
        super().__init__(config)
        c = config.channels
        self.det_trunk = nn.Sequential(
            nn.Conv2d(c, 128, 3, padding=1),
            nn.GroupNorm(math.gcd(8, 128), 128), nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.GroupNorm(math.gcd(8, 128), 128), nn.GELU())
        self.center = nn.Conv2d(128, 1, 1)
        nn.init.constant_(self.center.bias, -4.6)
        self.offset = nn.Conv2d(128, 2, 1)
        # node MLP input extended with Fourier dims (fresh weights; trained
        # at 1e-4 in the v5 round)
        d_in = c + FOURIER_DIM
        self.node = nn.Sequential(
            nn.Linear(d_in, config.node_dim), nn.GELU(),
            nn.Linear(config.node_dim, config.node_dim), nn.GELU(),
            nn.Linear(config.node_dim, config.node_dim))

    def encode(self, image, semantic):
        pixel = self.pixel(image)
        semantic = F.interpolate(self.semantic(semantic),
                                 size=pixel.shape[-2:], mode='bilinear',
                                 align_corners=False)
        visual = self.fuse(torch.cat((pixel, semantic), 1))
        # Gradient checkpointing: trade recompute for memory (the 384²
        # high-resolution trunk activations dominate).
        # Condition on is_grad_enabled only — training runs eval throughout
        # (BN running-stats discipline); calibration under no_grad passes
        # through naturally
        if torch.is_grad_enabled():
            det = torch.utils.checkpoint.checkpoint(
                self.det_trunk, visual, use_reentrant=False)
        else:
            det = self.det_trunk(visual)
        return {'visual': visual, 'heatmap': self.center(det),
                'offset': self.offset(det).sigmoid()}

    def read(self, encoded, points, image_size, with_bonds=True):
        feat = sample_points(encoded['visual'], points)
        feat = feat.to(encoded['visual'].dtype)
        four = coord_fourier(points.float()).to(feat.dtype)
        nodes = self.node(torch.cat([feat, four], dim=-1))
        if hasattr(self, 'atom_transformer'):
            nodes = self.atom_transformer(nodes)
        result = {name: head(nodes) for name, head in self.states.items()}
        if with_bonds:
            result['joint_bonds'], result['double_defined'] = \
                self.bonds(encoded['visual'], points, nodes, image_size)
        return result
