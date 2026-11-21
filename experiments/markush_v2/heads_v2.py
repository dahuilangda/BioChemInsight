"""V2 工程化检测/读出头（toy 清查修复，生产 model.py 不动）。

toy 清查实证（2026-11-19）：
- center/offset 1×1 conv 共 291 参数、感受野 0.63 键长——38.9M 骨干容量
  被 0.01% 的头截断（三轮头级微调峰值平台 0.43-0.63 的根因）
- AtomTransformer 几何盲（等变性探针 max|Δ|=4.8e-7，坐标不进 attention）
  ——K=n_gold 对照 parse 0/40 的主矛盾之一

V2 改动（其余结构/权重与 DenseHead 完全兼容，strict=False 载入）：
1. center/offset → CenterNet 式 2×(3×3 conv-256+GN+GELU) + 1×1 输出
2. read() 节点特征拼接 2D Fourier 坐标（8 频带×sin/cos×2 坐标=32 维），
   node MLP 输入 c+32——环归属/官能团协调从内容隐式变显式
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from training.molsight_dense.model import DenseHead, sample_points

FOURIER_BANDS = 8
FOURIER_DIM = 4 * FOURIER_BANDS   # 2 坐标 × 8 频带 × (sin+cos)


def coord_fourier(points: torch.Tensor) -> torch.Tensor:
    """归一化坐标 (B,N,2) → Fourier 特征 (B,N,FOURIER_DIM)。"""
    bands = 2 ** torch.arange(FOURIER_BANDS, device=points.device) * math.pi
    ang = points.unsqueeze(-1) * bands          # (B,N,2,BANDS)
    return torch.cat([ang.sin(), ang.cos()], dim=-1).reshape(
        points.shape[0], points.shape[1], -1)


class DenseHeadV2(DenseHead):
    """工程化头：compatible-load（strict=False）+ 深检测干 + 几何读出。
    检测干共享（CenterNet 原版设计）：单 trunk + 两个 1×1 输出头，
    encode() 重写走共享干（省一半激活与算力）。"""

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
        # node MLP 输入扩 Fourier 维（fresh 权重，v5 轮以 1e-4 训练）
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
        # 梯度检查点：重算换显存（384² 高分辨率干的激活是大头）。
        # 条件只用 is_grad_enabled——训练全程 eval（BN 统计纪律），
        # 校准在 no_grad 下自然直通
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
