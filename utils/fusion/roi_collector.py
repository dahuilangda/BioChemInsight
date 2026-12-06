from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms, roi_align

TOKENS_PER_SIDE = 12
CONTEXT_SIDE = 6


def hidden_to_bchw(hidden: torch.Tensor) -> tuple[torch.Tensor, int]:
    if hidden.dim() == 3:
        batch, length, channels = hidden.shape
        side = int(math.isqrt(length))
        if side * side != length:
            raise ValueError(f"hidden length {length} is not a perfect square")
        return hidden.transpose(1, 2).reshape(batch, channels, side, side), side
    if hidden.dim() == 4:
        batch, height, width, channels = hidden.shape
        if height != width:
            raise ValueError(f"non-square hidden grid {height}x{width} unsupported")
        return hidden.permute(0, 3, 1, 2), height
    raise ValueError(f"unexpected hidden rank {hidden.dim()}")


class RoICollector(nn.Module):
    LEVEL_SPECS = (("mid", 256), ("fine", 512), ("coarse", 1024))

    def __init__(self, mid_channels: int, fine_channels: int, coarse_channels: int,
                 out_dim: int = 1024, residual: bool = False) -> None:
        super().__init__()
        self.fine_proj = nn.Conv2d(fine_channels, out_dim, kernel_size=1)
        self.coarse_proj = nn.Conv2d(coarse_channels, out_dim, kernel_size=1)
        self.norm = nn.LayerNorm(out_dim)
        self.out_dim = out_dim
        self.residual = residual
        if residual:
            if coarse_channels != out_dim:
                raise ValueError(
                    f"residual mode requires coarse_channels == out_dim "
                    f"(got {coarse_channels} vs {out_dim})")
            nn.init.zeros_(self.fine_proj.weight)
            nn.init.zeros_(self.fine_proj.bias)
            with torch.no_grad():
                self.coarse_proj.weight.zero_()
                self.coarse_proj.weight += torch.eye(out_dim).view(out_dim, out_dim, 1, 1)
                self.coarse_proj.bias.zero_()
            nn.init.ones_(self.norm.weight)
            nn.init.zeros_(self.norm.bias)
        self.residual = residual
        if residual:
            if coarse_channels != out_dim:
                raise ValueError(
                    "residual mode requires coarse_channels == out_dim "
                    f"(got {coarse_channels} vs {out_dim}); the identity "
                    "pass-through would change dimensionality")
            nn.init.zeros_(self.fine_proj.weight)
            nn.init.zeros_(self.fine_proj.bias)
            nn.init.eye_(self.coarse_proj.weight.squeeze(-1).squeeze(-1)
                         if False else self.coarse_proj.weight.view(out_dim, -1).unsqueeze(-1).unsqueeze(-1)
                         if False else None) if False else None
            with torch.no_grad():
                self.coarse_proj.weight.zero_()
                self.coarse_proj.weight += torch.eye(out_dim).view(out_dim, out_dim, 1, 1)
                self.coarse_proj.bias.zero_()
            nn.init.ones_(self.norm.weight)
            nn.init.zeros_(self.norm.bias)

    def forward(
        self,
        levels_bchw: dict[str, torch.Tensor],
        boxes: list[torch.Tensor],
    ) -> tuple[torch.Tensor, list[list[torch.Tensor]]]:
        device = levels_bchw["fine"].device
        total = sum(box.shape[0] for box in boxes)
        if total == 0:
            empty = levels_bchw["fine"].new_zeros((0, TOKENS_PER_SIDE ** 2, self.out_dim))
            return empty, []

        fine = levels_bchw["fine"]
        abs_boxes_by_level = {
            name: [box * torch.tensor(
                [t.shape[-1], t.shape[-2], t.shape[-1], t.shape[-2]], device=device)
                for box in boxes]
            for name, t in levels_bchw.items()
        }

        fine_rois = roi_align(fine, abs_boxes_by_level["fine"],
                              (TOKENS_PER_SIDE, TOKENS_PER_SIDE),
                              spatial_scale=1.0, aligned=True)
        coarse_rois = roi_align(levels_bchw["coarse"], abs_boxes_by_level["coarse"],
                                (CONTEXT_SIDE, CONTEXT_SIDE),
                                spatial_scale=1.0, aligned=True)
        fine_tokens = self.fine_proj(fine_rois)
        coarse_up = F.interpolate(self.coarse_proj(coarse_rois),
                                  size=(TOKENS_PER_SIDE, TOKENS_PER_SIDE),
                                  mode="nearest-exact")
        if self.residual:
            coarse_full = roi_align(levels_bchw["coarse"], abs_boxes_by_level["coarse"],
                                    (TOKENS_PER_SIDE, TOKENS_PER_SIDE),
                                    spatial_scale=1.0, aligned=True)
            passthrough = coarse_full.flatten(2).transpose(1, 2)
            correction = fine_tokens.flatten(2).transpose(1, 2)
            tokens = passthrough + correction
        else:
            merged = self.norm((fine_tokens + coarse_up).permute(0, 2, 3, 1))
            tokens = merged.flatten(1, 2)

        hidden_levels: list[torch.Tensor] = []
        for name in ("mid", "fine", "coarse"):
            rois = roi_align(levels_bchw[name], abs_boxes_by_level[name],
                             (TOKENS_PER_SIDE, TOKENS_PER_SIDE),
                             spatial_scale=1.0, aligned=True)
            hidden_levels.append(rois.flatten(2).transpose(1, 2))
        per_box_hiddens = [
            [hidden_levels[0][k], hidden_levels[1][k], hidden_levels[2][k]]
            for k in range(total)
        ]
        return tokens, per_box_hiddens


def nms_boxes(boxes: torch.Tensor, scores: torch.Tensor, iou: float = 0.5) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    return nms(boxes, scores, iou)
