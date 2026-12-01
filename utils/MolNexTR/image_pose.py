from collections.abc import Callable, Sequence
from math import isqrt

import numpy as np
import torch
from torch import nn


class ImageAtomPose(nn.Module):
    def __init__(self, atom_width: int, image_width: int, *, refine: bool = False, fine_width: int = 0, coarse_first: bool = False):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(atom_width), nn.Linear(atom_width, 96))
        self.key = nn.Sequential(nn.LayerNorm(image_width + 2), nn.Linear(image_width + 2, 96))
        self.coarse_first = coarse_first
        self.fine_projection = None
        if fine_width:
            with torch.random.fork_rng(devices=[]):
                self.fine_projection = nn.Linear(fine_width, image_width)
            nn.init.zeros_(self.fine_projection.weight)
            nn.init.zeros_(self.fine_projection.bias)
        self.offset = None
        if refine:
            self.offset = nn.Sequential(nn.Linear(192, 96), nn.GELU(), nn.Linear(96, 2))
            nn.init.zeros_(self.offset[-1].weight)
            nn.init.zeros_(self.offset[-1].bias)

    @staticmethod
    def select_cells(scores: torch.Tensor, *, unique: bool = False) -> torch.Tensor:
        cells = scores.argmax(dim=-1)
        if not unique or cells.numel() > scores.size(-1) or cells.unique().numel() == cells.numel():
            return cells

        from scipy.optimize import linear_sum_assignment

        _, assigned = linear_sum_assignment(scores.detach().float().cpu().numpy(), maximize=True)
        return torch.as_tensor(assigned, device=scores.device)

    @staticmethod
    def image_grid(image: torch.Tensor) -> torch.Tensor:
        if image.ndim == 4:
            return image
        batch, count, channels = image.shape
        side = isqrt(count)
        if side * side != count:
            raise ValueError('Flattened atom pose features require a square grid')
        return image.reshape(batch, side, side, channels)

    @staticmethod
    def child_logits(logits: torch.Tensor, height: int, width: int) -> torch.Tensor:
        return (logits.unflatten(-1, (height // 2, 2, width // 2, 2))
                .transpose(-3, -2).flatten(-2).flatten(-3, -2))

    def select_grid_cells(self, logits: torch.Tensor, height: int, width: int, *,
                          unique: bool = False) -> torch.Tensor:
        if not self.coarse_first or (unique and logits.size(0) > height * width // 4):
            return self.select_cells(logits, unique=unique)
        children = self.child_logits(logits, height, width)
        parents = self.select_cells(children.float().logsumexp(dim=-1), unique=unique)
        selected = children[torch.arange(len(parents), device=parents.device), parents].argmax(dim=-1)
        y = 2 * parents.div(width // 2, rounding_mode='floor') + selected.div(2, rounding_mode='floor')
        x = 2 * parents.remainder(width // 2) + selected.remainder(2)
        return y * width + x

    def image_features(self, coarse: torch.Tensor, fine: torch.Tensor | None = None) -> torch.Tensor:
        coarse = self.image_grid(coarse)
        if self.fine_projection is None:
            return coarse
        if fine is None:
            raise ValueError('Fine atom pose requires the first Swin feature stage')
        fine = self.image_grid(fine)
        expanded = torch.nn.functional.interpolate(
            coarse.permute(0, 3, 1, 2), size=fine.shape[1:3], mode='bilinear', align_corners=False,
        ).permute(0, 2, 3, 1)
        return expanded + self.fine_projection(fine)

    def forward(self, atoms: torch.Tensor, image: torch.Tensor, *, unique: bool = False) -> torch.Tensor:
        if image.ndim == 2:
            side = isqrt(image.shape[0])
            image = image.reshape(side, side, image.shape[-1])
        height, width, channels = image.shape
        y = (torch.arange(height, device=image.device, dtype=image.dtype) + 0.5) / height
        x = (torch.arange(width, device=image.device, dtype=image.dtype) + 0.5) / width
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((xx.flatten(), yy.flatten()), dim=1)
        keys = self.key(torch.cat((image.reshape(-1, channels), grid), dim=-1))
        queries = self.query(atoms)
        scores = queries @ keys.transpose(0, 1) / (96 ** 0.5)
        cells = self.select_grid_cells(scores, height, width, unique=unique)
        points = grid[cells]
        if self.offset is not None:
            latent = torch.cat((queries, keys[cells]), dim=-1)
            delta = self.offset(latent).tanh() * 0.5
            points = points + delta / points.new_tensor((width, height))
        return points



class MarkushPositionHead(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.role = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.anchor = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64))
        self.member = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64))

    def forward(self, atoms: torch.Tensor) -> list[dict]:
        roles = self.role(atoms).squeeze(-1)
        anchors = torch.where(roles > 0)[0]
        scores = self.anchor(atoms[anchors]) @ self.member(atoms).transpose(0, 1) / 8
        selected = (scores > 0) & (roles <= 0)
        return [
            {'anchor': index, 'members': torch.where(members)[0].tolist()}
            for index, members in zip(anchors.tolist(), selected, strict=True)
            if members.any()
        ]


def transform_with_pose(
    transform: Callable, image: np.ndarray, source_shape: tuple[int, int]
) -> tuple[dict, dict]:
    height, width = image.shape[:2]
    source_height, source_width = source_shape
    result = transform(image=image, keypoints=[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    origin, horizontal, vertical = np.asarray(result['keypoints'], dtype=float)[:, :2]
    basis = np.column_stack((horizontal - origin, vertical - origin))
    inverse = np.diag([source_width / width, source_height / height]) @ np.linalg.inv(basis)
    model_height, model_width = result['image'].shape[-2:]
    offset = -inverse @ origin + (np.array([source_width / width, source_height / height]) - 1) / 2
    normalized_to_source = np.column_stack((inverse @ np.diag([model_width, model_height]), offset))
    return result, {
        'frame': 'recognizer_input_pixels',
        'width': source_width,
        'height': source_height,
        'normalized_to_pixels': normalized_to_source.tolist(),
    }


def project_atoms(pose: dict, coordinates: Sequence[Sequence[float]]) -> list[dict]:
    transform = np.asarray(pose['normalized_to_pixels'], dtype=float)
    points = np.asarray(coordinates, dtype=float).reshape(-1, 2)
    pixels = points @ transform[:, :2].T + transform[:, 2]
    width, height = pose['width'], pose['height']
    return [
        {
            'atom_number': str(index),
            'x': float(x),
            'y': float(y),
            'in_bounds': bool(0 <= x < width and 0 <= y < height),
        }
        for index, (x, y) in enumerate(pixels)
    ]
