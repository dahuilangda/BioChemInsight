from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np


class SearchScorer:
    def __init__(self, device: str):
        self.device = "cpu"
        self.gpu_batches = 0
        self.devices: tuple[str, ...] = ()
        self.used_devices: set[str] = set()
        self._executor: ThreadPoolExecutor | None = None
        if device == "cpu":
            return
        if device != "auto" and not re.fullmatch(r"cuda(?::(?:all|\d+(?:,\d+)*))?", device):
            raise ValueError("layout device must be cpu, auto, cuda, cuda:all, or cuda:N[,M...]")
        try:
            import torch
        except (ImportError, OSError):
            if device == "auto":
                return
            raise ValueError("CUDA layout requires a CUDA-enabled PyTorch installation") from None
        if not torch.cuda.is_available():
            if device == "auto":
                return
            raise ValueError("CUDA layout device is unavailable")
        count = torch.cuda.device_count()
        if device == "cuda:all":
            indices = tuple(range(count))
        elif ":" in device:
            indices = tuple(dict.fromkeys(map(int, device.split(":", 1)[1].split(","))))
        else:
            indices = (torch.cuda.current_device(),)
        for index in indices:
            if index >= count:
                raise ValueError(f"CUDA layout device {index} is unavailable")
        self.devices = tuple(f"cuda:{index}" for index in indices)
        self.device = self.devices[0] if len(self.devices) == 1 else device
        self._torch = torch

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None

    def costs(self, coordinates, placed, parents, ni, ci, overlap, bonds, placed_segments, margin):
        coordinates, placed = np.asarray(coordinates), np.asarray(placed)
        parents, ci = np.asarray(parents), np.asarray(ci)
        placed_segments = None if placed_segments is None else np.asarray(placed_segments)
        atom_pairs = coordinates.shape[1] * placed.shape[1]
        bond_pairs = len(bonds) * placed_segments.shape[1] if placed_segments is not None else 0
        pairs = atom_pairs + bond_pairs
        workers = max(1, min(len(parents) // 64, len(parents) * pairs // 1_000_000))
        devices = self.devices[:workers]

        def score(device, start, stop):
            indices, local_parents = np.unique(parents[start:stop], return_inverse=True)
            return self._device_costs(
                device,
                coordinates[start:stop],
                placed[indices],
                local_parents,
                ni,
                ci[start:stop],
                overlap,
                bonds,
                None if placed_segments is None else placed_segments[indices],
                margin,
                pairs,
            )

        if len(devices) == 1:
            result = self._device_costs(
                devices[0], coordinates, placed, parents, ni, ci,
                overlap, bonds, placed_segments, margin, pairs,
            )
        else:
            bounds = np.linspace(0, len(parents), len(devices) + 1, dtype=int)
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=len(self.devices))
            futures = [
                self._executor.submit(score, device, bounds[i], bounds[i + 1])
                for i, device in enumerate(devices)
            ]
            result = np.concatenate([future.result() for future in futures])
        self.used_devices.update(devices)
        self.gpu_batches += 1
        return result

    def _device_costs(
        self,
        device,
        coordinates,
        placed,
        parents,
        ni,
        ci,
        overlap,
        bonds,
        placed_segments,
        margin,
        pairs,
    ):
        torch = self._torch

        def tensor(value, dtype=torch.float32):
            return torch.as_tensor(np.asarray(value), dtype=dtype, device=device)

        parent_indices = tensor(parents, torch.long)
        coordinates = tensor(coordinates)
        placed = tensor(placed)
        ci = tensor(ci, torch.long)
        bond_rows = tensor(bonds, torch.long)
        segments = tensor(placed_segments) if placed_segments is not None else None
        free, _ = torch.cuda.mem_get_info(device)
        pair_budget = min(750_000, free // 1024)
        chunk = max(1, min(256, pair_budget // max(pairs, 1)))
        result = []
        with torch.inference_mode():
            for start in range(0, len(parents), chunk):
                stop = start + chunk
                parent = parent_indices[start:stop]
                new = coordinates[start:stop]
                distances = (new[:, :, None] - placed[parent, None]).square_().sum(dim=-1).sqrt_()
                gap = torch.sub(overlap, distances, out=distances).clamp_min_(0)
                gap[torch.arange(len(new), device=device), ni, ci[start:stop]] = 0
                atoms = 80 * gap.square_().sum(dim=(1, 2))
                crossings = (
                    _segment_cost(new[:, bond_rows], segments[parent], margin)
                    if segments is not None
                    else torch.zeros_like(atoms)
                )
                result.append(torch.stack((atoms, crossings), dim=1))
            return torch.cat(result).cpu().numpy()


def _segment_cost(new, placed, margin):
    a, b = new[:, :, None, 0], new[:, :, None, 1]
    c, d = placed[:, None, :, 0], placed[:, None, :, 1]

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    def distance_squared(offset, direction, squared_length):
        projection = (offset * direction).sum(dim=-1) / squared_length
        return (offset - projection.clamp(0, 1)[..., None] * direction).square().sum(dim=-1)

    ab, cd = b - a, d - c
    ac, ad, bc = c - a, d - a, b - c
    ca = a - c
    crossing = ((cross(ab, ac) > 0) != (cross(ab, ad) > 0)) & (
        (cross(cd, ca) > 0) != (cross(cd, bc) > 0)
    )
    crossing &= (
        (a.minimum(b) - margin <= c.maximum(d))
        & (a.maximum(b) + margin >= c.minimum(d))
    ).all(dim=-1)
    ab_length = ab.square().sum(dim=-1).clamp_min(1e-12)
    cd_length = cd.square().sum(dim=-1).clamp_min(1e-12)
    distance = distance_squared(ca, cd, cd_length).minimum(distance_squared(bc, cd, cd_length))
    distance = distance.minimum(distance_squared(ac, ab, ab_length)).minimum(
        distance_squared(ad, ab, ab_length)
    )
    gap = (margin - distance.masked_fill(crossing, 0).sqrt()).clamp_min_(0)
    return 500 * gap.square().sum(dim=(1, 2))
