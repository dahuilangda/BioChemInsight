from collections.abc import Iterable

import torch


def partial_stereo_targets(
    edges: torch.Tensor,
    wedges: Iterable[tuple[int, int, int]],
) -> torch.Tensor:
    if edges.ndim != 2 or edges.shape[0] != edges.shape[1]:
        raise ValueError("Expected a square edge matrix")
    targets = torch.full_like(edges, -100)
    for start, end, label in wedges:
        if not 0 <= start < len(edges) or not 0 <= end < len(edges) or start == end:
            raise ValueError("Wedge endpoints are outside the atom graph")
        if label not in (5, 6) or edges[start, end] != 1 or edges[end, start] != 1:
            raise ValueError("Wedge annotation must describe an existing single bond")
        if targets[start, end] != -100:
            raise ValueError("A bond has more than one wedge annotation")
        targets[start, end] = label
        targets[end, start] = 11 - label
    return targets
