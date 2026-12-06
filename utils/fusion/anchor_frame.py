from __future__ import annotations

import torch

EPS = 1e-6

ANCHOR_COORD_KEYS = (
    "attachment_points",
    "attachment_anchor_points",
    "attachment_atom_coords",
)


def _box_tensors(box: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x1, y1, x2, y2 = box[..., 0], box[..., 1], box[..., 2], box[..., 3]
    width = (x2 - x1).clamp(min=EPS)
    height = (y2 - y1).clamp(min=EPS)
    return x1, y1, width, height


def page_to_roi(points: torch.Tensor, box: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x1, y1, width, height = _box_tensors(box)
    rx = (points[..., 0] - x1) / width
    ry = (points[..., 1] - y1) / height
    roi = torch.stack([rx, ry], dim=-1)
    valid = (rx >= -EPS) & (rx <= 1 + EPS) & (ry >= -EPS) & (ry <= 1 + EPS)
    return roi, valid


def roi_to_page(points: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    x1, y1, width, height = _box_tensors(box)
    return torch.stack([x1 + points[..., 0] * width,
                        y1 + points[..., 1] * height], dim=-1)


def anchor_distance_thresholds(box: torch.Tensor, base: float = 0.25) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, width, height = _box_tensors(box)
    return base / width, base / height


def within_page_threshold(
    delta: torch.Tensor, box: torch.Tensor, base: float = 0.25
) -> torch.Tensor:
    _, _, width, height = _box_tensors(box)
    page_dx = delta[..., 0] * width
    page_dy = delta[..., 1] * height
    return (page_dx.abs() <= base) & (page_dy.abs() <= base)


def reanchor_refs(
    refs: dict[str, torch.Tensor], boxes: list[torch.Tensor],
    mask_keys: tuple[str, ...] = ANCHOR_COORD_KEYS,
) -> dict[str, torch.Tensor]:
    flat_boxes = torch.cat([b for b in boxes if b.numel()], dim=0) if sum(
        b.numel() for b in boxes) else torch.zeros(0, 4)
    if flat_boxes.shape[0] != _rows(refs):
        raise ValueError(
            f"reanchor_refs: {flat_boxes.shape[0]} boxes but refs have "
            f"{_rows(refs)} rows (expand_refs_for_boxes must run first)"
        )
    out = dict(refs)
    for key in mask_keys:
        value = refs.get(key)
        if not torch.is_tensor(value) or value.dim() < 2 or value.shape[-1] != 2:
            continue
        rows, k = value.shape[0], value.shape[1]
        reanchored = torch.empty_like(value)
        for row in range(rows):
            roi, valid = page_to_roi(value[row], flat_boxes[row])
            roi = torch.where(valid.unsqueeze(-1), roi, torch.full_like(roi, -1.0))
            reanchored[row] = roi
        out[key] = reanchored
    return out


def reanchor_predictions(
    predictions: list[dict], boxes: torch.Tensor
) -> list[dict]:
    out: list[dict] = []
    for index, prediction in enumerate(predictions):
        if not isinstance(prediction, dict):
            out.append(prediction)
            continue
        converted = dict(prediction)
        points = converted.get("anchor_points")
        if torch.is_tensor(points) and points.dim() == 2 and points.shape[-1] == 2:
            converted["anchor_points"] = roi_to_page(points, boxes[index])
            converted["anchor_points_frame"] = "page"
        attachment = converted.get("attachment_set_predictions")
        if torch.is_tensor(attachment) and attachment.dim() == 2 and attachment.shape[-1] == 2:
            converted["attachment_set_predictions"] = roi_to_page(attachment, boxes[index])
        out.append(converted)
    return out


def _rows(refs: dict[str, torch.Tensor]) -> int:
    for key in ANCHOR_COORD_KEYS:
        value = refs.get(key)
        if torch.is_tensor(value) and value.dim() >= 2:
            return int(value.shape[0])
    for value in refs.values():
        if torch.is_tensor(value) and value.dim() >= 1:
            return int(value.shape[0])
    raise ValueError("refs carry no row axis")
