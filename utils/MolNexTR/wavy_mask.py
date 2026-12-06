
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

EDGE_BAND_FRACTION = 0.30
EDGE_MARGIN = 0.22
MIN_ATOMS = 3

MARKER_X = "x"
MARKER_DOT = "dot"


@dataclass(frozen=True)
class WavyMaskResult:
    masked: bool
    image: np.ndarray
    side: str = ""
    ghost_atom_index: int = -1
    reason: str = ""


def _foreground_bbox(gray: np.ndarray) -> tuple[int, int, int, int] | None:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    fixed = (gray < 235).astype(np.uint8) * 255
    fg = cv2.bitwise_or(otsu, fixed)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ys, xs = np.where(fg > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _edge_side_from_atoms(
    atom_sets: list[dict[str, Any]],
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
) -> tuple[str, int] | None:
    if len(atom_sets) < MIN_ATOMS:
        return None

    dummies = [
        (index, atom)
        for index, atom in enumerate(atom_sets)
        if isinstance(atom, dict) and "*" in str(atom.get("atom_symbol") or "")
    ]
    if dummies:
        dx = sum(float(a["coords"][0]) for _, a in dummies if a.get("coords")) / len(dummies)
        dy = sum(float(a["coords"][1]) for _, a in dummies if a.get("coords")) / len(dummies)
        candidates = (("left", dx), ("right", 1.0 - dx), ("top", dy), ("bottom", 1.0 - dy))
        side, _ = min(candidates, key=lambda item: item[1])
        ghost_index = dummies[0][0]
        return side, ghost_index

    backbone = [
        (index, atom)
        for index, atom in enumerate(atom_sets)
        if isinstance(atom, dict)
        and "*" not in str(atom.get("atom_symbol") or "")
    ]
    if len(backbone) < MIN_ATOMS:
        return None
    xs = [float(a["coords"][0]) for _, a in backbone if a.get("coords")]
    ys = [float(a["coords"][1]) for _, a in backbone if a.get("coords")]
    if len(xs) < MIN_ATOMS:
        return None
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    if span_x >= span_y:
        if min(xs) <= 1.0 - max(xs):
            side, target = "left", min(xs)
        else:
            side, target = "right", 1.0 - max(xs)
    else:
        if min(ys) <= 1.0 - max(ys):
            side, target = "top", min(ys)
        else:
            side, target = "bottom", 1.0 - max(ys)
    if target > EDGE_MARGIN:
        return None
    if side == "left":
        ghost_index, _ = min(backbone, key=lambda item: float(item[1]["coords"][0]))
    elif side == "right":
        ghost_index, _ = max(backbone, key=lambda item: float(item[1]["coords"][0]))
    elif side == "top":
        ghost_index, _ = min(backbone, key=lambda item: float(item[1]["coords"][1]))
    else:
        ghost_index, _ = max(backbone, key=lambda item: float(item[1]["coords"][1]))
    return side, ghost_index


def _band_slice(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    side: str,
) -> tuple[slice, slice]:
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    bw = max(6, int(round(width * EDGE_BAND_FRACTION)))
    bh = max(6, int(round(height * EDGE_BAND_FRACTION)))
    h, w = image.shape[:2]
    if side == "left":
        return slice(y1, min(y2 + bh // 2, h)), slice(max(0, x1 - 2), min(x2, x1 + bw))
    if side == "right":
        return slice(y1, min(y2 + bh // 2, h)), slice(max(x1, x2 - bw), min(w, x2 + 2))
    if side == "top":
        return slice(max(0, y1 - 2), min(y2, y1 + bh)), slice(x1, min(x2 + bw // 2, w))
    return slice(max(y1, y2 - bh), min(h, y2 + 2)), slice(x1, min(x2 + bw // 2, w))


def _draw_marker(
    image_rgb: np.ndarray,
    side: str,
    row_slice: slice,
    col_slice: slice,
    marker: str,
) -> None:
    band = image_rgb[row_slice, col_slice]
    if band.size == 0:
        return
    gray = cv2.cvtColor(band, cv2.COLOR_RGB2GRAY)
    ink = (gray < 160).sum()
    ink_frac = ink / float(gray.size)
    radius = max(3, int(round(2.5 + ink_frac * 14.0)))
    h, w = band.shape[:2]
    if side == "left":
        cx, cy = max(radius, w // 5), h // 2
    elif side == "right":
        cx, cy = w - max(radius, w // 5), h // 2
    elif side == "top":
        cx, cy = w // 2, max(radius, h // 5)
    else:
        cx, cy = w // 2, h - max(radius, h // 5)
    if marker == MARKER_DOT:
        cv2.circle(band, (cx, cy), radius, (0, 0, 0), thickness=-1, lineType=cv2.LINE_AA)
        return
    pil = Image.fromarray(band)
    draw = ImageDraw.Draw(pil)
    font_size = max(10, int(round(radius * 2.4)))
    try:
        from PIL import ImageFont

        font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
    except Exception:
        try:
            font = ImageFont.truetype("Arial.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()
    text = "x"
    try:
        tbbox = draw.textbbox((0, 0), text, font=font)
        tw, th = tbbox[2] - tbbox[0], tbbox[3] - tbbox[1]
    except Exception:
        tw, th = font_size, font_size
    tx = max(0, min(w - tw, cx - tw // 2 - tbbox[0]))
    ty = max(0, min(h - th, cy - th // 2 - tbbox[1]))
    draw.text((tx, ty), text, fill=(0, 0, 0), font=font)
    image_rgb[row_slice, col_slice] = np.asarray(pil)


def mask_wavy_attachment(
    image_rgb: np.ndarray,
    atom_sets: list[dict[str, Any]] | None,
    *,
    expected_type: str = "",
    marker: str = MARKER_X,
) -> WavyMaskResult:
    if str(expected_type or "").strip().lower() not in {"fragment", "markush"}:
        return WavyMaskResult(False, image_rgb, reason="not_fragment_or_markush")
    if image_rgb is None or image_rgb.size == 0:
        return WavyMaskResult(False, image_rgb, reason="empty_image")
    if not atom_sets:
        return WavyMaskResult(False, image_rgb, reason="no_atoms")

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb
    bbox = _foreground_bbox(gray)
    if bbox is None:
        return WavyMaskResult(False, image_rgb, reason="no_foreground")

    picked = _edge_side_from_atoms(atom_sets, bbox, image_rgb.shape)
    if picked is None:
        return WavyMaskResult(False, image_rgb, reason="no_edge_atom")
    side, ghost_index = picked

    row_slice, col_slice = _band_slice(image_rgb, bbox, side)
    band = image_rgb[row_slice, col_slice]
    if band.size == 0:
        return WavyMaskResult(False, image_rgb, reason="empty_band", side=side)

    out = image_rgb.copy()
    band_region = out[row_slice, col_slice]
    band_gray = cv2.cvtColor(band_region, cv2.COLOR_RGB2GRAY)
    ink_mask = ((band_gray < 160).astype(np.uint8)) * 255
    ink_mask = cv2.dilate(ink_mask, np.ones((3, 3), np.uint8), iterations=1)
    if int(ink_mask.sum()) > 0:
        inpainted = cv2.inpaint(band_region, ink_mask, 3, cv2.INPAINT_TELEA)
        out[row_slice, col_slice] = inpainted
    _draw_marker(out, side, row_slice, col_slice, marker)
    return WavyMaskResult(True, out, side=side, ghost_atom_index=ghost_index, reason="masked")
