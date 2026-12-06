from __future__ import annotations

import numpy as np
from PIL import Image


def _long_run_energy(mask: np.ndarray) -> float:
    h, w = mask.shape
    if w == 0 or h == 0:
        return 0.0
    runs = mask.any(axis=0) if mask.shape[1] else np.zeros(0, dtype=bool)
    return float(runs.mean())


def _rule_energy(gray: np.ndarray) -> tuple[float, float]:
    h, w = gray.shape
    x0, x1 = int(w * 0.10), int(w * 0.95)
    y0, y1 = int(h * 0.08), int(h * 0.95)
    core = gray[y0:y1, x0:x1] < 160
    horiz = float((core.mean(axis=1) > 0.30).mean())
    vert = float((core.mean(axis=0) > 0.30).mean())
    return horiz, vert


def detect_rotation(gray_or_img, threshold: float = 1.6) -> int:
    gray = np.asarray(gray_or_img.convert("L")) \
        if hasattr(gray_or_img, "convert") else np.asarray(gray_or_img)
    horiz, vert = _rule_energy(gray)
    if horiz >= vert or vert / max(horiz, 1e-6) < threshold:
        return 0
    cw = np.rot90(gray, k=-1)
    ccw = np.rot90(gray, k=1)
    cw_h, _ = _rule_energy(cw)
    ccw_h, _ = _rule_energy(ccw)
    if cw_h >= ccw_h:
        return 90
    return -90


def rotate_image(img: Image.Image, angle: int) -> Image.Image:
    if angle == 0:
        return img
    k = {90: -1, -90: 1, 180: 2}[angle]
    return img.rotate(k, expand=True)


def orient_page(png_path: str, out_path: str | None = None,
                ) -> tuple[Image.Image, int]:
    img = Image.open(png_path)
    angle = detect_rotation(img)
    out = rotate_image(img, angle)
    if out_path:
        out.save(out_path)
    return out, angle
