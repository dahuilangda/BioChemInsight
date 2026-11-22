"""Augmentation pipeline narrowing the synthetic-to-real domain gap
(simulating real patent scan degradation and distractors).

Based on measured real-page characteristics:
- stroke width 4.1-25.5px (synthetic: 2.8px)
- text distractors: chemical labels/table lines around structures
- scan artifacts: JPEG, noise, blur, reduced resolution
"""
import io
import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def augment_realistic(img, rng):
    """Composite realism augmentation. img: RGB PIL Image -> RGB PIL Image."""
    w, h = img.size
    arr = np.array(img)

    # === 1a. Stroke width variation ===
    p = rng.random()
    if p < 0.30:
        img = img.filter(ImageFilter.MinFilter(3))
    elif p < 0.45:
        img = img.filter(ImageFilter.MinFilter(5))
    elif p < 0.55:
        img = img.filter(ImageFilter.MaxFilter(3))

    # === 1b. Resolution reduction ===
    p = rng.random()
    if p < 0.35:
        sc = rng.uniform(0.25, 0.55)
        sw = max(1, int(w * sc))
        sh = max(1, int(h * sc))
        img = img.resize((sw, sh), Image.LANCZOS).resize((w, h), Image.LANCZOS)

    # === 2a. Gaussian blur ===
    p = rng.random()
    if p < 0.40:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.5)))

    # === 2b. JPEG compression ===
    p = rng.random()
    if p < 0.45:
        q = int(rng.uniform(25, 85))
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=q)
        buf.seek(0)
        img = Image.open(buf).convert('RGB')

    # === 2c. Brightness/contrast ===
    p = rng.random()
    if p < 0.40:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.65, 1.35))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 1.4))

    # === 2d. Background color variation ===
    p = rng.random()
    if p < 0.25:
        a = np.array(img)
        gray = a.mean(axis=2)
        bg_mask = gray > 200
        bg_colors = [(245,245,240), (240,240,235), (250,248,240), (235,235,230)]
        bc = list(rng.choice(bg_colors))
        a[bg_mask] = bc
        img = Image.fromarray(a)

    # === 2e. Ink color variation ===
    p = rng.random()
    if p < 0.20:
        a = np.array(img)
        gray = a.mean(axis=2)
        ink_colors = [(30,30,80), (60,30,30), (50,50,50)]
        ic = list(rng.choice(ink_colors))
        ink_mask = gray < 100
        a[ink_mask] = ic
        img = Image.fromarray(a)

    # === 3a. Text block injection ===
    p = rng.random()
    if p < 0.35:
        draw = ImageDraw.Draw(img)
        for _ in range(rng.randint(1, 4)):
            tx = rng.randint(0, max(1, w - 100))
            ty = rng.randint(0, max(1, h - 30))
            bw = rng.randint(40, 150)
            bh = rng.randint(8, 25)
            c = rng.choice([(80,80,80), (100,100,100), (60,60,60)])
            draw.rectangle([tx, ty, tx+bw, ty+bh], fill=c)

    # === 3b. Line injection ===
    p = rng.random()
    if p < 0.25:
        draw = ImageDraw.Draw(img)
        for _ in range(rng.randint(1, 3)):
            x1 = rng.randint(0, max(1, w-1))
            y1 = rng.randint(0, max(1, h-1))
            x2 = x1 + rng.randint(-200, 200)
            y2 = y1 + rng.randint(-50, 50)
            lw = rng.randint(1, 3)
            c = rng.choice([(100,100,100), (80,80,80)])
            draw.line([x1, y1, x2, y2], fill=c, width=lw)

    # === 3c. Ink dots/noise ===
    p = rng.random()
    if p < 0.30:
        draw = ImageDraw.Draw(img)
        for _ in range(rng.randint(5, 30)):
            dx = rng.randint(0, max(1, w-1))
            dy = rng.randint(0, max(1, h-1))
            dr = rng.randint(1, 4)
            c = rng.choice([(50,50,50), (80,80,80), (30,30,30)])
            draw.ellipse([dx, dy, dx+dr, dy+dr], fill=c)

    return img
