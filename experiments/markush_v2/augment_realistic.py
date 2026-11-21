"""合成→真实域差缩小增强管线（模拟真实专利扫描退化与干扰）。

基于实测的真实页特征：
- 笔画宽度 4.1-25.5px（合成 2.8px）
- 文字干扰：结构周围有化学标签/表格线
- 扫描伪影：JPEG、噪声、模糊、分辨率降低
"""
import io
import random

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def augment_realistic(img, rng):
    """综合真实化增强。img: RGB PIL Image → RGB PIL Image。"""
    w, h = img.size
    arr = np.array(img)

    # === 1a. 线宽变化 ===
    p = rng.random()
    if p < 0.30:
        img = img.filter(ImageFilter.MinFilter(3))
    elif p < 0.45:
        img = img.filter(ImageFilter.MinFilter(5))
    elif p < 0.55:
        img = img.filter(ImageFilter.MaxFilter(3))

    # === 1b. 分辨率降低 ===
    p = rng.random()
    if p < 0.35:
        sc = rng.uniform(0.25, 0.55)
        sw = max(1, int(w * sc))
        sh = max(1, int(h * sc))
        img = img.resize((sw, sh), Image.LANCZOS).resize((w, h), Image.LANCZOS)

    # === 2a. 高斯模糊 ===
    p = rng.random()
    if p < 0.40:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.5)))

    # === 2b. JPEG 压缩 ===
    p = rng.random()
    if p < 0.45:
        q = int(rng.uniform(25, 85))
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=q)
        buf.seek(0)
        img = Image.open(buf).convert('RGB')

    # === 2c. 亮度/对比度 ===
    p = rng.random()
    if p < 0.40:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.65, 1.35))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 1.4))

    # === 2d. 背景色变化 ===
    p = rng.random()
    if p < 0.25:
        a = np.array(img)
        gray = a.mean(axis=2)
        bg_mask = gray > 200
        bg_colors = [(245,245,240), (240,240,235), (250,248,240), (235,235,230)]
        bc = list(rng.choice(bg_colors))
        a[bg_mask] = bc
        img = Image.fromarray(a)

    # === 2e. 墨色变化 ===
    p = rng.random()
    if p < 0.20:
        a = np.array(img)
        gray = a.mean(axis=2)
        ink_colors = [(30,30,80), (60,30,30), (50,50,50)]
        ic = list(rng.choice(ink_colors))
        ink_mask = gray < 100
        a[ink_mask] = ic
        img = Image.fromarray(a)

    # === 3a. 文字块注入 ===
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

    # === 3b. 线条注入 ===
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

    # === 3c. 墨点/噪声 ===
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
