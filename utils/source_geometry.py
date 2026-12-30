import re
from math import isfinite


def source_box(box, width, height):
    if not isinstance(box, (tuple, list)) or len(box) != 4:
        return None
    if not all(type(v) in (int, float) and isfinite(v) for v in (*box, width, height)):
        return None
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        return None
    return [left / width, top / height, right / width, bottom / height]


def measurement_box(box, region=(0, 0, 1, 1)):
    bounds = source_box(box, 1000, 1000)
    if not bounds:
        return {}
    x, y, width, height = region
    left, top, right, bottom = bounds
    return {"source_cell": {"box": [
        x + left * width, y + top * height,
        min(1, x + right * width), min(1, y + bottom * height),
    ]}}


def _word_rects(page):
    import pymupdf

    for word in page.get_text('words'):
        rect = pymupdf.Rect(word[:4]) * page.rotation_matrix
        rect &= page.rect
        if not rect.is_empty:
            yield rect, word[4]


def page_words(page):
    return [(source_box(list(rect), page.rect.width, page.rect.height), text)
            for rect, text in _word_rects(page)]


def page_anchors(page, clip=None):
    lines = []
    words = [(rect, token) for rect, token in _word_rects(page) if clip is None or clip.contains(rect)]
    for rect, token in sorted(words, key=lambda pair: pair[0].y0 + pair[0].y1):
        center = (rect.y0 + rect.y1) / 2
        if not lines or center - lines[-1][0] > rect.height * .4:
            lines.append((center, []))
        lines[-1][1].append((rect, token))

    anchors = {}
    transcript = []
    for _, line in lines:
        parts = []
        for rect, token in sorted(line, key=lambda pair: pair[0].x0):
            if parts and rect.x0 - parts[-1][0].x1 <= rect.height * .12:
                parts[-1][0] |= rect
                parts[-1][1] += token
            else:
                parts.append([rect, token])
        labels = []
        for rect, token in parts:
            if token.strip():
                key = len(anchors) + 1
                anchors[key] = source_box(list(rect), page.rect.width, page.rect.height)
                token = f'[{key}]{token}'
            labels.append(token)
        transcript.append(' '.join(labels))
    return anchors, '\n'.join(transcript)


def anchor_words(transcript):
    return {int(match.group(1)): match.group(2) for match in re.finditer(r'\[(\d+)\](\S+)', transcript)}


def measurement_source(position, anchors):
    return {'source_cell': {'box': anchors[position]}}


def _decimal_spans(ink):
    import numpy as np

    height = ink.shape[0]
    edges = np.flatnonzero(np.diff(ink.any(axis=0), prepend=False, append=False))
    run = []
    for left, right in edges.reshape(-1, 2).tolist():
        rows = np.flatnonzero(ink[:, left:right].any(axis=1))
        dot = rows[0] >= height * .62 and right - left <= height * .35
        digit = rows[-1] - rows[0] >= height * .55 and right - left <= height * .9
        if run and (not (dot or digit) or left - run[-1][1] > height * (.36 if dot or run[-1][2] else .23)):
            yield from _decimal_run(run)
            run = []
        if dot or digit:
            run.append((left, right, dot))
    yield from _decimal_run(run)


def _decimal_run(run):
    dots = [i for i, part in enumerate(run) if part[2]]
    if len(dots) == 1 and 0 < dots[0] < len(run) - 1:
        yield run[0][0], run[-1][1], dots[0], len(run) - dots[0] - 1


def _join_decimals(band, ink):
    merged = []
    for rect in sorted(band):
        left, top, right, bottom = rect
        if merged:
            x, y, end, base = merged[-1]
            height = bottom - top
            if (0 <= left - end <= height * .36 and max(abs(top-y), abs(bottom-base)) <= height * .2):
                strip = ink[min(y, top):max(base, bottom), x:right]
                if any(x + start < end and x + stop > left for start, stop, _, _ in _decimal_spans(strip)):
                    merged[-1] = (x, min(y, top), right, max(base, bottom))
                    continue
        merged.append(rect)
    return merged


def image_anchors(image_path, sheet_path, region=(0, 0, 1, 1)):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    gray = np.asarray(image.convert("L"))
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    step = max(2, image.width // 260)
    mask = cv2.dilate(ink, np.ones((2, step), np.uint8))
    components = cv2.connectedComponentsWithStats(mask)[2][1:]
    boxes = []
    for left, top, width, height, area in components.tolist():
        if not (4 <= height <= image.height * .06 and step < width <= image.width * .35 and area >= 12):
            continue
        boxes.append((left, top, left + width, top + height))
    if not boxes:
        return {}
    bands = []
    for rect in sorted(boxes, key=lambda b: b[1] + b[3]):
        center = (rect[1] + rect[3]) / 2
        if not bands or center - bands[-1][0] > (rect[3] - rect[1]) * .45:
            bands.append((center, []))
        bands[-1][1].append(rect)
    original = set(boxes)
    bands = [(center, _join_decimals(band, ink)) for center, band in bands]
    joined = [rect for _, band in bands for rect in band if rect not in original]
    if joined:
        for _, band in bands:
            band[:] = [rect for rect in band if rect not in original or not any(
                x <= rect[0] and rect[2] <= end and y < rect[1] and rect[3] <= base + 1
                for x, y, end, base in joined
            )]
        bands = [(center, band) for center, band in bands if band]
    widths = []
    tiles = []
    for _, band in bands:
        x = 0
        for rect in sorted(band):
            x = max(x, rect[0])
            tiles.append((x, rect))
            x += max(40, rect[2] - rect[0] + 4)
        widths.append(x)
    height = sum(max(b[3] - b[1] for b in band) + 22 for _, band in bands)
    if max(widths) * height > 24000000:
        return {}
    sheet = Image.new("RGB", (max(widths), height), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    anchors = {}
    ox, oy, sx, sy = region
    y = 0
    for _, band in bands:
        for _ in band:
            index = len(anchors) + 1
            x, rect = tiles[index - 1]
            draw.text((x, y), str(index), "#095bcb", font)
            sheet.paste(image.crop(rect), (x, y + 18))
            l, t, r, b = source_box(rect, *image.size)
            anchors[index] = [ox + sx*l, oy + sy*t, min(1, ox + sx*r), min(1, oy + sy*b)]
        y += max(b[3] - b[1] for b in band) + 22
    sheet.save(sheet_path)
    return anchors


def validate_table_positions(table, anchors, gaps):
    from statistics import median

    rows = table['rows']
    if len(rows) < 4 or len(table['columns']) < 2:
        return
    locations = []
    for row in rows:
        addresses = row.get('source_ids') or []
        locations.append({
            i: anchors[key] for i, key in enumerate(addresses)
            if key in anchors and row['values'][i] is not None
        })
    lanes = {}
    for i in range(len(table['columns'])):
        boxes = [line[i] for line in locations if i in line]
        if len(boxes) < 4:
            continue
        x = median((b[0] + b[2]) / 2 for b in boxes)
        tolerance = median(b[2] - b[0] for b in boxes)
        if sum(b[0] - tolerance / 2 <= x <= b[2] + tolerance / 2 for b in boxes) >= .7 * len(boxes):
            lanes[i] = (x, tolerance)
    if len(lanes) < 2:
        return
    for row, line in zip(rows, locations):
        y = median((b[1] + b[3]) / 2 for b in line.values()) if len(line) >= 3 else None
        for i, box in line.items():
            if i not in lanes:
                continue
            x, width = lanes[i]
            if box[0] - width / 2 <= x <= box[2] + width / 2 and (y is None or box[1] <= y <= box[3]):
                continue
            gaps.append(f"Inconsistent position: {row['compound_id']} · {table['columns'][i]['column']} · {row['values'][i]}")
            row['values'][i] = None


def indexed_regions(anchors, words):
    from bisect import bisect_left, bisect_right

    centers = sorted(((t + b) / 2, (l + r) / 2, text) for (l, t, r, b), text in words)
    heights = [y for y, _, _ in centers]
    rows = []
    for key, (left, top, right, bottom) in anchors.items():
        x, y = (left + right) / 2, (top + bottom) / 2
        if not rows or abs(y - rows[-1][0]) > (bottom - top) * .45:
            rows.append((y, []))
        band = centers[bisect_left(heights, top):bisect_right(heights, bottom)]
        tokens = sorted((cx, text) for _, cx, text in band if left <= cx <= right)
        label = ''.join(text for _, text in tokens) or '?'
        rows[-1][1].append(f"[{key}]x{round(x * 1000)}={label}")
    return '\n'.join(' '.join(row) for _, row in rows)


def complete_decimal_box(page, box, value):
    import numpy as np
    import pymupdf

    left, top, right, bottom = box
    whole, fraction = value.split('.')
    width, height = page.rect.width, page.rect.height
    line = (bottom - top) * height
    if not 2 <= line <= 50 or (right - left) * width >= line * .59 * (len(value) - 1):
        return box
    margin = line * len(value)
    clip = pymupdf.Rect(left * width - margin, top * height, right * width + margin, bottom * height) & page.rect
    scale = 3
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip, colorspace=pymupdf.csGRAY)
    ink = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width) < 160
    for start, stop, before, after in _decimal_spans(ink):
        if (before, after) != (len(whole), len(fraction)):
            continue
        x0, x1 = [(pix.x + x) / (width * scale) for x in (start, stop)]
        if x0 <= (left + right) / 2 <= x1 and x1 - x0 > right - left:
            return [min(left, x0), top, max(right, x1), bottom]
    return box
