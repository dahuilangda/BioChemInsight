from __future__ import annotations

import re
import unicodedata


def fold(text):
    text = unicodedata.normalize('NFKC', str(text or '')).replace('$', '').replace('\\', '')
    return re.sub(r'\s+', ' ', text).strip()


def layout_words(words, image_size, page_size):
    sx, sy = page_size[0] / image_size[0], page_size[1] / image_size[1]
    out = []
    for word, box in zip(words.get('texts') or [], words.get('boxes') or []):
        try:
            x0, y0, x1, y1 = (float(value) for value in box)
        except (TypeError, ValueError):
            continue
        if not str(word).strip():
            continue
        out.append((fold(word), [min(x0, x1) * sx, min(y0, y1) * sy, max(x0, x1) * sx, max(y0, y1) * sy]))
    return out


def numbered_lines(words):
    lines, current, centre = [], [], None
    for number, (word, box) in enumerate(words, 1):
        y = (box[1] + box[3]) / 2
        if current and abs(y - centre) > (box[3] - box[1]) * .5:
            lines.append(current)
            current = []
        centre = y
        current.append(f'[{number}] {word}')
    if current:
        lines.append(current)
    return '\n'.join('  '.join(line) for line in lines)


def to_page(box, page_size):
    return [box[0] / page_size[0], box[1] / page_size[1], box[2] / page_size[0], box[3] / page_size[1]]
