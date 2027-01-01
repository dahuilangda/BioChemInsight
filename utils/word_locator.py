from __future__ import annotations

import re
import unicodedata


def fold(text):
    text = unicodedata.normalize('NFKC', str(text or '')).replace('$', '').replace('\\', '')
    return re.sub(r'\s+', ' ', text).strip()


def printed_number(text):
    return re.sub(r'[^\w+<>≤≥.,±%-]', '', fold(text)).replace(',', '').casefold()


def same_value(word, value):
    return printed_number(word) == printed_number(value)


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


def inside(box, region, slack=6):
    return (region[0] - slack <= box[0] and region[1] - slack <= box[1]
            and box[2] <= region[2] + slack and box[3] <= region[3] + slack)


def centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def same_row(a, b, tolerance=.6):
    height = max(a[3] - a[1], b[3] - b[1], 1e-6)
    return abs(centre(a)[1] - centre(b)[1]) <= height * tolerance


def matching(text, region, words):
    return [(word, box) for word, box in words if same_value(word, text) and inside(box, region)]


def locate_cell(subject, value, region, words, *, subjects_to_left=True):
    rows = []
    for subject_word, subject_box in matching(subject, region, words):
        for value_word, value_box in matching(value, region, words):
            if not same_row(subject_box, value_box):
                continue
            if subjects_to_left and value_box[0] < subject_box[2]:
                continue
            rows.append((abs(centre(value_box)[1] - centre(subject_box)[1]), subject_box, value_box))
    if not rows:
        return None
    rows.sort(key=lambda row: row[0])
    return rows[0][1], rows[0][2]


def to_page(box, page_size):
    return [box[0] / page_size[0], box[1] / page_size[1], box[2] / page_size[0], box[3] / page_size[1]]
