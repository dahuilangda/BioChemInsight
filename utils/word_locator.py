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


def locate_printed(phrase, value, words):
    pieces = phrase.split()
    wanted = printed_number(value)
    positions = [index for index, piece in enumerate(pieces) if printed_number(piece) == wanted]
    if not wanted or len(positions) != 1:
        return None
    at = positions[0]
    runs = []
    for offset in range(len(words) - len(pieces) + 1):
        window = [printed_number(word) for word, _ in words[offset:offset + len(pieces)]]
        if all(window[index] == printed_number(pieces[index]) for index in range(len(pieces)) if index != at):
            runs.append((sum(window[index] == printed_number(pieces[index]) for index in range(len(pieces))), offset))
    if not runs:
        return None
    best = max(score for score, _ in runs)
    winners = [offset for score, offset in runs if score == best]
    if len(winners) != 1:
        return None
    boxes = [box for _, box in words[winners[0]:winners[0] + len(pieces)]]
    return {'value': words[winners[0] + at][1],
            'phrase': [min(box[0] for box in boxes), min(box[1] for box in boxes), max(box[2] for box in boxes), max(box[3] for box in boxes)]}


def to_page(box, page_size):
    return [box[0] / page_size[0], box[1] / page_size[1], box[2] / page_size[0], box[3] / page_size[1]]
