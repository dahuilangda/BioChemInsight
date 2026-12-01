from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence

import fitz

from utils.compound_id_utils import COMPOUND_ID_PREFIXES

Box = tuple[float, float, float, float]
_PREFIXES = '|'.join(re.escape(prefix) for prefix in COMPOUND_ID_PREFIXES)
_INCOMPLETE = re.compile(rf'(?:{_PREFIXES})(?:\s+(?:no\.?|number))?[\s.:#]*', re.I)
_NUMBERED_LABEL = re.compile(
    rf'(?:{_PREFIXES})\s*(?:no\.?\s*|number\s*)?[:#]?\s*'
    r'(?:[A-Z]?\d+[A-Z]?|[IVXLCDM]+)(?:[-–][A-Z0-9]+)*',
    re.I,
)


def complete_compound_label(value: object) -> bool:
    text = str(value or '').strip()
    return bool(
        text and text.casefold() not in {'none', 'null', 'nan', 'unknown', 'n/a', 'na'}
        and not _INCOMPLETE.fullmatch(text)
    )


def _distance(label: Box, structure: Box) -> float | None:
    lx0, ly0, lx1, ly1 = label
    x0, y0, x1, y1 = structure
    width, height = x1 - x0, y1 - y0
    center_y = (ly0 + ly1) / 2
    center_x = (lx0 + lx1) / 2
    horizontal_gap = max(x0 - lx1, lx0 - x1, 0)
    vertical_gap = max(y0 - ly1, ly0 - y1, 0)
    if horizontal_gap and horizontal_gap <= .65 * width and y0 - .25 * height <= center_y <= y1:
        return horizontal_gap / width + abs(center_y - y0) / height
    if vertical_gap and vertical_gap <= .35 * height and x0 <= center_x <= x1:
        return vertical_gap / height + abs(center_x - (x0 + x1) / 2) / width
    return None


def resolve_compound_labels(page: fitz.Page, boxes: Sequence[Box]) -> dict[int, dict]:
    assignments = defaultdict(list)
    for block in page.get_text('dict', flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)['blocks']:
        for line in block.get('lines', ()):
            label = ' '.join(' '.join(span['text'] for span in line['spans']).split())
            if not _NUMBERED_LABEL.fullmatch(label):
                continue
            bounds = tuple(fitz.Rect(line['bbox']) * page.rotation_matrix)
            candidates = sorted(
                (distance, index) for index, box in enumerate(boxes)
                if (distance := _distance(bounds, box)) is not None
            )
            if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .15):
                continue
            distance, index = candidates[0]
            assignments[index].append((distance, {'label': label, 'bbox': list(bounds)}))
    resolved = {}
    for index, evidence in assignments.items():
        evidence.sort(key=lambda candidate: candidate[0])
        if len(evidence) == 1 or evidence[1][0] - evidence[0][0] >= .15:
            resolved[index] = evidence[0][1]
    return resolved
