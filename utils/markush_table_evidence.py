from __future__ import annotations

import re
import tempfile
from pathlib import Path

from utils.markush_text_substituent import normalize_variable_position

_ID_HEADERS = {"id", "compound", "example", "entry", "no", "number"}
_VARIABLE_TOKEN = re.compile(r"[RXYZ][A-Za-z0-9₀-₉′']{0,2}[.,]?$", re.IGNORECASE)


def _header_label(value: str) -> str:
    return normalize_variable_position(re.sub(r"[\s_{}–—-]", "", value).strip(".,:"))


def _center(word: tuple) -> tuple[float, float]:
    return (word[0] + word[2]) / 2, (word[1] + word[3]) / 2


def _words_at_header(words: list[tuple], header: tuple, variables: set[str]) -> list[tuple]:
    height = header[3] - header[1]
    _, y = _center(header)
    columns = []
    for word in sorted(words, key=lambda item: item[0]):
        x, middle = _center(word)
        if x <= header[2] or abs(middle - y) > height * 0.55:
            continue
        token = word[4].strip("-—– ")
        if _header_label(token) not in variables and not _VARIABLE_TOKEN.fullmatch(token):
            continue
        if not columns or x - _center(columns[-1])[0] > height:
            columns.append(word)
    return columns


def _read_headers(page, header: tuple, anchors: list[tuple], variables: set[str], audit_path):
    import fitz
    from PIL import Image, ImageDraw
    from utils.llm_utils import run_vision_json_task
    from utils.model_harness import ModelContractError, require_json_object

    height = header[3] - header[1]
    positions = [_center(anchor)[0] for anchor in anchors]
    panels = []
    for index, (anchor, position) in enumerate(zip(anchors, positions)):
        left = (positions[index - 1] + position) / 2 if index else header[2]
        right = (positions[index + 1] + position) / 2 if index + 1 < len(positions) else page.rect.x1
        rect = fitz.Rect(max(left, anchor[0] - height * 0.65), min(header[1], anchor[1]) - 1,
                         min(right, anchor[2] + height * 0.7), max(header[3], anchor[3]) + 1)
        pix = page.get_pixmap(matrix=fitz.Matrix(6, 6), clip=rect, alpha=False)
        panels.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    width = max(panel.width for panel in panels) + 20
    panel_height = max(panel.height for panel in panels) + 30
    sheet = Image.new("RGB", (width * len(panels), panel_height), "white")
    draw = ImageDraw.Draw(sheet)
    for index, panel in enumerate(panels):
        offset = index * width
        draw.text((offset + 5, 4), str(index + 1), fill="black")
        sheet.paste(panel, (offset + (width - panel.width) // 2, 23))

    def parse(answer: str) -> list[str]:
        payload = require_json_object(answer, "read_markush_table_headers")
        labels = payload.get("labels")
        if not isinstance(labels, list) or len(labels) != len(anchors):
            raise ModelContractError("Return one label per numbered header crop")
        normalized = [_header_label(label) if isinstance(label, str) else "" for label in labels]
        if set(normalized) != variables:
            raise ModelContractError("The printed header labels do not account for the scaffold variables")
        return normalized

    with tempfile.TemporaryDirectory(prefix="markush_headers_") as folder:
        image = Path(folder) / "headers.png"
        sheet.save(image)
        return run_vision_json_task(
            task_name="read_markush_table_headers",
            image_file=str(image),
            prompt=(
                "Read the variable label printed in each numbered table header crop. "
                "Read the subscript in each image independently. Keep the numbered order. "
                f"The scaffold variables are {', '.join(sorted(variables))}. "
                "Use those exact spellings where visible. Return one JSON object with labels "
                "as a list of strings and use null if a label is unreadable."
            ),
            parser=parse,
            audit_path=audit_path,
            metadata={"source_page": page.number + 1},
            context={"variables": sorted(variables)},
        )


def read_row_assignment(page, words: list[tuple], box: list[float], compound_id: str,
                        variables: set[str], cache: dict, audit_path=None) -> dict | None:
    if len(variables) < 2:
        return None
    left, top, right, bottom = box
    headers = [
        word for word in words if word[4].casefold().rstrip(".:") in _ID_HEADERS
        and word[2] < left and word[3] < top
    ]
    match = None
    for header in sorted(headers, key=lambda word: word[3], reverse=True):
        id_x, _ = _center(header)
        height = header[3] - header[1]
        row_ids = [
            word for word in words
            if word[2] < left and top <= _center(word)[1] <= bottom
            and abs(_center(word)[0] - id_x) <= height * 0.65
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", word[4])
        ]
        if len(row_ids) != 1:
            continue
        anchors = _words_at_header(words, header, variables)
        if len(anchors) != len(variables):
            continue
        positions = [_center(anchor)[0] for anchor in anchors]
        inside = [index for index, position in enumerate(positions) if left <= position <= right]
        if len(inside) != 1:
            continue
        row_id = row_ids[0]
        if row_id[4].casefold() != compound_id.casefold():
            raise ValueError("Printed table row does not match the fragment identifier")
        match = (row_id, _center(row_id)[1], header, anchors, positions, inside[0])
        break
    if match is None:
        return None
    row_id, row_y, header, anchors, positions, nearest = match
    key = (page.number, header[:4], tuple(sorted(variables)))
    if key not in cache:
        exact = [_header_label(anchor[4]) for anchor in anchors]
        cache[key] = exact if set(exact) == variables else _read_headers(page, header, anchors, variables, audit_path)
    labels = cache[key]
    from utils.source_geometry import source_box

    assigned = {}
    boxes = {}
    row_height = row_id[3] - row_id[1]
    for index, position in enumerate(positions):
        if index == nearest:
            continue
        words_in_cell = [
            word for word in words
            if abs(_center(word)[0] - position) <= row_height
            and abs(_center(word)[1] - row_y) <= row_height * 0.4
        ]
        if len(words_in_cell) == 1 and re.search(r"[A-Za-z]", words_in_cell[0][4]):
            word = words_in_cell[0]
            assigned[labels[index]] = word[4]
            if getattr(page, "rect", None):
                boxes[labels[index]] = source_box(word[:4], page.rect.width, page.rect.height)
    return {"variable": labels[nearest], "text_assignments": assigned, **({"source_boxes": boxes} if boxes else {}),
            "header_order": labels, "source_page": page.number + 1}
