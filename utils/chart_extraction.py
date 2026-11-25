"""Vision reading of figure-only assay data.

When detected assay pages yield no text records and their OCR markdown
embeds chart crops (<img src="imgs/...">), each crop is read once by the
visual model under a strict contract: only visibly printed values, no
curve interpolation, and every series is assigned to one of the
candidate endpoints extracted from text. Records carry chart
provenance; anything unreadable lands in chart_extraction_gaps.json
instead of being dropped.
"""
from __future__ import annotations

import glob
import json
import os
import re
from typing import Any

from utils.model_harness import (ModelHarnessError,

    ModelContractError,
    ModelEvidenceError,
    ModelTimeoutError,
    require_json_object,
)

TASK = "read_assay_chart"

_IMG_RE = re.compile(r'''src=["']?(imgs/[^"'\s>]+)''', re.IGNORECASE)
_BOX_IN_NAME = re.compile(r"box_(\d+)_(\d+)_(\d+)_(\d+)")


def chart_image_refs(page_content: str) -> list[str]:
    refs = []
    for ref in _IMG_RE.findall(str(page_content or "")):
        ref = ref.rstrip("/")
        name = os.path.basename(ref)
        if name and ref not in refs:
            refs.append(ref)
    return refs


def embedded_box(ref: str) -> tuple[int, int, int, int] | None:
    """Pixel box of an embedded image, as the OCR service printed it in the
    image name; None when the name carries none."""
    match = _BOX_IN_NAME.search(os.path.basename(str(ref or "")))
    return tuple(int(value) for value in match.groups()) if match else None


def detected_structure_boxes(output_dir: str) -> dict[int, list[tuple[int, int, int, int]]]:
    """Structure boxes the detector found on each page, filtered ones
    included. They share the page raster with the OCR image names."""
    boxes: dict[int, list[tuple[int, int, int, int]]] = {}
    for path in sorted(glob.glob(os.path.join(output_dir, "structures_group_*", "segment", "highlight_*.json"))):
        match = re.fullmatch(r"highlight_(\d+)_\d+\.json", os.path.basename(path))
        if not match:
            continue
        try:
            with open(path, encoding="utf-8") as handle:
                box = json.load(handle).get("box")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(box, list) and len(box) == 4:
            boxes.setdefault(int(match.group(1)), []).append(tuple(int(value) for value in box))
    return boxes


def is_structure_drawing(box, structure_boxes) -> bool:
    """True when detected structures cover most of the box: one structure
    of about its size, or a group of them filling it together."""
    if not box or not structure_boxes:
        return False
    x0, y0, x1, y1 = box
    area = max(1, (x1 - x0) * (y1 - y0))
    for sx0, sy0, sx1, sy1 in structure_boxes:
        structure_area = max(1, (sx1 - sx0) * (sy1 - sy0))
        if _overlap(box, (sx0, sy0, sx1, sy1)) / area >= 0.5 and 0.5 <= structure_area / area <= 2:
            return True
    covered = sum(_overlap(box, structure) for structure in structure_boxes)
    return covered / area >= 0.5


def _overlap(a, b) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return width * height if width > 0 and height > 0 else 0.0


def build_chart_schema(endpoint_candidates: list[str]) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["status", "chart_type", "y_axis", "series", "confidence", "reason"],
        "properties": {
            "status": {"type": "string", "enum": ["completed", "insufficient_evidence"]},
            "chart_type": {"type": "string", "enum": ["bar", "line", "curve", "scatter", "other"]},
            "y_axis": {
                "type": "object",
                "additionalProperties": False,
                "required": ["label", "unit"],
                "properties": {
                    "label": {"type": "string"},
                    "unit": {"type": "string"},
                },
            },
            "series": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["label", "endpoint", "points"],
                    "properties": {
                        "label": {"type": "string", "minLength": 1},
                        "endpoint": {
                            "type": "string",
                            "enum": ["", *endpoint_candidates],
                        },
                        "points": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["x", "y"],
                                "properties": {
                                    "x": {"type": "string"},
                                    "y": {"type": "string"},
                                },
                            },
                        },
                    },
                },
            },
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            "reason": {"type": "string"},
        },
    }
    return schema


def _build_prompt(assay_names: list[str]) -> str:
    candidates = "\n".join(f"- {name}" for name in assay_names)
    return (
        "Read the assay data chart. Transcribe ONLY values that are visibly "
        "printed in the image: axis tick labels, data labels, and legend "
        "entries. Do not interpolate, estimate, or read positions off the "
        "plot area. Series labels must be copied verbatim.\n\n"
        "Assign each series to exactly one of these detected endpoints (or "
        "the empty string when none matches):\n"
        f"{candidates}\n\n"
        "Return JSON: {status: completed|insufficient_evidence, chart_type: "
        "bar|line|curve|scatter|other, y_axis: {label, unit}, series: "
        "[{label, endpoint, points: [{x, y}]}], confidence: high|medium|low, "
        "reason}. If no printed numeric values exist, return status "
        "insufficient_evidence with the reason."
    )


def _make_parser(endpoint_candidates: list[str]):
    def parse(response_text: str) -> dict[str, Any]:
        payload = require_json_object(response_text, TASK, allow_wrapped=True)
        if payload.get("status") == "insufficient_evidence":
            reason = str(payload.get("reason") or "").strip()
            raise ModelEvidenceError(f"{TASK}: {reason or 'no printed values'}")
        if payload.get("status") != "completed":
            raise ModelContractError(f"{TASK} status must be completed or insufficient_evidence")
        series = payload.get("series")
        if not isinstance(series, list):
            raise ModelContractError(f"{TASK} series must be a list")
        for entry in series:
            if not isinstance(entry, dict) or not str(entry.get("label") or "").strip():
                raise ModelContractError(f"{TASK} series entries need a label")
            if entry.get("endpoint") not in {"", *endpoint_candidates}:
                raise ModelContractError(
                    f"{TASK} series endpoint must be one of the candidates or empty")
            points = entry.get("points")
            if not isinstance(points, list):
                raise ModelContractError(f"{TASK} series points must be a list")
            for point in points:
                if not isinstance(point, dict) or not str(point.get("y") or "").strip():
                    raise ModelContractError(f"{TASK} every point needs a printed y value")
        return payload

    return parse


def extract_charts_for_assays(
    assay_names: list[str],
    page_contents: dict[int | str, str],
    output_dir: str,
    audit_path: str | None = None,
    retries: int = 2,
    structure_boxes: dict[int, list[tuple[int, int, int, int]]] | None = None,
) -> tuple[dict[str, dict[str, dict[str, str]]], list[dict[str, str]]]:
    """Read each chart crop once. An embedded image that sits where a
    structure was detected is a structure drawing and is not read. Returns
    ({assay: {label: record}}, gaps)."""
    from utils.llm_utils import run_vision_json_task

    per_assay: dict[str, dict[str, dict[str, str]]] = {}
    gaps: list[dict[str, str]] = []
    parser = _make_parser(list(assay_names))
    schema = build_chart_schema(list(assay_names))
    imgs_root = os.path.join(output_dir, "imgs")
    seen: set[str] = set()
    numeric_pages = sorted(
        (int(value) for value in page_contents if str(value).isdecimal()))
    for page in numeric_pages:
        text = page_contents.get(str(page))
        text = page_contents.get(page) if text is None else text
        for ref in chart_image_refs(text or ""):
            if ref in seen:
                continue
            seen.add(ref)
            if is_structure_drawing(embedded_box(ref), (structure_boxes or {}).get(page)):
                gaps.append({"page": str(page), "image": ref, "reason": "structure drawing, not a chart"})
                continue
            image_path = os.path.join(output_dir, ref)
            if not os.path.isfile(image_path):
                gaps.append({
                    "page": str(page), "image": ref,
                    "reason": "referenced in OCR markdown but not written to imgs/",
                })
                continue
            try:
                payload = run_vision_json_task(
                    task_name=TASK,
                    image_file=image_path,
                    prompt=_build_prompt(assay_names),
                    parser=parser,
                    response_schema=schema,
                    retry=retries,
                    audit_path=audit_path,
                    metadata={"page": int(page), "image": ref},
                )
            except ModelHarnessError as exc:
                gaps.append({
                    "page": str(page), "image": ref, "reason": str(exc)[:300],
                })
                continue
            chart_out = _records_from_chart(
                assay_names, int(page), ref, payload)
            for series in chart_out.pop("__unmatched__", {}).values():
                gaps.append({
                    "page": str(page), "image": ref,
                    "reason": "series endpoints match no detected assay: "
                              + str(series.get("target", ""))[:150],
                })
            for assay_name, records in chart_out.items():
                per_assay.setdefault(assay_name, {}).update(records)
    return per_assay, gaps


def _records_from_chart(
    assay_names: list[str],
    page: int,
    ref: str,
    payload: dict[str, Any],
) -> dict[str, dict[str, dict[str, str]]]:
    y_axis = payload.get("y_axis") or {}
    chart_endpoint = str(y_axis.get("label") or "").strip()
    unit = str(y_axis.get("unit") or "").strip()
    confidence = str(payload.get("confidence") or "low").strip()
    chart_type = str(payload.get("chart_type") or "other").strip()
    description = f"chart ({chart_type}) on page {page}: {os.path.basename(ref)}"
    out: dict[str, dict[str, dict[str, str]]] = {}
    unmatched = []
    for entry in payload.get("series") or []:
        label = str(entry.get("label") or "").strip()
        endpoint = str(entry.get("endpoint") or "").strip()
        if not label or endpoint not in assay_names:
            if label:
                unmatched.append(f"{label} ({endpoint or 'unassigned'})")
            continue
        values = []
        for point in entry.get("points") or []:
            x = str(point.get("x") or "").strip()
            y = str(point.get("y") or "").strip()
            if y:
                values.append(f"{x}={y}" if x else y)
        if not values:
            continue
        out.setdefault(endpoint, {})[label] = {
            "endpoint": endpoint,
            "target": label,
            "source_kind": "chart",
            "value": "; ".join(values),
            "unit": unit,
            "method": endpoint,
            "description": description,
            "confidence": confidence,
            "reason": "transcribed from printed chart values",
            "assay_match": {},
        }
    if unmatched and not out:
        out["__unmatched__"] = {"__series__": {
            "endpoint": "",
            "target": ", ".join(unmatched)[:200],
            "source_kind": "chart",
            "value": "",
            "unit": unit,
            "method": "",
            "description": description,
            "confidence": confidence,
            "reason": "chart read but series endpoints match no detected assay",
            "assay_match": {},
        }}
    return out


def append_chart_gaps(output_dir: str, gaps: list[dict[str, str]]) -> str:
    import fcntl

    path = os.path.join(output_dir, "chart_extraction_gaps.json")
    lock_path = path + ".lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        merged: list[dict[str, str]] = []
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    existing = json.load(handle)
                if isinstance(existing, list):
                    merged = existing
            except (OSError, ValueError):
                merged = []
        known = {(g.get("page"), g.get("image"), g.get("reason")) for g in merged}
        for gap in gaps:
            key = (gap.get("page"), gap.get("image"), gap.get("reason"))
            if key not in known:
                merged.append(gap)
                known.add(key)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(merged, handle, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    return path


def load_assay_snapshot_pages(output_dir: str, page_list: list[int]) -> dict[int, str]:
    snapshot = os.path.join(output_dir, "assay_page_contents.json")
    if not os.path.isfile(snapshot):
        return {}
    try:
        with open(snapshot, "r", encoding="utf-8") as handle:
            pages = json.load(handle)
    except (OSError, ValueError):
        return {}
    if not isinstance(pages, dict):
        return {}
    wanted = {int(page) for page in page_list}
    return {
        int(page): str(text or "")
        for page, text in pages.items()
        if str(page).isdecimal() and int(page) in wanted
    }
