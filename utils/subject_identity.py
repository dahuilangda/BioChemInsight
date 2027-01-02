from __future__ import annotations

import re
import uuid
from collections import defaultdict


SUBJECT = "SUBJECT_ID"
INTERNAL_STRUCTURE_COLUMNS = frozenset({
    "CANDIDATE_SOURCE",
    "FRAGMENT_SMILES",
    "MOLNEXTR_EXPECTED_STRUCTURE_TYPE",
    "MOLNEXTR_EXPERT_WEIGHTS",
    "MOLNEXTR_ROUTED_EXPERT",
    "MOLNEXTR_ROUTING_CONFIDENCE",
    "MOLNEXTR_ROUTING_FORCED_COMPLETE",
    "MOLNEXTR_ROUTING_FORCED_DEFAULT",
    "MOLNEXTR_ROUTING_REQUIRED_THRESHOLD",
    "MOLNEXTR_ROUTING_STRATEGY",
    "MOLNEXTR_CONFIDENCE",
    "STRUCTURE_POSE_CLEANUP",
    "REJECTED_ORIG_SMILES",
    "REJECTED_ORIG_MOLBLOCK",
    "MOLNEXTR_RAW_MOLBLOCK",
})


def without_internal_columns(record: dict) -> dict:
    return {key: value for key, value in record.items() if key not in INTERNAL_STRUCTURE_COLUMNS}


def _key(value) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def _label(row: dict) -> str:
    return _key(row.get("USER_ORIGINAL_SAMPLE_ID") or row.get("COMPOUND_ID"))


def has_subject(row: dict) -> bool:
    return bool(str(row.get(SUBJECT) or "").strip())


def new_subject() -> str:
    return uuid.uuid4().hex


def _place(box) -> tuple | None:
    box = box if isinstance(box, dict) else {}
    if box.get("page") is None or len(box.get("box") or []) != 4:
        return None
    return (str(box.get("page")), tuple(box["box"]))


def _placed_at(row: dict) -> tuple | None:
    import json

    places = []
    match = row.get("assay_match") or {}
    if isinstance(match, dict) and _place(match.get("visual_structure_box")):
        places.append(_place(match.get("visual_structure_box")))
    for key, value in row.items():
        if isinstance(value, str) and key.endswith("__structure_box"):
            try:
                if place := _place(json.loads(value)):
                    places.append(place)
            except ValueError:
                continue
    return places[0] if places and len(set(places)) == 1 else None


def assign_subjects(structures: list[dict], assays: list[dict], base_dir=None) -> bool:
    from utils.compound_id_utils import resolve_compound_id_with_trace
    from utils.measurement_evidence import page_box

    changed = False
    owners: dict[str, list[str]] = defaultdict(list)
    for row in structures:
        if not has_subject(row):
            row[SUBJECT] = new_subject()
            changed = True
        if _label(row):
            owners[_label(row)].append(row[SUBJECT])
    official = [str(row.get("COMPOUND_ID") or "") for row in structures if _label(row)]

    def canonical(label):
        trace = resolve_compound_id_with_trace(label, official)
        return _key(trace["canonical"] if trace["source"] != "unresolved" else label)

    places: dict[tuple, list[str]] = defaultdict(list)
    placed = [_placed_at(row) for row in assays]
    pages = {place[0] for place in placed if place}
    for row in structures:
        page = str(row.get("PAGE_NUM") or "")
        if page in pages and (box := page_box(row, base_dir)):
            places[(page, tuple(box))].append(row[SUBJECT])
    bound = {row[SUBJECT] for row in structures}
    for row, place in zip(assays, placed):
        candidates = places.get(place, []) if place else owners.get(canonical(_label(row)), [])
        if row.get(SUBJECT) not in bound and len(candidates) == 1:
            row[SUBJECT] = candidates[0]
            changed = True
        elif not has_subject(row):
            row[SUBJECT] = new_subject()
            changed = True
    sequences: dict[str, list[str]] = defaultdict(list)
    for row in structures:
        if row.get('STRUCTURE_TYPE') == 'sequence_only' and _label(row):
            sequences[_label(row)].append(row[SUBJECT])
    for row in structures:
        if row.get('STRUCTURE_TYPE') == 'sequence_only' or not _label(row) or len(sequences.get(_label(row), [])) != 1:
            continue
        subject = sequences[_label(row)][0]
        if row[SUBJECT] != subject and not any(row[SUBJECT] == other for group in sequences.values() for other in group):
            row[SUBJECT] = subject
            changed = True
    return changed


def rename_subject(rows: list[dict], subject: str, compound_id: str) -> int:
    count = 0
    for row in rows:
        if row.get(SUBJECT) == subject and str(row.get("COMPOUND_ID") or "") != compound_id:
            row["COMPOUND_ID"] = compound_id
            count += 1
    return count
