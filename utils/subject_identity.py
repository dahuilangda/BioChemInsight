from __future__ import annotations

import re
import uuid
from collections import defaultdict


SUBJECT = "SUBJECT_ID"


def _key(value) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def _label(row: dict) -> str:
    return _key(row.get("USER_ORIGINAL_SAMPLE_ID") or row.get("COMPOUND_ID"))


def has_subject(row: dict) -> bool:
    return bool(str(row.get(SUBJECT) or "").strip())


def new_subject() -> str:
    return uuid.uuid4().hex


def assign_subjects(structures: list[dict], assays: list[dict]) -> bool:
    changed = False
    owners: dict[str, list[str]] = defaultdict(list)
    for row in structures:
        if not has_subject(row):
            row[SUBJECT] = new_subject()
            changed = True
        if _label(row):
            owners[_label(row)].append(row[SUBJECT])
    for row in assays:
        if has_subject(row):
            continue
        candidates = owners.get(_label(row), [])
        row[SUBJECT] = candidates[0] if len(candidates) == 1 else new_subject()
        changed = True
    return changed


def rename_subject(rows: list[dict], subject: str, compound_id: str) -> int:
    count = 0
    for row in rows:
        if row.get(SUBJECT) == subject and str(row.get("COMPOUND_ID") or "") != compound_id:
            row["COMPOUND_ID"] = compound_id
            count += 1
    return count
