import copy
import hashlib
import json
import math
import re
from pathlib import Path


_IGNORED_FIELDS = {"MEASUREMENT_REVIEWED_AT"}
_SET_FIELDS = {"USER_LOCKED_FIELDS", "USER_REMOVED_MEASUREMENTS"}


def _json(value, default):
    if not isinstance(value, str):
        return value if isinstance(value, type(default)) else copy.deepcopy(default)
    try:
        parsed = json.loads(value)
    except ValueError:
        return copy.deepcopy(default)
    return parsed if isinstance(parsed, type(default)) else copy.deepcopy(default)


def comparable_value(field, value):
    if value is None or value == "" or isinstance(value, float) and math.isnan(value):
        return None
    if field in {"MOLBLOCK", "DRAFT_MOLBLOCK"} and isinstance(value, str):
        lines = value.replace("\r\n", "\n").splitlines()
        return (
            "\n".join(line.rstrip() for line in lines[3:]).rstrip()
            if len(lines) > 3
            else value
        )
    parsed = value
    if isinstance(value, str) and field not in {"COMPOUND_ID", "RECORD_ID", "SMILES"}:
        try:
            parsed = (
                json.loads(value) if value.lstrip().startswith(("{", "[")) else value
            )
        except ValueError:
            pass
    if isinstance(parsed, (list, dict)) and not parsed:
        return None
    if field in _SET_FIELDS and isinstance(parsed, list):
        return sorted({json.dumps(item, sort_keys=True) for item in parsed})
    return str(parsed) if isinstance(parsed, (int, float, bool)) else parsed


def record_values(record):
    if record is None or not (
        record.get("BIOACTIVITY_OBSERVATIONS") or record.get("USER_MEASUREMENT_EDITS")
    ):
        return record
    from utils.measurement_evidence import observation_values, user_measurement_edits

    return {**record, **observation_values(record), **user_measurement_edits(record)}


def changes(before, after):
    def indexed(rows):
        return {
            str(row.get("RECORD_ID") or f"legacy:{index}"): row
            for index, row in enumerate(rows)
        }

    old, new = indexed(before), indexed(after)
    result = []
    for key in dict.fromkeys([*old, *new]):
        a, b = record_values(old.get(key)), record_values(new.get(key))
        fields = []
        for field in sorted(
            (set(a or {}) | set(b or {})) - _IGNORED_FIELDS - {"RECORD_ID"}
        ):
            av, bv = (a or {}).get(field), (b or {}).get(field)
            if comparable_value(field, av) != comparable_value(field, bv):
                fields.append({"field": field, "before": av, "after": bv})
        if a is None or b is None or fields:
            result.append(
                {
                    "record_id": key,
                    "compound_id": (b or a or {}).get("COMPOUND_ID", ""),
                    "operation": "add"
                    if a is None
                    else "delete"
                    if b is None
                    else "update",
                    "fields": fields,
                }
            )
    return result


def digest(rows):
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


def column_changes(before, after):
    from utils.measurement_evidence import observation_values, user_measurement_edits

    def survey(rows):
        values, removed = set(), set()
        for row in rows or []:
            record = record_values(row)
            values.update(
                key for key in record
                if "__" not in key and is_measurement_field(key) and comparable_value(key, record[key]) is not None
            )
            values.update(user_measurement_edits(row))
            values.update(observation_values(row))
            removed.update(
                name for name in _json(record.get("USER_REMOVED_MEASUREMENTS"), [])
                if isinstance(name, str)
            )
        return values, removed

    old_values, old_removed = survey(before)
    new_values, new_removed = survey(after)
    old_visible, new_visible = old_values - old_removed, new_values - new_removed
    return {
        "removed": sorted((new_removed - old_removed) | (old_visible - new_visible)),
        "added": sorted((old_removed - new_removed) | (new_visible - old_visible)),
    }


def read_events(directory, current):
    events = []
    for path in sorted(Path(directory).glob("*.json")):
        try:
            item = json.loads(path.read_text())
            if isinstance(item.get("records"), list):
                events.append(item)
        except (OSError, ValueError):
            continue
    for i, event in enumerate(events):
        event.setdefault(
            "after_records",
            events[i + 1]["records"] if i + 1 < len(events) else current,
        )
        if "changes" not in event:
            event["changes"] = changes(event["records"], event["after_records"])
        event.setdefault(
            "actor", {"kind": "unknown", "label": "Legacy edit · author not recorded"}
        )
    return events


def _column_state(row, column):
    observations = _json(row.get("BIOACTIVITY_OBSERVATIONS"), [])
    edits = _json(row.get("USER_MEASUREMENT_EDITS"), {})
    return {
        "keys": {key: value for key, value in row.items() if key == column or key.startswith(f"{column}__")},
        "edited": column in edits,
        "edit": edits.get(column, ""),
        "removed": column in _json(row.get("USER_REMOVED_MEASUREMENTS"), []),
        "observations": [item for item in observations if isinstance(item, dict) and item.get("column") == column],
    }


def _apply_column_state(row, column, state):
    for key in [key for key in row if key == column or key.startswith(f"{column}__")]:
        del row[key]
    row.update(state["keys"])
    edits = _json(row.get("USER_MEASUREMENT_EDITS"), {})
    if state["edited"]:
        edits[column] = state["edit"]
    else:
        edits.pop(column, None)
    if edits:
        row["USER_MEASUREMENT_EDITS"] = json.dumps(edits, ensure_ascii=False)
    else:
        row.pop("USER_MEASUREMENT_EDITS", None)
    removed = _json(row.get("USER_REMOVED_MEASUREMENTS"), [])
    removed = sorted(set(removed) | {column}) if state["removed"] else [name for name in removed if name != column]
    if removed:
        row["USER_REMOVED_MEASUREMENTS"] = json.dumps(removed, ensure_ascii=False)
    else:
        row.pop("USER_REMOVED_MEASUREMENTS", None)
    observations = _json(row.get("BIOACTIVITY_OBSERVATIONS"), [])
    kept = [item for item in observations if not (isinstance(item, dict) and item.get("column") == column)]
    if state["observations"] or len(kept) != len(observations):
        row["BIOACTIVITY_OBSERVATIONS"] = json.dumps(kept + state["observations"], ensure_ascii=False)


def _restore_column(current, target, column):
    def key(row, index):
        return str(row.get("RECORD_ID") or f"legacy:{index}")

    saved = {key(row, index): row for index, row in enumerate(target)}
    states = [_column_state(row, column) for row in target]
    exists = any(state["keys"] or state["edited"] for state in states)
    default = {"keys": {column: ""} if exists else {}, "edited": exists, "edit": "",
               "removed": bool(states) and all(state["removed"] for state in states), "observations": []}
    rows = copy.deepcopy(current)
    for index, row in enumerate(rows):
        prior = saved.get(key(row, index))
        _apply_column_state(row, column, _column_state(prior, column) if prior is not None else default)
    return rows


def _restore_event(current, event, side):
    def key(row, index):
        return str(row.get("RECORD_ID") or f"legacy:{index}")

    def find(rows, record_id):
        return next((i for i, row in enumerate(rows) if key(row, i) == record_id), None)

    snapshot = event["records"] if side == "before" else event["after_records"]
    rows = copy.deepcopy(current)
    for change in event["changes"]:
        record_id = str(change["record_id"])
        index, saved = find(rows, record_id), find(snapshot, record_id)
        returning = change["operation"] == ("delete" if side == "before" else "add")
        leaving = change["operation"] == ("add" if side == "before" else "delete")
        if returning:
            if saved is not None and index is None:
                rows.insert(min(saved, len(rows)), copy.deepcopy(snapshot[saved]))
        elif leaving:
            if index is not None:
                rows.pop(index)
        elif index is not None and saved is not None:
            for item in change["fields"]:
                field = item["field"]
                if field == "RECORD_ID":
                    continue
                if field in snapshot[saved]:
                    rows[index][field] = copy.deepcopy(snapshot[saved][field])
                else:
                    rows[index].pop(field, None)
    for column in event.get("columns", {}).get("removed", []) + event.get("columns", {}).get("added", []):
        rows = _restore_column(rows, snapshot, column)
    return rows


def restore_records(
    current, event, *, scope="version", record_id=None, field=None, column=None, side="before"
):
    if side not in {"before", "after"}:
        raise ValueError("Choose before or after")
    target = copy.deepcopy(
        event["records"] if side == "before" else event["after_records"]
    )
    if scope == "version":
        return target
    if scope == "column":
        if not column:
            raise ValueError("Choose a column")
        return _restore_column(current, target, column)
    if scope == "event":
        return _restore_event(current, event, side)
    if scope not in {"record", "field"} or not record_id:
        raise ValueError("Choose a record")

    def find(rows):
        return next(
            (
                i
                for i, row in enumerate(rows)
                if str(row.get("RECORD_ID") or f"legacy:{i}") == record_id
            ),
            None,
        )

    rows = copy.deepcopy(current)
    index, saved_index = find(rows), find(target)
    if scope == "record":
        if saved_index is None:
            if index is not None:
                rows.pop(index)
        elif index is None:
            rows.insert(min(saved_index, len(rows)), target[saved_index])
        else:
            rows.pop(index)
            rows.insert(min(saved_index, len(rows)), target[saved_index])
        return rows
    if not field or field == "RECORD_ID" or index is None or saved_index is None:
        raise ValueError(
            "This field cannot be restored independently; restore the record instead"
        )
    if field in {"SMILES", "MOLBLOCK", "DRAFT_MOLBLOCK"} or field.startswith("USER_"):
        raise ValueError(
            "Restore the record to keep structure and correction metadata consistent"
        )
    if field in target[saved_index]:
        rows[index][field] = target[saved_index][field]
    else:
        rows[index].pop(field, None)
    edits = rows[index].get("USER_MEASUREMENT_EDITS")
    observation_columns = set()
    for row in (rows[index], target[saved_index]):
        try:
            observations = json.loads(row.get("BIOACTIVITY_OBSERVATIONS") or "[]")
            observation_columns.update(
                item.get("column") for item in observations if isinstance(item, dict)
            )
        except (ValueError, TypeError):
            pass
    import re

    is_measurement = field in observation_columns or not re.fullmatch(
        r"[A-Z][A-Z0-9_]*", field
    )
    if edits or is_measurement:
        try:
            values = json.loads(edits) if isinstance(edits, str) else dict(edits or {})
            if field in values or is_measurement:
                values[field] = rows[index].get(field, "")
                rows[index]["USER_MEASUREMENT_EDITS"] = json.dumps(
                    values, ensure_ascii=False
                )
            if is_measurement and field in target[saved_index]:
                removed = json.loads(
                    rows[index].get("USER_REMOVED_MEASUREMENTS") or "[]"
                )
                if field in removed:
                    rows[index]["USER_REMOVED_MEASUREMENTS"] = json.dumps(
                        [v for v in removed if v != field]
                    )
        except (ValueError, TypeError):
            pass
    return rows

_STRUCTURE_FIELDS = {"SMILES", "MOLBLOCK", "DRAFT_MOLBLOCK", "STRUCTURE_TYPE", "IS_COMPLETE_COMPOUND",
                     "STRUCTURE_RECOVERY_STATUS", "STRUCTURE_REVIEW_SOURCE", "SOURCE", "ID_SOURCE"}
_CORRECTION_MARKERS = {"USER_LOCKED_FIELDS", "USER_MEASUREMENT_EDITS", "USER_REMOVED_MEASUREMENTS",
                       "MEASUREMENT_REVIEW_SOURCE", "MEASUREMENT_REVIEWED_AT", "MEASUREMENT_LINK_STATUS",
                       "RESULT_ONLY"}
_IDENTIFIER = re.compile(r"[A-Z][A-Z0-9_]*")


_NON_MEASUREMENT_LABELS = {"source_pages", "group_id", "page_num", "Segment", "Structure", "RECORD_ID"}


def is_measurement_field(field: object) -> bool:
    name = str(field or "").split("__", 1)[0]
    return bool(name) and name not in _NON_MEASUREMENT_LABELS and not _IDENTIFIER.fullmatch(name)


def correction_kinds(change: dict) -> set[str]:
    fields = [item.get("field") for item in change.get("fields") or []]
    kinds = set()
    if change.get("operation") in {"add", "delete"}:
        kinds.add("record")
    if any(field in _STRUCTURE_FIELDS for field in fields):
        kinds.add("structure")
    if "COMPOUND_ID" in fields:
        kinds.add("identifier")
    if any(is_measurement_field(field) for field in fields):
        kinds.add("measurement")
    return kinds


def document_accuracy(events: list[dict], current: list[dict]) -> dict:
    first = events[0]["records"] if events else current
    corrected = {"structure": set(), "identifier": set(), "measurement": set()}
    added, removed = set(), set()
    for event in events:
        if event.get("reason") not in {"user_edit", None}:
            continue
        for change in event.get("changes") or []:
            record_id = str(change.get("record_id"))
            kinds = correction_kinds(change)
            for kind in kinds & set(corrected):
                corrected[kind].add(record_id)
            if change.get("operation") == "add":
                added.add(record_id)
            elif change.get("operation") == "delete":
                removed.add(record_id)

    def key(index, row):
        return str(row.get("RECORD_ID") or index)

    records = [(key(index, row), row) for index, row in enumerate(first) if isinstance(row, dict)]
    structures = {k for k, row in records
                  if str(row.get("SMILES") or "").strip() or str(row.get("MOLBLOCK") or "").strip()
                  or str(row.get("DRAFT_MOLBLOCK") or "").strip()} - removed
    drafts = {k for k, row in records
              if not str(row.get("SMILES") or "").strip() and str(row.get("DRAFT_MOLBLOCK") or "").strip()} - removed
    identifiers = {k for k, row in records if str(row.get("COMPOUND_ID") or "").strip()} - removed
    measurements = {(k, str(column).split("__", 1)[0]) for k, row in records for column, value in row.items()
                    if is_measurement_field(column) and "__" not in str(column) and str(value or "").strip()}
    touched = set()
    for event in events:
        for change in event.get("changes") or []:
            for item in change.get("fields") or []:
                if is_measurement_field(item.get("field")):
                    touched.add((str(change.get("record_id")), str(item["field"]).split("__", 1)[0]))

    def rate(wrong, population):
        population = population | added
        wrong = wrong & population | added | removed
        return {"total": len(population), "corrected": len(wrong),
                "accuracy": round(1 - len(wrong) / len(population), 4) if population else None}

    return {
        "records": len(records) - len(removed) + len(added - removed),
        "structure": {**rate(corrected["structure"], structures), "drafts": len(drafts),
                      "resolved": len(structures - drafts)},
        "identifier": rate(corrected["identifier"], identifiers),
        "measurement": rate(touched, measurements),
        "false_positives": len(removed),
        "false_negatives": len(added - removed),
    }
