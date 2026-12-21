import csv
import json
import re
from collections import defaultdict


def sequence_notation(codes, source):
    text = (source or "").strip()
    if codes:
        return codes
    if re.match(r"^table\s+\S+.*?\brow\b", text, re.I):
        text = text.partition(":")[2].strip()
    if re.search(r"\b(?:independently selected|integer from|wherein)\b", text, re.I):
        return ""
    if re.match(r"^SEQ\s*ID\b", text, re.I):
        return ""
    return text


def restore_sequences(records, directory):
    index = directory / "sequence_cells.json"
    if index.is_file():
        pages = json.loads(index.read_text(encoding="utf-8"))
        for row in records:
            ref = str(row.get("SEQUENCE_REF") or "")
            if ref and not row.get("SEQUENCE_REGIONS"):
                row["SEQUENCE_REGIONS"] = json.dumps({
                    page: cells[ref] for page, cells in pages.items() if cells.get(ref)
                }, separators=(",", ":"))
    path = directory / "sequences.csv"
    if not path.is_file():
        return
    entries = defaultdict(set)
    readings = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            key = (item.get("PAGE_NUM"), item.get("SEQ_ID"), item.get("SOURCE_NOTATION") or item.get("SEQUENCE"))
            if key[1] and item.get("SEQUENCE"):
                readings[key[1]].add(item["SEQUENCE"])
            entries[key].add((item.get("SEQUENCE"), item.get("CYCLIC")))
    for row in records:
        if row.get("STRUCTURE_TYPE") != "sequence_only" or row.get("SEQUENCE_REVIEW_SOURCE"):
            continue
        source = row.get("SEQUENCE_TEXT")
        key = (str(row.get("PAGE_NUM")), str(row.get("SEQUENCE_REF") or ""), source)
        if len(entries.get(key, ())) != 1:
            continue
        codes, cyclic = next(iter(entries[key]))
        notation = sequence_notation(codes, source)
        row["SEQUENCE_CYCLIC"] = cyclic
        if notation != source:
            row["SEQUENCE_SOURCE_TEXT"] = source
            row["SEQUENCE_TEXT"] = notation
        if len(readings.get(key[1], ())) > 1:
            row["SEQUENCE_STATUS"] = "source_conflict"
            row["SEQUENCE_SMILES"] = ""
        if not notation:
            row["SEQUENCE_STATUS"] = "unresolved"


def restore_measurement_cells(records, directory):
    index = directory / "assay_cells.json"
    if index.is_file():
        cells = json.loads(index.read_text(encoding="utf-8"))
        for row in records:
            for column, cell in cells.get(row.get("COMPOUND_ID"), {}).items():
                field = f"{column}__source_cell"
                page = f"{column}__source_page"
                if row.get(column) and not row.get(field) and str(row.get(page) or cell["page"]) == str(cell["page"]):
                    row[page] = str(cell["page"])
                    row[field] = json.dumps(cell, separators=(",", ":"))
