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
    path = directory / "sequences.csv"
    if not path.is_file():
        return
    regions = defaultdict(set)
    entries = defaultdict(set)
    readings = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            key = (item.get("PAGE_NUM"), item.get("SEQ_ID"), item.get("SOURCE_NOTATION") or item.get("SEQUENCE"))
            if key[1] and item.get("SEQUENCE"):
                readings[key[1]].add(item["SEQUENCE"])
            if key[1]:
                regions[key[:2]].add(item.get("SEQUENCE_REGIONS") or "{}")
            entries[key].add((item.get("SEQUENCE"), item.get("CYCLIC")))
    for row in records:
        if row.get("STRUCTURE_TYPE") != "sequence_only" or row.get("SEQUENCE_REVIEW_SOURCE"):
            continue
        source = row.get("SEQUENCE_TEXT")
        key = (str(row.get("PAGE_NUM")), str(row.get("SEQUENCE_REF") or ""), source)
        addresses = regions.get(key[:2], ())
        if len(addresses) == 1 and row.get("SEQUENCE_REGIONS") in (None, "", "{}"):
            raw = next(iter(addresses))
            try:
                mapped = json.loads(raw)
            except ValueError:
                mapped = None
            if isinstance(mapped, dict) and mapped:
                row["SEQUENCE_REGIONS"] = raw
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
