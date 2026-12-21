import csv
import html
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


def restore_measurement_pages(records, directory):
    path = directory / "assay_page_contents.json"
    if not path.is_file():
        return
    try:
        pages = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(pages, dict):
        return
    locations = defaultdict(set)
    for page, content in pages.items():
        if not page.isdecimal() or not isinstance(content, str):
            continue
        for cell in re.findall(r"<td\b[^>]*>(.*?)</td>", content, re.I | re.S):
            value = html.unescape(re.sub(r"<[^>]+>", "", cell)).strip()
            if re.fullmatch(r"[<>≤≥~]?[-+]?\d+\.\d+", value):
                locations[value].add(page)
    for row in records:
        for column, value in list(row.items()):
            field = f"{column}__source_page"
            if "__" in column or column == "COMPOUND_ID" or row.get(field):
                continue
            matches = locations.get(str(value), ())
            if len(matches) == 1:
                row[field] = next(iter(matches))
