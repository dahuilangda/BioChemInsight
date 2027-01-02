from collections import defaultdict


def compact_notation(notation) -> str:
    return "".join(str(notation or "").split())


def sequence_listing_coverage(page_entities):
    declared_totals = sorted({
        page["sequence_listing_total"] for page in page_entities if page.get("sequence_listing_total")
    })
    observed_ids = {
        entry["seq_id"].strip().casefold()
        for page in page_entities for entry in page.get("sequences", ())
        if entry.get("in_sequence_listing") and entry["seq_id"].strip()
        and (entry["sequence_one_letter"] or entry["sequence_text"])
    }
    return {
        "declared_totals": declared_totals,
        "observed_ids": len(observed_ids),
        "count_mismatch": bool(declared_totals and declared_totals != [len(observed_ids)]),
    }


def _residue_letters(notation) -> str:
    return "".join(letter for letter in str(notation or "") if "A" <= letter <= "Z")


def matches_printed(entry, printed) -> bool:
    text = compact_notation(entry.get("sequence_text"))
    codes = compact_notation(entry.get("sequence_one_letter"))
    if text:
        return text == printed
    return codes == printed or bool(codes) and codes in _residue_letters(printed)


def _page_readings(page):
    cells = defaultdict(set)
    for entry in page.get("sequence_entries", ()):
        address = entry.get("source_id")
        if address and entry.get("sequence_text"):
            cells[address].add(compact_notation(entry["sequence_text"]))
    for entry in page["sequences"]:
        address = entry.get("source_id")
        if entry.get("reading_settled"):
            yield entry
            continue
        if not address or entry.get("first_residue") or not (
            compact_notation(entry.get("sequence_one_letter")) or compact_notation(entry.get("sequence_text"))
        ):
            yield entry
            continue
        alternatives = cells.get(address, set()) - {
            compact_notation(entry.get("sequence_text")) or compact_notation(entry.get("sequence_one_letter"))}
        if not alternatives:
            yield entry
            continue
        printed = compact_notation(entry.get("printed"))
        if matches_printed(entry, printed):
            yield entry
            continue
        confirmed = [text for text in sorted(alternatives) if text == printed]
        if len(confirmed) == 1:
            plain = printed == _residue_letters(printed)
            yield {**entry, "sequence_one_letter": printed if plain else "", "sequence_text": "" if plain else printed,
                   "reading_source": "sequence_table"}
            continue
        yield {**entry, "notation_unverified": True}
        for text in sorted(alternatives):
            yield {**entry, "sequence_one_letter": "", "sequence_text": text, "notation_unverified": True}


def sequence_evidence(page_entities):
    records = []
    indexed = defaultdict(list)
    annotations = defaultdict(list)
    for page in page_entities:
        for annotation in page.get("sequence_annotations", ()):
            annotations[annotation["seq_id"].strip().casefold()].append({
                **annotation, "page": page["page_num"],
            })
        for entry in _page_readings(page):
            record = {
                **entry,
                "sequence_one_letter": "".join(str(entry["sequence_one_letter"] or "").split()),
                "page": page["page_num"],
                "source_pages": [page["page_num"]],
            }
            if entry.get("source_box"):
                record["source_regions"] = {str(page["page_num"]): {"box": entry["source_box"]}}
            ref = entry["seq_id"].strip().casefold()
            header_only = not (entry["sequence_one_letter"] or entry["sequence_text"])
            if ref and (header_only or any(entry.get(key) for key in ("first_residue", "last_residue", "declared_length"))):
                indexed[(ref, entry.get("in_sequence_listing"))].append(record)
            else:
                records.append(record)
    unverified = {
        key for key, parts in indexed.items() if any(part.get("notation_unverified") for part in parts)
    }
    for parts in indexed.values():
        merged = _complete_numbered_sequence(parts)
        if merged is None:
            records.extend({**part, "status": "incomplete"} for part in parts)
        else:
            records.append(merged)
    for record in records:
        refs = annotations.get(record["seq_id"].strip().casefold(), ())
        if record.get("notation_unverified") or (
            record["seq_id"].strip().casefold(), record.get("in_sequence_listing")
        ) in unverified:
            record["status"] = "incomplete"
            record["notation_unverified"] = True
        record["source_labels"] = sorted({
            label for label in (
                record.get("source_label", "").strip(),
                *(ref["source_label"].strip() for ref in refs),
            ) if label
        })
        for key in ("source_label", "chain_role"):
            values = {record.get(key, "").strip(), *(ref[key].strip() for ref in refs)}
            values.discard("")
            if len(values) == 1:
                record[key] = next(iter(values))
            elif values:
                record[key] = ""
                record["annotation_conflict"] = True
        record["annotation_pages"] = sorted({ref["page"] for ref in refs})
    return sorted(records, key=lambda record: record["page"])


def _complete_numbered_sequence(parts):
    lengths = {part["declared_length"] for part in parts if part.get("declared_length")}
    labels = {part["source_label"] for part in parts if part.get("source_label")}
    roles = {part["chain_role"] for part in parts if part.get("chain_role")}
    if len(parts) == 1 and not lengths:
        only = parts[0]
        codes = only["sequence_one_letter"]
        if codes and only.get("first_residue") == 1 and only.get("last_residue") == len(codes):
            return {**only, "status": "complete"}
    if len(lengths) != 1 or len(labels) > 1 or len(roles) > 1:
        return None
    length = next(iter(lengths))
    residues = [part for part in parts if part["sequence_one_letter"] or part["sequence_text"]]
    if not residues:
        return None
    if len(residues) == 1:
        part = residues[0]
        if (
            part.get("in_sequence_listing") is False
            and part.get("first_residue") is None
            and part.get("last_residue") is None
            and len(part["sequence_one_letter"]) == length
        ):
            return {**part, "status": "complete",
                    "source_pages": sorted({item["page"] for item in parts})}
        if (part.get("first_residue") == 1 and part.get("last_residue") == length
                and part["sequence_text"] and not part["sequence_one_letter"]):
            return {**part, "declared_length": length, "status": "complete",
                    "source_pages": sorted({item["page"] for item in parts})}
    if any(part.get("first_residue") is None or part.get("last_residue") is None for part in residues):
        return None
    ordered = sorted(residues, key=lambda part: part["first_residue"])
    position = 1
    for part in ordered:
        sequence = part["sequence_one_letter"]
        if (
            part["first_residue"] != position
            or not sequence
            or len(sequence) != part["last_residue"] - position + 1
        ):
            return None
        position = part["last_residue"] + 1
    if position != length + 1:
        return None
    return {
        **ordered[0],
        "sequence_one_letter": "".join(part["sequence_one_letter"] for part in ordered),
        "sequence_text": "\n".join(part["sequence_text"] for part in ordered if part["sequence_text"]),
        "source_label": next(iter(labels), ""),
        "chain_role": next(iter(roles), ""),
        "last_residue": length,
        "declared_length": length,
        "source_pages": sorted({part["page"] for part in parts}),
        "source_regions": {str(part["page"]): {"box": part["source_box"]} for part in parts if part.get("source_box")},
        "status": "complete",
    }
