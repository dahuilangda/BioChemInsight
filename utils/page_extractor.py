from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

from utils.model_harness import (
    ModelContractError,
    ModelEvidenceError,
    ModelOutputLimitError,
    ModelProviderError,
    ModelTimeoutError,
    require_json_object,
)

logger = logging.getLogger(__name__)

def _object_schema(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


_STRING = {"type": "string"}
_BOOLEAN = {"type": "boolean"}
_NUMBER_OR_NULL = {"type": ["number", "null"]}
_RESIDUE_INDEX = {"type": ["integer", "null"], "minimum": 1}
_STRUCTURE_TYPES = ("complete_compound", "markush", "fragment", "sequence_only", "unknown")
PAGE_INVENTORY_VERSION = 8

_EVIDENCE_KINDS = ("drawn_structure", "text_name", "result_row", "sequence", "template_member", "claim_subject", "definition")
_NON_GRAPH_KINDS = {"template_member", "result_row"}
_PAGE_READ_FAILURES = (
    ModelContractError, ModelEvidenceError, ModelOutputLimitError, ModelTimeoutError, ModelProviderError,
)
_PAGE_READ_STREAK = 3
_COMPOUND_SCHEMA = _object_schema({
    "label_in_page": _STRING,
    "name": _STRING,
    "structure_type": {"type": "string", "enum": list(_STRUCTURE_TYPES)},
    "evidence_kind": {"type": "string", "enum": list(_EVIDENCE_KINDS)},
    "evidence": _STRING,
    "result_value_evidence": _STRING,
    "sequence_one_letter": _STRING,
})
_SEQUENCE_SCHEMA = _object_schema({
    "seq_id": _STRING,
    "source_id": {"type": "string"},
    "sequence_one_letter": _STRING,
    "sequence_text": _STRING,
    "source_label": _STRING,
    "chain_role": _STRING,
    "first_residue": _RESIDUE_INDEX,
    "last_residue": _RESIDUE_INDEX,
    "declared_length": _RESIDUE_INDEX,
    "in_sequence_listing": _BOOLEAN,
    "cyclic": _BOOLEAN,
})
_SEQUENCE_ANNOTATION_SCHEMA = _object_schema({
    "seq_id": _STRING,
    "source_label": _STRING,
    "chain_role": _STRING,
    "evidence": _STRING,
})
_VARIABLE_SCHEMA = _object_schema({
    "variable": _STRING,
    "substituents": {"type": "array", "items": _STRING},
})
_PAGE_SCHEMA = _object_schema({
    "compounds": {"type": "array", "items": _COMPOUND_SCHEMA},
    "sequences": {"type": "array", "items": _SEQUENCE_SCHEMA},
    "sequence_annotations": {"type": "array", "items": _SEQUENCE_ANNOTATION_SCHEMA},
    "has_sequence_table": _BOOLEAN,
    "sequence_listing_total": _RESIDUE_INDEX,
    "rgroup_definitions": {"type": "array", "items": _VARIABLE_SCHEMA},
    "page_summary": _STRING,
})
_TABLE_ROW_SCHEMA = _object_schema({
    "seq_id": _STRING,
    "source_id": _STRING,
    "sequence_text": _STRING,
    "procedure": _STRING,
    "molecular_formula": _STRING,
    "observed_ion": _STRING,
    "molecular_weight": _NUMBER_OR_NULL,
    "exact_mass": _NUMBER_OR_NULL,
    "purity_percent": _NUMBER_OR_NULL,
    "measured_mass": _NUMBER_OR_NULL,
})
_SEQUENCE_TABLE_SCHEMA = _object_schema({
    "sequence_entries": {"type": "array", "items": _TABLE_ROW_SCHEMA},
})


def _indexed_schema(schema, key, regions):
    fields = schema["properties"]
    item = fields[key]["items"]["properties"]
    address = {"type": "string", "enum": ["", *regions]}
    return _object_schema({
        **fields,
        key: {"type": "array", "items": _object_schema({**item, "source_id": address})},
    })


def _bind_sequence_source(item, regions, context):
    address = item.pop("source_id", "")
    if not isinstance(address, str) or (address and address not in (regions or {})):
        raise ModelContractError(f"{context} unknown source_id")
    if address:
        item["source_id"] = address
        item["source_box"] = regions[address]


_LEDGER_HEADER = """ENTITIES ALREADY KNOWN IN THIS DOCUMENT (resolve references against these):
{ledger}
"""


def _printed_words(image: str) -> list[tuple[str, list[float]]]:
    import requests
    import constants
    from PIL import Image
    from utils.paddleocr_client import fetch_word_boxes

    server_url = getattr(constants, 'PADDLEOCR_SERVER_URL', '')
    if not server_url:
        return []
    try:
        with Image.open(image) as source:
            size = source.size
        words = fetch_word_boxes(image, server_url)
    except (requests.RequestException, RuntimeError, OSError) as exc:
        logger.warning("Page words unavailable for %s: %s", image, exc)
        return []
    placed = []
    for word, box in zip(words.get('texts') or [], words.get('boxes') or []):
        try:
            left, top, right, bottom = (float(value) for value in box)
        except (TypeError, ValueError):
            continue
        placed.append((str(word), [left / size[0], top / size[1], right / size[0], bottom / size[1]]))
    return placed


def _print_witness(regions, words, prefix="") -> str:
    cells = [(address, _cell_text(words, box)) for address, box in sorted(regions.items()) if address.startswith(prefix)]
    return "\n".join(f"{address} {text}" for address, text in cells if text)


def _locate_reading(reading, address, regions, words) -> str:
    from difflib import SequenceMatcher
    from utils.sequence_evidence import compact_notation

    row = address.split("C")[0] if "C" in address else ""
    if not row.startswith("R"):
        return address
    printed = {candidate: compact_notation(_cell_text(words, regions[candidate]))
               for candidate in regions if candidate.startswith(f"{row}C")}
    best = max(printed, key=lambda candidate: SequenceMatcher(None, reading, printed[candidate]).ratio())
    return best if printed[best] and SequenceMatcher(None, reading, printed[best]).ratio() >= 0.5 else address


def _cell_crop(pdf_file: str, page_num: int, box, dpi: int = 400) -> str:
    import fitz

    with fitz.open(pdf_file) as document:
        page = document[page_num - 1]
        width, height = page.rect.width, page.rect.height
        margin = 0.004
        clip = fitz.Rect(max(0, box[0] - margin) * width, max(0, box[1] - margin) * height,
                         min(1, box[2] + margin) * width, min(1, box[3] + margin) * height)
        pixmap = page.get_pixmap(dpi=dpi, clip=clip)
    descriptor, path = tempfile.mkstemp(prefix="sequence_cell_", suffix=".png")
    os.close(descriptor)
    pixmap.save(path)
    return path


def _parse_cell_reread(text: str) -> dict:
    from utils.model_harness import ModelContractError, require_json_object

    payload = require_json_object(text, "reread_sequence_cell")
    codes = "".join(str(payload.get("sequence_one_letter") or "").split())
    notation = str(payload.get("sequence_text") or "").strip()
    if set(payload) != {"sequence_one_letter", "sequence_text"} or bool(codes) == bool(notation):
        raise ModelContractError("reread_sequence_cell must return exactly one of sequence_one_letter or sequence_text")
    if codes and any(not "A" <= letter <= "Z" for letter in codes):
        raise ModelContractError("reread_sequence_cell sequence_one_letter must be uppercase residue codes")
    return {"sequence_one_letter": codes, "sequence_text": notation}


def _reread_cell(image, candidates, page_num, address, audit_path=None) -> dict:
    import json
    from utils.llm_utils import run_vision_json_task
    from utils.skill_prompt_loader import render_skill_reference

    prompt = render_skill_reference(
        "biocheminsight-vision-models", "references/reread_sequence_cell_prompt.md",
        {"CANDIDATES": json.dumps(sorted(candidates), ensure_ascii=False)},
    )
    schema = {"type": "object", "additionalProperties": False, "required": ["sequence_one_letter", "sequence_text"],
              "properties": {"sequence_one_letter": {"type": "string"}, "sequence_text": {"type": "string"}}}
    return run_vision_json_task(
        task_name="reread_sequence_cell", image_file=image, prompt=prompt, parser=_parse_cell_reread,
        response_schema=schema, retry=2, audit_path=audit_path,
        metadata={"page": page_num, "source_id": address, "scope": "sequence_cell_reread"},
    )


def _printed_identifier(address, regions, words) -> str:
    row, _, column = (address or "").partition("C")
    if not column or not row.startswith("R"):
        return ""
    beside = [int(name.split("C")[1]) for name in regions if name.startswith(f"{row}C") and name.split("C")[1] != column]
    printed = [_cell_text(words, regions[f"{row}C{index}"]) for index in sorted(beside)]
    numbers = [text for text in printed if text.isdigit()]
    return numbers[0] if len(numbers) == 1 else ""


def _cell_text(words, box) -> str:
    if not box:
        return ''
    left, top, right, bottom = box
    inside = [(word, place) for word, place in words
              if left <= (place[0] + place[2]) / 2 <= right and top <= (place[1] + place[3]) / 2 <= bottom]
    return ''.join(word for word, _ in sorted(inside, key=lambda item: (round(item[1][1], 3), item[1][0])))


def _render_page(pdf_file: str, page_num: int, dpi: int = 150) -> str:
    import fitz

    with fitz.open(pdf_file) as document:
        if type(page_num) is not int or not 1 <= page_num <= document.page_count:
            raise ModelEvidenceError(f"Invalid source page: {page_num!r}")
        pixmap = document[page_num - 1].get_pixmap(dpi=dpi)
    descriptor, path = tempfile.mkstemp(prefix="document_page_", suffix=".png")
    os.close(descriptor)
    try:
        pixmap.save(path)
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise
    return path


def _require_keys(item, keys, context):
    if not isinstance(item, dict) or set(item) != set(keys):
        raise ModelContractError(f"{context} requires exactly {', '.join(keys)}")


def _require_strings(item, keys, context):
    for key in keys:
        if not isinstance(item[key], str):
            raise ModelContractError(f"{context}.{key} must be a string")


_CODES_MESSAGE = "must contain uppercase ASCII residue codes without modification notation"
_SPACING_MESSAGE = (
    "must not carry spaces between residue groups: leave it empty when a space "
    "separates chains or an unreadable residue, otherwise write the residues without spaces"
)
_THREE_LETTER_MESSAGE = (
    "carries three-letter residue codes: transcribe them as one-letter codes, "
    "or leave it empty when a residue has no one-letter code"
)


def one_letter_sequence(sequence: str, context: str) -> str:
    codes = _residue_codes(sequence)
    if codes is None:
        raise ModelContractError(f"{context} {_CODES_MESSAGE}")
    return codes


def _residue_codes(sequence) -> str | None:
    codes = "".join(sequence.split()) if isinstance(sequence, str) else None
    if codes is None or any(not "A" <= letter <= "Z" for letter in codes):
        return None
    return codes


def _spacing_separates_residues(sequence: str, notation: str, span: int | None, declared: int | None) -> bool:
    groups = sequence.split()
    if len(groups) < 2 or all(len(group) == 1 for group in groups):
        return True
    printed = notation.split()
    if printed != groups and "".join(printed) == "".join(groups):
        return True
    if span is not None and len("".join(groups)) == span:
        return True
    if declared is not None:
        return len("".join(groups)) == declared
    lengths = [len(group) for group in groups]
    return 3 not in lengths and max(lengths) >= 9 and len("".join(groups)) >= 14


def parse_page_entities(response_text: str, *, final: bool = False, regions=None) -> dict:
    payload = require_json_object(
        response_text, "extract_page_entities", allow_wrapped=False
    )
    optional = {"sequence_listing_total", "sequence_annotations"}
    required = tuple(key for key in _PAGE_SCHEMA["required"] if key not in optional or key in payload)
    _require_keys(payload, required, "page")
    listing_total = payload.get("sequence_listing_total")
    if listing_total is not None and (type(listing_total) is not int or listing_total < 1):
        raise ModelContractError("page.sequence_listing_total must be a positive integer or null")
    for key in ("compounds", "sequences", "rgroup_definitions"):
        if not isinstance(payload[key], list):
            raise ModelContractError(f"page.{key} must be a list")
    if type(payload["has_sequence_table"]) is not bool:
        raise ModelContractError("page.has_sequence_table must be a boolean")
    _require_strings(payload, ("page_summary",), "page")
    for index, compound in enumerate(payload["compounds"]):
        context = f"page.compounds[{index}]"
        compound_keys = tuple(
            key for key in _COMPOUND_SCHEMA["required"]
            if key != "result_value_evidence" or (isinstance(compound, dict) and key in compound)
        )
        _require_keys(compound, compound_keys, context)
        _require_strings(compound, compound_keys, context)
        raw = compound["sequence_one_letter"]
        if any(not "A" <= letter <= "Z" for letter in raw):
            if not final:
                raise ModelContractError(f"{context}.sequence_one_letter {_CODES_MESSAGE}")
            raw = ""
        compound["sequence_one_letter"] = raw
        if (compound["structure_type"] in _NON_GRAPH_KINDS
                and compound["evidence_kind"] in _NON_GRAPH_KINDS):
            compound["structure_type"] = "unknown"
        if compound["structure_type"] not in _STRUCTURE_TYPES:
            raise ModelContractError(f"{context}.structure_type is invalid")
        if compound["evidence_kind"] not in _EVIDENCE_KINDS:
            raise ModelContractError(f"{context}.evidence_kind is invalid")
        if not compound["evidence"].strip():
            raise ModelContractError(f"{context}.evidence must not be empty")
    sequence_keys = ("seq_id", "sequence_one_letter", "sequence_text", "cyclic")
    string_metadata = ("source_label", "chain_role")
    index_metadata = ("first_residue", "last_residue", "declared_length")
    kept = []
    for index, sequence in enumerate(payload["sequences"]):
        context = f"page.sequences[{index}]"
        if not isinstance(sequence, dict):
            raise ModelContractError(f"{context} must be an object")
        allowed_metadata = tuple(
            field for field in (*string_metadata, *index_metadata, "in_sequence_listing", "source_id") if field in sequence
        )
        _require_keys(sequence, (*sequence_keys, *allowed_metadata), context)
        _require_strings(sequence, (*sequence_keys[:-1], *(field for field in string_metadata if field in sequence)), context)
        for field in index_metadata:
            value = sequence.get(field)
            if value is not None and (type(value) is not int or value < 1):
                raise ModelContractError(f"{context}.{field} must be a positive integer or null")
        raw = sequence["sequence_one_letter"]
        codes = _residue_codes(raw)
        groups = raw.split()
        three_letter = codes is not None and len(groups) > 1 and len(groups[0]) == 3
        first = sequence.get("first_residue")
        last = sequence.get("last_residue")
        if first is not None and last is not None and last < first:
            raise ModelContractError(f"{context} residue span must not end before it starts")
        span = last - first + 1 if first is not None and last is not None else None
        spaced = codes is not None and raw != codes
        irregular = spaced and not _spacing_separates_residues(
            raw, sequence["sequence_text"], span, sequence.get("declared_length"))
        notation = sequence["sequence_text"].strip()
        if not codes and re.search(r"\b(?:table\s+\S+\s+row|SEQ\s*ID|wherein|independently selected)\b", notation, re.I):
            problem = f"{context} requires printed residue notation without narrative or identifiers"
        elif codes is None:
            problem = f"{context}.sequence_one_letter {_CODES_MESSAGE}"
        elif three_letter:
            problem = f"{context}.sequence_one_letter {_THREE_LETTER_MESSAGE}"
            irregular = True
        elif irregular:
            problem = f"{context}.sequence_one_letter {_SPACING_MESSAGE}"
        elif codes and span is not None and len(codes) != span:
            problem = (
                f"{context} residue count must match the printed span {first}–{last}; "
                f"received {len(codes)} one-letter codes"
            )
        else:
            problem = ""
        if problem:
            if not final:
                raise ModelContractError(problem)
            sequence["notation_unverified"] = True
            if codes is None or irregular:
                sequence["sequence_text"] = sequence["sequence_text"] or raw
                codes = ""
        sequence["sequence_one_letter"] = codes
        for field in ("cyclic", "in_sequence_listing"):
            if field in sequence and type(sequence[field]) is not bool:
                raise ModelContractError(f"{context}.{field} must be a boolean")
        if (
            not sequence["sequence_one_letter"].strip()
            and not sequence["sequence_text"].strip()
            and not (sequence["seq_id"].strip() and first is None and last is None
                     and {"first_residue", "last_residue"} <= sequence.keys())
        ):
            if not final:
                raise ModelContractError(f"{context} requires sequence text or a declared sequence header")
            continue
        _bind_sequence_source(sequence, regions, context)
        kept.append(sequence)
    payload["sequences"] = kept
    annotations = payload.get("sequence_annotations", [])
    if not isinstance(annotations, list):
        raise ModelContractError("page.sequence_annotations must be a list")
    keys = _SEQUENCE_ANNOTATION_SCHEMA["required"]
    for index, annotation in enumerate(annotations):
        context = f"page.sequence_annotations[{index}]"
        _require_keys(annotation, keys, context)
        _require_strings(annotation, keys, context)
        if not annotation["seq_id"].strip() or not annotation["evidence"].strip():
            raise ModelContractError(f"{context} requires a sequence ID and source evidence")
        if not (annotation["source_label"].strip() or annotation["chain_role"].strip()):
            raise ModelContractError(f"{context} requires a subject label or chain role")
    for index, definition in enumerate(payload["rgroup_definitions"]):
        context = f"page.rgroup_definitions[{index}]"
        _require_keys(definition, ("variable", "substituents"), context)
        if (
            not isinstance(definition["variable"], str)
            or not definition["variable"].strip()
        ):
            raise ModelContractError(f"{context}.variable must be a non-empty string")
        if not isinstance(definition["substituents"], list) or any(
            not isinstance(value, str) for value in definition["substituents"]
        ):
            raise ModelContractError(f"{context}.substituents must be a string list")
    return payload


def parse_sequence_entries(response_text: str, *, regions=None) -> dict:
    payload = require_json_object(
        response_text, "extract_sequence_table", allow_wrapped=False
    )
    _require_keys(payload, ("sequence_entries",), "sequence_table")
    if not isinstance(payload["sequence_entries"], list):
        raise ModelContractError("sequence_table.sequence_entries must be a list")
    string_keys = (
        "seq_id",
        "sequence_text",
        "procedure",
        "molecular_formula",
        "observed_ion",
    )
    number_keys = ("molecular_weight", "exact_mass", "purity_percent", "measured_mass")
    for index, entry in enumerate(payload["sequence_entries"]):
        context = f"sequence_table.sequence_entries[{index}]"
        fields = (*string_keys, *number_keys)
        _require_keys(entry, (*fields, "source_id") if isinstance(entry, dict) and "source_id" in entry else fields, context)
        _bind_sequence_source(entry, regions, context)
        _require_strings(entry, string_keys, context)
        if not entry["sequence_text"].strip():
            raise ModelContractError(f"{context}.sequence_text must not be empty")
        for key in number_keys:
            value = entry[key]
            if value is not None and (
                type(value) not in (int, float)
                or (type(value) is float and not math.isfinite(value))
            ):
                raise ModelContractError(
                    f"{context}.{key} must be a finite number or null"
                )
    return payload


class PageEntityExtractor:
    def __init__(self, audit_path: str | Path | None = None, *, check_cancel=None):
        self.audit_path = audit_path
        self.check_cancel = check_cancel
        self.failed_pages: list[dict] = []

    def extract_page(
        self, pdf_file: str, page_num: int, ledger_digest: str = ""
    ) -> dict:
        from utils import perception_provider
        from utils.llm_utils import VISION_MODEL_MAX_RETRIES, run_vision_json_task
        from utils.perception_provider import REASK_LIMIT
        from utils.skill_prompt_loader import load_skill_reference, render_skill_reference

        agent = perception_provider.provider() == 'agent'
        attempts = REASK_LIMIT if agent else max(1, int(VISION_MODEL_MAX_RETRIES or 1))
        state = {"failed": 0, "answers": 0}

        def retried(exc, response_text, attempt):
            state["failed"] = attempt

        def parse(response_text):
            state["answers"] += 1
            spent = state["answers"] if agent else state["failed"] + 1
            return parse_page_entities(response_text, final=spent >= attempts, regions=regions)

        image = _render_page(pdf_file, page_num)
        try:
            prompt = load_skill_reference("biocheminsight-vision-models", "references/extract_page_entities_prompt.md")
            skill_digest = hashlib.sha256(prompt.encode()).hexdigest()
            if ledger_digest:
                prompt += "\n\n" + _LEDGER_HEADER.format(ledger=ledger_digest)
            regions = {}
            words = []
            if Path(pdf_file).is_file():
                import fitz
                from utils.table_regions import index_sequence_regions

                words = _printed_words(image)
                regions = index_sequence_regions(image)

                with fitz.open(pdf_file) as document:
                    page_text = document[page_num - 1].get_text(sort=True)
                if page_text.strip():
                    prompt += "\n\n" + render_skill_reference(
                        "biocheminsight-vision-models", "references/sequence_page_text_context.md",
                        {"PAGE_TEXT": page_text},
                    )
                witness = _print_witness(regions, words)
                if witness:
                    prompt += "\n\n" + render_skill_reference(
                        "biocheminsight-vision-models", "references/sequence_print_witness.md", {"WITNESS": witness},
                    )
            schema = _indexed_schema(_PAGE_SCHEMA, "sequences", regions)
            payload = run_vision_json_task(
                task_name="extract_page_entities",
                image_file=image,
                prompt=prompt,
                parser=parse,
                retry=attempts,
                on_retry=retried,
                response_schema=schema,
                context={"ledger_sha256": hashlib.sha256(ledger_digest.encode()).hexdigest(),
                         "skill_sha256": skill_digest},
                preserve_response=True,
                audit_path=self.audit_path,
                metadata={
                    "page": page_num,
                    "pdf_file": os.fspath(pdf_file),
                    "scope": "document_page_entities",
                },
            )
            entries = []
            table_empty = False
            table_error = ""
            if payload["has_sequence_table"]:
                if self.check_cancel:
                    self.check_cancel()
                try:
                    cells = {item["source_id"]: item["source_box"] for item in payload["sequences"]
                             if item.get("source_id", "").startswith("R")}
                    table_regions = cells or regions
                    table_prompt = load_skill_reference("biocheminsight-vision-models", "references/extract_sequence_table_prompt.md")
                    if cells:
                        table_prompt += "\nResidue cell addresses: " + ", ".join(cells)
                        witness = _print_witness(regions, words, prefix="R")
                        if witness:
                            table_prompt += "\n\n" + render_skill_reference(
                                "biocheminsight-vision-models", "references/sequence_print_witness.md", {"WITNESS": witness},
                            )
                    table = run_vision_json_task(
                        task_name="extract_sequence_table",
                        image_file=image,
                        prompt=table_prompt,
                        parser=lambda text: parse_sequence_entries(text, regions=table_regions),
                        response_schema=_indexed_schema(_SEQUENCE_TABLE_SCHEMA, "sequence_entries", table_regions),
                        preserve_response=True,
                        audit_path=self.audit_path,
                        metadata={
                            "page": page_num,
                            "pdf_file": os.fspath(pdf_file),
                            "scope": "document_sequence_table",
                        },
                    )
                except _PAGE_READ_FAILURES as exc:
                    table_error = f"{type(exc).__name__}: {exc}"
                else:
                    entries = table["sequence_entries"]
                    table_empty = not entries
            from utils.sequence_evidence import compact_notation, matches_printed

            def reading_of(entry):
                return compact_notation(entry.get("sequence_text")) or compact_notation(entry.get("sequence_one_letter"))

            for entry in (*payload["sequences"], *entries):
                if entry.get("source_id") in regions:
                    entry["source_id"] = _locate_reading(reading_of(entry), entry["source_id"], regions, words)
                    entry["source_box"] = regions[entry["source_id"]]
                    entry["printed"] = _cell_text(words, regions[entry["source_id"]])
            table_cells = defaultdict(set)
            for entry in entries:
                table_cells[entry.get("source_id")].add(reading_of(entry))
            for entry in payload["sequences"]:
                address = entry.get("source_id")
                if address in regions and not entry.get("first_residue") and reading_of(entry):
                    printed = compact_notation(entry["printed"])
                    others = table_cells.get(address, set()) - {reading_of(entry), ""}
                    if others or printed and not matches_printed(entry, printed):
                        crop = _cell_crop(pdf_file, page_num, regions[address])
                        try:
                            entry.update(_reread_cell(crop, {reading_of(entry), *others, printed} - {""}, page_num, address, self.audit_path))
                        finally:
                            Path(crop).unlink(missing_ok=True)
                        entry["reading_source"] = "cell_reread"
                        entry["reading_settled"] = True
                printed_id = _printed_identifier(address, regions, words)
                if printed_id and entry["seq_id"].strip() != printed_id:
                    entry["seq_id"] = printed_id
                    entry["identifier_source"] = "print"
            return {
                "page_num": page_num,
                "compounds": payload["compounds"],
                "sequences": payload["sequences"],
                "sequence_entries": entries,
                "sequence_table_empty": table_empty,
                "sequence_table_error": table_error,
                "sequence_annotations": payload.get("sequence_annotations", []),
                "sequence_listing_total": payload.get("sequence_listing_total"),
                "rgroup_definitions": payload["rgroup_definitions"],
                "page_summary": payload["page_summary"],
                "ok": True,
                "inventory_version": PAGE_INVENTORY_VERSION,
            }
        finally:
            try:
                Path(image).unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Cannot remove page image %s: %s", image, exc)

    def extract_pages(self, pdf_file: str, pages: list[int], page_callback=None) -> list[dict]:
        records = []
        entities: list[str] = []
        self.failed_pages = []
        streak = []
        pages = sorted(set(pages))
        for page_num in pages:
            if self.check_cancel:
                self.check_cancel()
            digest = "\n".join(entities[-40:])
            try:
                record = self.extract_page(pdf_file, page_num, digest)
            except _PAGE_READ_FAILURES as exc:
                self.failed_pages.append({"page": page_num, "error": f"{type(exc).__name__}: {exc}"})
                streak.append(exc)
                if len(streak) >= _PAGE_READ_STREAK or len(self.failed_pages) == len(pages):
                    raise next(
                        (item for item in streak if not isinstance(item, ModelContractError)),
                        streak[-1],
                    )
                continue
            streak.clear()
            records.append(record)
            if page_callback:
                page_callback(list(records))
            if str(record.get("page_summary") or "").strip():
                entities.append(f"page {page_num}: {str(record['page_summary']).strip()}")
            for compound in record["compounds"]:
                if compound["evidence_kind"] in {"claim_subject", "definition"}:
                    continue
                label = compound["label_in_page"].strip()
                name = compound["name"].strip()
                if label or name:
                    entities.append(f"page {page_num}: [{label}] {name}")
            for sequence in record["sequences"]:
                if sequence["seq_id"].strip():
                    entities.append(
                        f"page {page_num}: sequence {sequence['seq_id']}, "
                        f"last position {sequence.get('last_residue')}, "
                        f"declared length {sequence.get('declared_length')}, "
                        f"subject {sequence.get('source_label', '')}, role {sequence.get('chain_role', '')}"
                    )
        if self.check_cancel:
            self.check_cancel()
        return records
