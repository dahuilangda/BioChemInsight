import os
import sys
import json
import re
import tempfile
from collections import Counter, OrderedDict
from html.parser import HTMLParser
from threading import Lock
from typing import Dict, Optional

import requests

from utils.paddleocr_client import (
    OcrJobError,
    extract_page_images,
    save_page_layouts,
    extract_page_markdowns,
    request_pdf_to_markdown,
    wait_for_ocr_retry,
)
from utils.llm_utils import (
    build_review_assay_values_prompt,
    content_to_multi_assay_dict,
    identify_assay_visual_review_requests,
    parse_review_assay_values_payload,
    reconcile_assay_values_with_visual_report,
    resolve_compound_id_alias,
    run_vision_json_task,
)
from utils.model_harness import ModelCapacityError, classify_exception
from utils.perception_provider import PerceptionPromptNeeded
from utils.file_utils import file_sha256, write_json_file
from utils.compound_id_utils import (
    normalize_compound_id_text,
    parse_compound_id_parts,
    remap_assay_dict_to_official_ids,
)
from utils.series_id_utils import expand_official_ids_with_series_members

try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(SCRIPT_DIR) != '' and os.path.exists(os.path.join(SCRIPT_DIR, '..', 'constants.py')):
         sys.path.insert(0, os.path.join(SCRIPT_DIR, '..'))
         import constants
         sys.path.pop(0)
    else:
        import constants
except ImportError:
    print("Error: constants.py not found. Please ensure it's in the same directory, parent directory, or your PYTHONPATH.")
    sys.exit(1)

PADDLEOCR_SERVER_URL: Optional[str] = getattr(constants, 'PADDLEOCR_SERVER_URL', None)
DEFAULT_OCR_LANG = str(getattr(constants, 'PADDLEOCR_LANG', 'auto') or 'auto')
ASSAY_PAGE_TEXT_CACHE_ENABLED = bool(getattr(constants, 'ASSAY_PAGE_TEXT_CACHE_ENABLED', True))
ASSAY_OCR_SINGLE_PAGE_RETRIES = max(0, int(getattr(constants, 'ASSAY_OCR_SINGLE_PAGE_RETRIES', 3)))
ASSAY_OCR_SINGLE_PAGE_RETRY_DELAY_SECONDS = max(1, int(getattr(constants, 'ASSAY_OCR_SINGLE_PAGE_RETRY_DELAY_SECONDS', 20)))
ASSAY_PAGE_TEXT_CACHE_MAX_ENTRIES = max(1, int(getattr(constants, 'ASSAY_PAGE_TEXT_CACHE_MAX_ENTRIES', 4) or 4))
ASSAY_PAGE_TEXT_CACHE_MAX_PAGES = max(1, int(getattr(constants, 'ASSAY_PAGE_TEXT_CACHE_MAX_PAGES', 64) or 64))
ASSAY_VISUAL_VALUE_REVIEW_ENABLED = bool(getattr(constants, 'ASSAY_VISUAL_VALUE_REVIEW_ENABLED', True))
ASSAY_VISUAL_VALUE_REVIEW_MAX_PAGES = max(1, int(getattr(constants, 'ASSAY_VISUAL_VALUE_REVIEW_MAX_PAGES', 3) or 3))
ASSAY_VISUAL_VALUE_REVIEW_RENDER_SCALE = float(getattr(constants, 'ASSAY_VISUAL_VALUE_REVIEW_RENDER_SCALE', 2.0) or 2.0)
ASSAY_VISUAL_VALUE_REVIEW_MAX_WIDTH = max(800, int(getattr(constants, 'ASSAY_VISUAL_VALUE_REVIEW_MAX_WIDTH', 1400) or 1400))
ASSAY_VISUAL_VALUE_REVIEW_MAX_ITEMS_PER_CALL = max(
    1,
    int(getattr(constants, 'ASSAY_VISUAL_VALUE_REVIEW_MAX_ITEMS_PER_CALL', 20) or 20),
)
ASSAY_EXTRACTION_LLM_MAX_RETRIES = max(1, int(getattr(constants, 'ASSAY_EXTRACTION_LLM_MAX_RETRIES', 1) or 1))
ASSAY_EXTRACTION_LLM_TIMEOUT_SECONDS = max(30, int(getattr(constants, 'ASSAY_EXTRACTION_LLM_TIMEOUT_SECONDS', 120) or 120))
ASSAY_EXTRACTION_MODE = str(getattr(constants, 'ASSAY_EXTRACTION_MODE', 'per_assay_page') or 'per_assay_page').strip().lower()
ASSAY_EXTRACTION_MAX_PAGE_CANDIDATE_IDS = max(
    16,
    int(getattr(constants, 'ASSAY_EXTRACTION_MAX_PAGE_CANDIDATE_IDS', 96) or 96),
)
ASSAY_EXTRACTION_MAX_MODEL_CONTENT_CHARS = max(
    2000,
    int(getattr(constants, 'ASSAY_EXTRACTION_MAX_MODEL_CONTENT_CHARS', 12000) or 12000),
)


_ASSAY_PAGE_CONTENT_CACHE = OrderedDict()
_ASSAY_PAGE_CONTENT_CACHE_LOCK = Lock()


def _safe_positive_int(value, default=1):
    try:
        parsed = int(value)
    except Exception:
        return default
    return parsed if parsed > 0 else default


def _expand_html_table_grid(rows):
    grid = []
    active_rowspans = {}
    max_cols = 0
    for raw_row in rows:
        row = []
        col_idx = 0
        cell_iter = iter(raw_row)
        next_cell = next(cell_iter, None)
        while next_cell is not None or col_idx in active_rowspans:
            if col_idx in active_rowspans:
                text, remaining = active_rowspans[col_idx]
                row.append(text)
                if remaining > 1:
                    active_rowspans[col_idx] = (text, remaining - 1)
                else:
                    active_rowspans.pop(col_idx, None)
                col_idx += 1
                continue

            cell = next_cell
            next_cell = next(cell_iter, None)
            text = str(cell.get('text') or '').strip()
            rowspan = _safe_positive_int(cell.get('rowspan'), 1)
            colspan = _safe_positive_int(cell.get('colspan'), 1)
            for _ in range(colspan):
                row.append(text)
                if rowspan > 1:
                    active_rowspans[col_idx] = (text, rowspan - 1)
                col_idx += 1
        max_cols = max(max_cols, len(row))
        grid.append(row)

    if max_cols:
        grid = [row + [''] * (max_cols - len(row)) for row in grid]
    return grid


class _SimpleHtmlTableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self._table = None
        self._row = None
        self._cell = None

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == 'table':
            self._table = []
        elif tag == 'tr' and self._table is not None:
            self._row = []
        elif tag in {'td', 'th'} and self._row is not None:
            attr_map = {str(key).lower(): value for key, value in attrs}
            self._cell = {
                'text_parts': [],
                'rowspan': _safe_positive_int(attr_map.get('rowspan'), 1),
                'colspan': _safe_positive_int(attr_map.get('colspan'), 1),
            }

    def handle_data(self, data):
        if self._cell is not None:
            self._cell['text_parts'].append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in {'td', 'th'} and self._cell is not None and self._row is not None:
            text = re.sub(r'\s+', ' ', ''.join(self._cell.get('text_parts') or [])).strip()
            self._row.append({
                'text': text,
                'rowspan': self._cell.get('rowspan') or 1,
                'colspan': self._cell.get('colspan') or 1,
            })
            self._cell = None
        elif tag == 'tr' and self._row is not None and self._table is not None:
            if any(cell for cell in self._row):
                self._table.append(self._row)
            self._row = None
        elif tag == 'table' and self._table is not None:
            if self._table:
                self.tables.append(_expand_html_table_grid(self._table))
            self._table = None

def _extract_ocr_tables(markdown_text):
    tables = []
    parser = _SimpleHtmlTableParser()
    try:
        parser.feed(str(markdown_text or ''))
        tables.extend(parser.tables)
    except Exception:
        pass

    pipe_rows = []
    for line in str(markdown_text or '').splitlines():
        stripped = line.strip()
        if stripped.startswith('|') and stripped.endswith('|'):
            cells = [cell.strip() for cell in stripped.strip('|').split('|')]
            if cells and not all(re.fullmatch(r':?-{2,}:?', cell or '') for cell in cells):
                pipe_rows.append(cells)
        elif pipe_rows:
            if len(pipe_rows) >= 2:
                tables.append(pipe_rows)
            pipe_rows = []
    if len(pipe_rows) >= 2:
        tables.append(pipe_rows)
    return tables


def _build_assay_model_content(page_content):
    text = str(page_content or '')
    tables = _extract_ocr_tables(text)
    if not tables:
        return text
    compact_text = re.sub(
        r'<table\b.*?</table>',
        '[OCR table parsed below]',
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    compact_text = re.sub(r'\n{3,}', '\n\n', compact_text).strip()
    table_lines = []
    for table_index, table in enumerate(tables, 1):
        table_lines.append(f"Parsed OCR table {table_index}:")
        for row_index, row in enumerate(table, 1):
            cells = [re.sub(r'\s+', ' ', str(cell or '')).strip() for cell in row]
            indexed_cells = (
                f"[{column_index}] {cell}" for column_index, cell in enumerate(cells, 1)
            )
            table_lines.append(f"row {row_index}: " + " | ".join(indexed_cells))
    return (
        f"{compact_text}\n\n"
        "Parsed OCR table grids for the same page/chunk. Bracketed numbers are column positions. "
        "Follow the same column through every header tier and the result row. "
        "Report a gap when printed headers or ownership cannot be established.\n"
        "<PARSED_OCR_TABLE_GRIDS>\n"
        f"{chr(10).join(table_lines)}\n"
        "</PARSED_OCR_TABLE_GRIDS>"
    )


def _build_page_candidate_compound_ids(page_content, compound_id_list, max_candidates=96):
    official_ids = [str(item).strip() for item in (compound_id_list or []) if str(item).strip()]
    if not official_ids:
        return []

    page_text = str(page_content or '')
    if not page_text.strip():
        return official_ids[:max_candidates]

    matched = []
    id_prefix = r'(?:Example|Ex\.?|No\.?|Compound|Formula|实施例|化合物|编号)'

    for official_id in official_ids:
        if len(matched) >= max_candidates:
            break
        parts = parse_compound_id_parts(official_id)
        if not parts:
            continue
        core = str(parts.get('core') or '').strip()
        if not core:
            continue
        escaped_core = re.escape(core)
        pattern = re.compile(
            rf'(?<![0-9A-Za-z])(?:{id_prefix}\s*)?\(?\s*{escaped_core}\s*\)?(?![0-9A-Za-z])',
            flags=re.IGNORECASE,
        )
        if pattern.search(page_text) and official_id not in matched:
            matched.append(official_id)

    base_ids = matched if len(matched) >= 2 else official_ids
    candidate_ids, expansion = expand_official_ids_with_series_members(base_ids, page_text)
    for series_id, members in expansion.items():
        print(f"Series {series_id}: expanded to {len(members)} member IDs named in page text")
    return candidate_ids[:max_candidates]


def _has_any_assay_records(assay_payload):
    return any(bool(values) for values in (assay_payload or {}).values())

def _render_assay_review_contact_sheet(pdf_file, page_numbers, output_path):
    try:
        import fitz
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise RuntimeError("PyMuPDF and Pillow are required for assay visual value review") from exc

    rendered_pages = []
    doc = fitz.open(pdf_file)
    try:
        for page_num in page_numbers:
            page = doc.load_page(int(page_num) - 1)
            matrix = fitz.Matrix(ASSAY_VISUAL_VALUE_REVIEW_RENDER_SCALE, ASSAY_VISUAL_VALUE_REVIEW_RENDER_SCALE)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            image = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
            if image.width > ASSAY_VISUAL_VALUE_REVIEW_MAX_WIDTH:
                ratio = ASSAY_VISUAL_VALUE_REVIEW_MAX_WIDTH / float(image.width)
                image = image.resize(
                    (ASSAY_VISUAL_VALUE_REVIEW_MAX_WIDTH, max(1, int(image.height * ratio))),
                    Image.Resampling.LANCZOS,
                )
            rendered_pages.append((int(page_num), image))
    finally:
        doc.close()

    if not rendered_pages:
        raise RuntimeError("No pages rendered for assay visual value review")

    label_height = 34
    padding = 16
    width = max(image.width for _, image in rendered_pages) + padding * 2
    height = padding + sum(label_height + image.height + padding for _, image in rendered_pages)
    sheet = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(sheet)
    y = padding
    for page_num, image in rendered_pages:
        draw.text((padding, y), f"PDF page {page_num}", fill='black')
        y += label_height
        sheet.paste(image, (padding, y))
        y += image.height + padding
    sheet.save(output_path)
    return output_path


def _chunk_visual_review_payload(review_payload, max_items=ASSAY_VISUAL_VALUE_REVIEW_MAX_ITEMS_PER_CALL):
    chunks = []
    current = {}
    current_count = 0
    for assay_name, items in (review_payload or {}).items():
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            if current_count >= max_items and current:
                chunks.append(current)
                current = {}
                current_count = 0
            current.setdefault(assay_name, []).append(item)
            current_count += 1
    if current:
        chunks.append(current)
    return chunks


def _review_payload_for_pages(review_payload, assay_dicts, pages, *, unpaged):
    selected = {}
    for assay_name, items in review_payload.items():
        values = assay_dicts.get(assay_name) if isinstance(assay_dicts, dict) else None
        chosen = []
        for item in items:
            value = (values or {}).get(str(item.get('compound_id') or '')) if isinstance(values, dict) else None
            source = (value or {}).get('source_page') if isinstance(value, dict) else None
            if source in pages or (unpaged and not source):
                chosen.append(item)
        if chosen:
            selected[assay_name] = chosen
    return selected


def _merge_visual_review_reports(reports):
    merged = {'corrections': []}
    for report in reports:
        if not isinstance(report, dict):
            continue
        corrections = report.get('corrections')
        if isinstance(corrections, list):
            merged['corrections'].extend(item for item in corrections if isinstance(item, dict))
    return merged


def _review_assay_values_with_vision(pdf_file, page_numbers, review_payload, assay_dicts, audit_path=None):
    if not review_payload:
        return {}
    page_numbers = [int(page) for page in (page_numbers or [])]
    if len(page_numbers) > ASSAY_VISUAL_VALUE_REVIEW_MAX_PAGES:
        reports = []
        for start in range(0, len(page_numbers), ASSAY_VISUAL_VALUE_REVIEW_MAX_PAGES):
            page_batch = page_numbers[start:start + ASSAY_VISUAL_VALUE_REVIEW_MAX_PAGES]
            batch_payload = _review_payload_for_pages(review_payload, assay_dicts, page_batch,
                                                      unpaged=start == 0)
            if batch_payload:
                reports.append(_review_assay_values_with_vision(
                    pdf_file, page_batch, batch_payload, assay_dicts, audit_path=audit_path))
        return _merge_visual_review_reports(reports)

    with tempfile.TemporaryDirectory(prefix='biocheminsight_assay_visual_review_') as tmp_dir:
        image_path = os.path.join(tmp_dir, 'assay_pages.png')
        _render_assay_review_contact_sheet(pdf_file, page_numbers, image_path)
        review_chunks = _chunk_visual_review_payload(review_payload)
        reports = []
        for chunk_index, review_chunk in enumerate(review_chunks, 1):
            prompt = build_review_assay_values_prompt(assay_dicts, review_chunk)
            reports.append(run_vision_json_task(
                task_name='review_assay_values',
                image_file=image_path,
                prompt=prompt,
                parser=parse_review_assay_values_payload,
                audit_path=audit_path,
                metadata={
                    'pages': [int(page) for page in page_numbers],
                    'assay_count': len(assay_dicts or {}),
                    'review_item_count': sum(len(items or []) for items in (review_chunk or {}).values()),
                    'review_chunk_index': chunk_index,
                    'review_chunk_count': len(review_chunks),
                },
            ))
        return _merge_visual_review_reports(reports)


def _downgrade_low_confidence_visual_replacements(visual_report):
    if not isinstance(visual_report, dict):
        return {}
    corrections = visual_report.get('corrections')
    if not isinstance(corrections, list):
        return visual_report
    normalized_corrections = []
    for correction in corrections:
        if not isinstance(correction, dict):
            continue
        next_correction = dict(correction)
        action = str(next_correction.get('action') or '').strip().lower()
        confidence = str(next_correction.get('confidence') or 'medium').strip().lower()
        if action == 'replace' and confidence == 'low':
            next_correction['action'] = 'uncertain'
            evidence = str(next_correction.get('evidence') or '').strip()
            next_correction['evidence'] = (
                f"{evidence}; low-confidence replacement downgraded"
                if evidence
                else "low-confidence replacement downgraded"
            )
        normalized_corrections.append(next_correction)
    return {**visual_report, 'corrections': normalized_corrections}


def _assay_value_field(value, field='value'):
    if isinstance(value, dict):
        if field in value:
            return '' if value.get(field) is None else str(value.get(field)).strip()
        upper = field.upper()
        if upper in value:
            return '' if value.get(upper) is None else str(value.get(upper)).strip()
        if field == 'value':
            for key in ('VALUE', 'assay_value', 'ASSAY_VALUE'):
                if key in value:
                    return '' if value.get(key) is None else str(value.get(key)).strip()
        return ''
    if field == 'value':
        return '' if value is None else str(value).strip()
    return ''


def _normalize_visual_review_payload(review_payload, assay_dicts):
    if not isinstance(review_payload, dict):
        return {}
    normalized = {}
    for assay_name, items in review_payload.items():
        if not isinstance(items, list):
            continue
        assay_values = assay_dicts.get(assay_name, {}) if isinstance(assay_dicts, dict) else {}
        normalized_items = []
        for item in items:
            if not isinstance(item, dict):
                continue
            compound_id = str(item.get('compound_id') or '').strip()
            current = assay_values.get(compound_id) if isinstance(assay_values, dict) else None
            next_item = dict(item)
            if current is not None:
                next_item['ocr_value'] = _assay_value_field(current, 'value')
                next_item['unit'] = _assay_value_field(current, 'unit')
                next_item['method'] = _assay_value_field(current, 'method')
                next_item['description'] = _assay_value_field(current, 'description')
            normalized_items.append(next_item)
        if normalized_items:
            normalized[assay_name] = normalized_items
    return normalized


def _ensure_rich_assay_value(value, assay_name=''):
    if isinstance(value, dict):
        raw_match = value.get('assay_match') or value.get('ASSAY_MATCH') or {}
        if not isinstance(raw_match, dict):
            raw_match = {}
        return {
            **{key: str(value.get(key) or '') for key in ('endpoint', 'target', 'source_kind')},
            'value': _assay_value_field(value, 'value'),
            'unit': _assay_value_field(value, 'unit'),
            'method': _assay_value_field(value, 'method') or str(assay_name or '').strip(),
            'description': _assay_value_field(value, 'description'),
            'confidence': _assay_value_field(value, 'confidence'),
            'reason': _assay_value_field(value, 'reason'),
            'assay_match': {
                **{key: raw_match[key] for key in (
                    'compound_id_verified_by', 'compound_id_verification_confidence',
                    'compound_id_verification_reason', 'structure_id_supported',
                    'verified_by', 'verification_confidence', 'verification_reason',
                    'value_verified_by', 'value_verification_confidence', 'value_verification_reason',
                    'original_value', 'original_unit', 'visual_header', 'visual_row', 'visual_page', 'visual_subject',
                    'visual_table_index', 'visual_source_region', 'visual_source_bbox', 'visual_source_cell',
                    'visual_table_caption', 'visual_conditions', 'visual_parameter', 'visual_column_index',
                ) if key in raw_match},
                'target': str(raw_match.get('target') or raw_match.get('TARGET') or '').strip(),
                'candidate': str(raw_match.get('candidate') or raw_match.get('CANDIDATE') or '').strip(),
                'compatible': raw_match.get('compatible') if isinstance(raw_match.get('compatible'), bool) else raw_match.get('COMPATIBLE'),
                'best_requested_assay': str(
                    raw_match.get('best_requested_assay') or raw_match.get('BEST_REQUESTED_ASSAY') or ''
                ).strip(),
                'reason': str(raw_match.get('reason') or raw_match.get('REASON') or '').strip(),
            },
        }
    return {
        'value': _assay_value_field(value, 'value'),
        'unit': '',
        'method': str(assay_name or '').strip(),
        'description': '',
        'confidence': '',
        'reason': '',
        'assay_match': {},
    }


def _apply_high_confidence_visual_corrections(assay_dicts, visual_report):
    if not isinstance(assay_dicts, dict) or not isinstance(visual_report, dict):
        return assay_dicts
    corrections = visual_report.get('corrections')
    if not isinstance(corrections, list):
        return assay_dicts
    merged = {
        assay_name: {
            compound_id: _ensure_rich_assay_value(value, assay_name)
            for compound_id, value in (assay_values or {}).items()
        }
        for assay_name, assay_values in assay_dicts.items()
        if isinstance(assay_values, dict)
    }
    for correction in corrections:
        if not isinstance(correction, dict):
            continue
        if str(correction.get('action') or '').strip().lower() != 'replace':
            continue
        if str(correction.get('confidence') or '').strip().lower() != 'high':
            continue
        assay_name = str(correction.get('assay_name') or '').strip()
        compound_id = str(correction.get('compound_id') or '').strip()
        visual_value = str(correction.get('visual_value') or '').strip()
        if not assay_name or not compound_id or not visual_value:
            continue
        if assay_name not in merged or compound_id not in merged[assay_name]:
            continue
        current = dict(merged[assay_name][compound_id])
        current['value'] = visual_value
        if correction.get('unit') is not None:
            current['unit'] = str(correction.get('unit') or '').strip()
        if correction.get('description') is not None:
            current['description'] = str(correction.get('description') or '').strip()
        current['confidence'] = 'high'
        current['reason'] = str(correction.get('evidence') or current.get('reason') or '').strip()
        merged[assay_name][compound_id] = current
    return merged


def _check_grouped_assay_table(pdf_file, page_number, assay_dicts, ocr_context, audit_path, *, known_subjects=(), warnings=None):
    from unicodedata import normalize
    from utils.compound_id_utils import resolve_compound_id_with_trace
    from utils.measurement_evidence import measurement_column, normalize_assay_units, normalize_unit, read_measurement_page, visual_measurement_reason

    subjects = dict.fromkeys(subject for values in assay_dicts.values() for subject in values)
    subjects.update(dict.fromkeys(known_subjects or ()))
    grouped_table = re.search(r"""<t[dh]\b[^>]*\bcolspan\s*=\s*["']?(?:[2-9]|[1-9][0-9]+)\b""", ocr_context, re.I)
    if ocr_context.strip() and not grouped_table:
        if _has_any_assay_records(assay_dicts) or not _extract_ocr_tables(ocr_context):
            return assay_dicts
    try:
        report = read_measurement_page(pdf_file, page_number, audit_path=audit_path)
    except Exception as exc:
        print(f"Warning: independent table read failed on page {page_number}: {exc}")
        if warnings is not None:
            warnings.append({
                'scope': 'assay_table_review',
                'page': page_number,
                'error_type': classify_exception(exc),
                'error': str(exc),
            })
        return assay_dicts

    if warnings is not None:
        warnings.extend(
            {'scope': 'assay_table_review', 'page': page_number, **error}
            for error in report.get('window_errors', ())
        )

    source_subjects = dict.fromkeys(
        row['compound_id'].strip() for row in report['records'] if row['compound_id'].strip()
    )
    def subject_key(label):
        return ''.join(normalize('NFKC', label).casefold().split())

    subjects_by_key = {}
    for subject in subjects:
        subjects_by_key.setdefault(subject_key(subject), []).append(subject)
    source_subject_keys = {subject_key(subject) for subject in source_subjects}

    def endpoint_key(name):
        return " ".join(normalize("NFKC", normalize_assay_units(name)).casefold().split())

    cells = {}
    conditioned = {}
    observed_subjects = {}
    unlinked_subjects = set()
    endpoints = set()
    unitless_endpoints = {}
    for row in report["records"]:
        subject = str(row["compound_id"]).strip()
        label_matches = subjects_by_key.get(subject_key(subject), ())
        if subject in subjects:
            linked_subject = subject
        elif len(label_matches) == 1:
            linked_subject = label_matches[0]
        elif label_matches:
            linked_subject = None
        else:
            linked_subject = resolve_compound_id_with_trace(subject, subjects).get("canonical")
        if not linked_subject:
            linked_subject = subject
            unlinked_subjects.add(subject)
        observed_subjects[linked_subject] = None
        for cell in row["observations"]:
            key = (linked_subject, endpoint_key(cell["column"]))
            cells.setdefault(key, []).append((subject, cell))
            has_conditions = bool(cell.get("conditions"))
            endpoint = endpoint_key(measurement_column({**cell, "conditions": ""})) if has_conditions else key[1]
            endpoints.add(endpoint)
            unit = normalize_unit(cell.get("unit"))
            if unit:
                suffix = endpoint_key(f"({unit})")
                unitless = endpoint.removesuffix(f" {suffix}")
                if unitless != endpoint:
                    unitless_endpoints.setdefault(unitless, set()).add(endpoint)
            if linked_subject and has_conditions:
                conditions = cell["conditions"]
                if len(subject) > 1 and any(char.isalpha() for char in subject):
                    prefix = r"\s*".join(re.escape(part) for part in subject.split())
                    shared_conditions = re.sub(rf"^{prefix}\s+", "", conditions, count=1, flags=re.I)
                    if shared_conditions != conditions:
                        cell = {**cell, "source_conditions": conditions, "conditions": shared_conditions}
                        cell["column"] = measurement_column(cell)
                qualified = conditioned.setdefault((linked_subject, endpoint), {})
                source = (cell["column"], cell.get("table_index"))
                qualified.setdefault(source, []).append(cell)
    for assay_name, values in assay_dicts.items():
        requested = endpoint_key(assay_name)
        alternatives = unitless_endpoints.get(requested, set())
        if requested not in endpoints and len(alternatives) == 1:
            requested = next(iter(alternatives))
        for subject in observed_subjects:
            variants = conditioned.get((subject, requested), {})
            verified = [
                candidates[0] for candidates in variants.values()
                if len(candidates) == 1
            ]
            if verified:
                current = _ensure_rich_assay_value(values.get(subject), assay_name)
                if subject in unlinked_subjects:
                    current['assay_match']['structure_id_supported'] = False
                current['condition_observations'] = verified
                values[subject] = current
                prefix = f'{subject}_'
                for key, value in list(values.items()):
                    if not key.startswith(prefix) or subject_key(key) in source_subject_keys:
                        continue
                    qualifier = endpoint_key(key[len(prefix):])
                    if not qualifier:
                        continue
                    for cell in verified:
                        conditions = endpoint_key(cell['conditions'])
                        if (qualifier == conditions or conditions.startswith(f'{qualifier} (')) and (
                            normalize_unit(_assay_value_field(value, 'unit')) == normalize_unit(cell['unit'])
                            and ''.join(_assay_value_field(value).split()) == ''.join(cell['value'].split())
                        ):
                            del values[key]
                            break
                continue
            readings = cells.get((subject, requested), [])
            if len(readings) != 1:
                continue
            visual_subject, evidence = readings[0]
            candidate = evidence['value']
            current = values.get(subject)
            if not candidate.strip():
                continue
            revised = _ensure_rich_assay_value(current, assay_name)
            if subject in unlinked_subjects:
                revised['assay_match']['structure_id_supported'] = False
            if revised['value'] and revised['value'] != candidate:
                revised['assay_match']['original_value'] = revised['value']
            revised['assay_match']['value_verified_by'] = 'read_measurement_table'
            revised['assay_match']['visual_header'] = evidence['header_evidence']
            revised['assay_match']['visual_row'] = evidence['evidence']
            revised['assay_match']['visual_subject'] = visual_subject
            revised['assay_match']['visual_page'] = page_number
            for field in ('table_index', 'source_region', 'source_bbox', 'source_cell'):
                revised['assay_match'].pop(f'visual_{field}', None)
                if evidence.get(field) is not None:
                    revised['assay_match'][f'visual_{field}'] = evidence[field]
            revised['value'] = candidate
            revised['unit'] = evidence['unit']
            revised['source_kind'] = evidence.get('source_kind') or revised.get('source_kind', '')
            revised['reason'] = visual_measurement_reason({**evidence, 'page': page_number})
            values[subject] = revised
    return assay_dicts


def _read_page_tables(pdf_file, page_number, assay_names, audit_path=None, warnings=None):
    from utils.measurement_evidence import read_reviewed_measurement_page, visual_measurement_reason

    requested = set(assay_names or ())
    try:
        report = read_reviewed_measurement_page(pdf_file, page_number, audit_path=audit_path,
                                       assay_names=list(assay_names or []))
    except (ModelCapacityError, PerceptionPromptNeeded):
        raise
    except Exception as exc:
        print(f"Warning: result table read failed on page {page_number}: {exc}")
        if warnings is not None:
            warnings.append({'scope': 'assay_table_review', 'page': page_number,
                             'error_type': classify_exception(exc), 'error': str(exc)})
        return None
    if warnings is not None:
        errors = report.get('window_errors', ())
        warnings.extend({'scope': 'assay_table_review', 'page': page_number, **error} for error in errors)
        failed_regions = {f"Table region {item['source_region']}: {item['error']}" for item in errors}
        warnings.extend(
            {'scope': 'assay_table_review', 'page': page_number, 'error_type': 'source_gap', 'error': gap}
            for gap in report.get('gaps', ()) if gap not in failed_regions
        )
    results = {}
    for record in report['records']:
        subject = record['compound_id']
        for cell in record['observations']:
            assigned = cell.get('assay')
            assay_name = assigned if assigned in requested else cell['column']
            header = cell.get('header_evidence') or ''
            match = {
                'compound_id_verified_by': 'read_measurement_table',
                'compound_id_verification_confidence': 'high',
                'compound_id_verification_reason': f'Identifier read from the table row on PDF page {page_number}',
                'verified_by': 'read_measurement_table',
                'verification_confidence': 'high',
                'verification_reason': header,
                'value_verified_by': 'read_measurement_table',
                'value_verification_confidence': 'high',
                'value_verification_reason': header,
                'target': assay_name,
                'candidate': header,
                'compatible': True,
                'best_requested_assay': assay_name,
                'reason': header,
                'visual_header': header,
                'visual_conditions': cell.get('conditions') or '',
                'visual_parameter': cell.get('parameter') or '',
                'visual_row': cell.get('evidence') or '',
                'visual_subject': subject,
                'visual_page': page_number,
            }
            for field in ('table_index', 'source_region', 'source_bbox', 'source_cell', 'column_index'):
                if cell.get(field) is not None:
                    match[f'visual_{field}'] = cell[field]
            if cell.get('table_caption'):
                match['visual_table_caption'] = cell['table_caption']
            current = _ensure_rich_assay_value({
                'endpoint': cell.get('endpoint') or '',
                'target': cell.get('target') or '',
                'value': cell['value'],
                'unit': cell.get('unit') or '',
                'source_kind': cell.get('source_kind') or '',
                'confidence': 'high',
                'assay_match': match,
            }, assay_name)
            current['reason'] = visual_measurement_reason(cell)
            merge_assay_results(results.setdefault(assay_name, {}), {subject: current})
    return results or None


def _apply_visual_value_review(pdf_file, page_numbers, assay_dicts, ocr_context, audit_path=None):
    if not ASSAY_VISUAL_VALUE_REVIEW_ENABLED:
        return assay_dicts
    try:
        review_payload = identify_assay_visual_review_requests(
            ocr_context=ocr_context,
            assay_dicts=assay_dicts,
            parsed_tables=_extract_ocr_tables(ocr_context),
            audit_path=audit_path,
            metadata={'scope': 'assay_visual_review_planning', 'pages': [int(page) for page in page_numbers]},
        )
    except Exception as exc:
        print(f"Warning: assay visual review planning failed for pages {page_numbers}: {exc}")
        return assay_dicts
    if not review_payload:
        return assay_dicts
    review_payload = _normalize_visual_review_payload(review_payload, assay_dicts)
    if not review_payload:
        return assay_dicts

    try:
        visual_report = _review_assay_values_with_vision(pdf_file, page_numbers, review_payload, assay_dicts, audit_path=audit_path)
    except Exception as exc:
        print(f"Warning: assay visual value review failed for pages {page_numbers}: {exc}")
        return assay_dicts

    visual_report = _downgrade_low_confidence_visual_replacements(visual_report)
    corrections = visual_report.get('corrections')
    if isinstance(corrections, list) and all(item.get('action') == 'keep' for item in corrections):
        return assay_dicts
    fallback = _apply_high_confidence_visual_corrections(assay_dicts, visual_report)
    try:
        reconciled = reconcile_assay_values_with_visual_report(
            ocr_context=ocr_context,
            assay_dicts=fallback,
            visual_report=visual_report,
            audit_path=audit_path,
            metadata={'scope': 'assay_visual_reconciliation', 'pages': [int(page) for page in page_numbers]},
        )
    except Exception as exc:
        print(f"Warning: assay visual reconciliation failed for pages {page_numbers}: {exc}")
        return fallback
    return reconciled if isinstance(reconciled, dict) and reconciled else fallback


def build_alias_resolution_context(chunk, assay_name, raw_key, raw_value):
    lines = [line.strip() for line in str(chunk or '').splitlines() if line.strip()]
    key_text = str(raw_key or '').strip()
    value_text = _assay_value_field(raw_value, 'value')
    unit_text = _assay_value_field(raw_value, 'unit')
    method_text = _assay_value_field(raw_value, 'method')
    matched_indices = []

    for idx, line in enumerate(lines):
        line_low = line.lower()
        key_hit = False
        value_hit = False
        if key_text:
            if len(key_text) <= 4:
                key_hit = (
                    f'| {key_text} |' in f' {line} '
                    or f'({key_text})' in line
                    or line.startswith(f'{key_text} ')
                    or line.endswith(f' {key_text}')
                )
            else:
                key_hit = key_text.lower() in line_low
        if value_text:
            value_hit = value_text.lower() in line_low
        if key_hit or value_hit:
            matched_indices.append(idx)
            if len(matched_indices) >= 2:
                break

    context_lines = []
    if matched_indices:
        seen = set()
        for idx in matched_indices:
            for offset in (-1, 0, 1):
                line_idx = idx + offset
                if 0 <= line_idx < len(lines) and line_idx not in seen:
                    seen.add(line_idx)
                    context_lines.append(lines[line_idx])
    else:
        context_lines = lines[:8]

    context_text = '\n'.join(context_lines[:8])
    return (
        f"Assay: {assay_name}\n"
        f"Observed raw key: {key_text}\n"
        f"Observed value: {value_text}\n"
        f"Observed unit: {unit_text}\n"
        f"Observed method: {method_text}\n"
        f"Local chunk context:\n{context_text}"
    )


def _write_assay_page_contents_snapshot(output_dir, assay_page_start, content_list):
    snapshot_path = os.path.join(output_dir, 'assay_page_contents.json')
    pages = {}
    try:
        with open(snapshot_path, 'r', encoding='utf-8') as handle:
            pages = json.load(handle)
    except (OSError, ValueError):
        pages = {}
    changed = False
    for offset, content in enumerate(content_list or []):
        page = int(assay_page_start) + offset
        text = str(content or '')
        if pages.get(str(page)) != text:
            pages[str(page)] = text
            changed = True
    if not changed:
        return
    try:
        with open(snapshot_path, 'w', encoding='utf-8') as handle:
            json.dump(pages, handle, ensure_ascii=False, indent=1)
    except OSError as exc:
        print(f"Warning: could not write assay page contents snapshot: {exc}")


def _build_assay_page_cache_key(pdf_file, assay_page_start, assay_page_end, lang):
    stat = os.stat(pdf_file)
    return (
        os.path.abspath(pdf_file),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(assay_page_start),
        int(assay_page_end),
        str(lang or '').strip().lower(),
    )


def _get_cached_assay_page_contents(cache_key):
    if not ASSAY_PAGE_TEXT_CACHE_ENABLED:
        return None
    with _ASSAY_PAGE_CONTENT_CACHE_LOCK:
        cached = _ASSAY_PAGE_CONTENT_CACHE.get(cache_key)
        if cached is None:
            return None
        _ASSAY_PAGE_CONTENT_CACHE.move_to_end(cache_key)
        return list(cached)


def _set_cached_assay_page_contents(cache_key, content_list):
    if not ASSAY_PAGE_TEXT_CACHE_ENABLED:
        return
    with _ASSAY_PAGE_CONTENT_CACHE_LOCK:
        _ASSAY_PAGE_CONTENT_CACHE[cache_key] = list(content_list)
        _ASSAY_PAGE_CONTENT_CACHE.move_to_end(cache_key)
        while len(_ASSAY_PAGE_CONTENT_CACHE) > ASSAY_PAGE_TEXT_CACHE_MAX_ENTRIES:
            _ASSAY_PAGE_CONTENT_CACHE.popitem(last=False)


def _normalize_multi_assay_payload(payload, assay_names):
    normalized = {assay_name: {} for assay_name in assay_names}
    if not isinstance(payload, dict):
        return normalized
    for assay_name in assay_names:
        assay_payload = payload.get(assay_name, {})
        if not isinstance(assay_payload, dict):
            normalized[assay_name] = {}
            continue
        assay_values = {}
        for raw_key, raw_value in assay_payload.items():
            compound_id = str(raw_key or '').strip()
            if isinstance(raw_value, dict):
                value = _ensure_rich_assay_value(raw_value, assay_name)
                if compound_id and value['value']:
                    assay_values[compound_id] = value
                continue
            assay_value = '' if raw_value is None else str(raw_value).strip()
            if compound_id and assay_value:
                assay_values[compound_id] = assay_value
        normalized[assay_name] = assay_values
    return normalized


class AssayOCRPageError(RuntimeError):
    def __init__(self, message, *, failed_pages=None):
        super().__init__(message)
        self.failed_pages = failed_pages or {}


def load_assay_page_contents(
    pdf_file,
    assay_page_start,
    assay_page_end,
    output_dir,
    lang=DEFAULT_OCR_LANG,
    progress_callback=None,
    page_list=None,
    *,
    warnings=None,
    check_cancel=None,
):
    requested_pages = [int(page) for page in page_list] if page_list else list(range(assay_page_start, assay_page_end + 1))
    total_pages = len(requested_pages)

    class _PaddleOCRBatchError(RuntimeError):
        pass

    def report_progress(current: int, total: int, message: str) -> None:
        if progress_callback:
            try:
                progress_callback(current, total, message)
            except TypeError:
                progress_callback(message)

    cache_key = None
    if total_pages <= ASSAY_PAGE_TEXT_CACHE_MAX_PAGES:
        try:
            cache_key = (*_build_assay_page_cache_key(pdf_file, assay_page_start, assay_page_end, lang), tuple(requested_pages))
            cached = _get_cached_assay_page_contents(cache_key)
            if cached is not None and all(
                os.path.isfile(os.path.join(output_dir, 'assay_layout', f'{page}.json')) for page in requested_pages
            ):
                report_progress(0, total_pages, f"Reusing OCR for pages {assay_page_start}-{assay_page_end}")
                return cached
        except OSError:
            cache_key = None

    if not PADDLEOCR_SERVER_URL:
        raise RuntimeError("PaddleOCR server URL not configured. Set PADDLEOCR_SERVER_URL in constants.py.")

    document_key = file_sha256(pdf_file)
    failed_pages = {}

    def fetch_page_markdowns(page_numbers):
        if check_cancel:
            check_cancel()
        page_numbers = [int(page) for page in page_numbers]
        page_start = page_numbers[0]
        page_end = page_numbers[-1]
        report_progress(0, total_pages, f"Running OCR for pages {page_start}-{page_end}")
        try:
            payload = request_pdf_to_markdown(
                pdf_file,
                page_start,
                page_end,
                lang,
                True,
                PADDLEOCR_SERVER_URL,
                document_key=document_key,
                page_number_offset=0,
                timeout_seconds=600,
                check_cancel=check_cancel,
            )
            content_list = extract_page_markdowns(payload, page_numbers)
            if not content_list:
                raise _PaddleOCRBatchError(
                    f"PaddleOCR returned empty markdown for pages {page_start}-{page_end}."
                )
            if len(content_list) != len(page_numbers):
                raise _PaddleOCRBatchError(
                    f"PaddleOCR page split mismatch for pages {page_start}-{page_end}: "
                    f"expected {len(page_numbers)}, got {len(content_list)}."
                )
            save_page_layouts(payload, page_numbers, output_dir)
            saved_images, undecodable = extract_page_images(
                payload, page_numbers, os.path.join(output_dir, 'imgs'))
            if saved_images and warnings is not None:
                warnings.append({
                    "scope": "assay_page_images",
                    "message": f"saved chart crops for pages {sorted(saved_images)}",
                })
            if undecodable and warnings is not None:
                warnings.append({
                    "scope": "assay_page_images",
                    "message": "undecodable chart crops: " + ", ".join(undecodable),
                })
            return content_list
        except (requests.RequestException, ValueError, OcrJobError, _PaddleOCRBatchError) as exc:
            if len(page_numbers) > 1:
                midpoint = max(1, len(page_numbers) // 2)
                left_pages = page_numbers[:midpoint]
                right_pages = page_numbers[midpoint:]
                print(
                    f"Warning: PaddleOCR failed for pages {page_start}-{page_end}; "
                    f"retrying as {left_pages[0]}-{left_pages[-1]} and {right_pages[0]}-{right_pages[-1]}."
                )
                left_content = fetch_page_markdowns(left_pages)
                right_content = fetch_page_markdowns(right_pages)
                return left_content + right_content
            if isinstance(exc, (requests.RequestException, OcrJobError)) and (
                single_page_attempts.get(page_start, 0) < ASSAY_OCR_SINGLE_PAGE_RETRIES
            ):
                single_page_attempts[page_start] = single_page_attempts.get(page_start, 0) + 1
                delay = ASSAY_OCR_SINGLE_PAGE_RETRY_DELAY_SECONDS * single_page_attempts[page_start]
                print(
                    f"Warning: PaddleOCR failed for page {page_start} "
                    f"({exc}); retrying in {delay}s"
                )
                wait_for_ocr_retry(delay, check_cancel)
                return fetch_page_markdowns(page_numbers)
            failed_pages[page_start] = exc
            print(f"Warning: PaddleOCR could not read page {page_start}: {exc}")
            return [""]

    single_page_attempts = {}
    content_list = []
    chunk_size = 3
    batch = []
    for page in requested_pages:
        if batch and (len(batch) == chunk_size or page != batch[-1] + 1):
            content_list.extend(fetch_page_markdowns(batch))
            batch = []
        batch.append(page)
    if batch:
        content_list.extend(fetch_page_markdowns(batch))

    if failed_pages:
        if warnings is None:
            raise AssayOCRPageError(
                f"PaddleOCR could not read pages {sorted(failed_pages)}",
                failed_pages={page: type(error).__name__ for page, error in failed_pages.items()},
            )
        warnings.extend(
            {'scope': 'assay_ocr', 'page': page, 'error_type': classify_exception(error), 'error': str(error)}
            for page, error in failed_pages.items()
        )
    elif cache_key is not None and len(content_list) <= ASSAY_PAGE_TEXT_CACHE_MAX_PAGES:
        _set_cached_assay_page_contents(cache_key, content_list)
    return content_list


def _from_another_table(previous, value):
    if not isinstance(previous, dict) or not isinstance(value, dict):
        return False
    before, after = previous.get('assay_match') or {}, value.get('assay_match') or {}
    if not before.get('visual_table_caption') or not after.get('visual_table_caption'):
        return False
    return previous.get('value') != value.get('value') and (
        before.get('visual_table_caption') != after.get('visual_table_caption')
        or before.get('visual_page') != after.get('visual_page'))


def _table_observation(assay_name, value, caption=''):
    match = value.get('assay_match') or {}
    qualifier = str(match.get('visual_parameter') or '').strip() or caption
    return {
        'column': f'{assay_name} · {qualifier}' if qualifier else assay_name,
        'qualifier': qualifier,
        'conditions': caption,
        'value': value.get('value', ''),
        'unit': value.get('unit', ''),
        'endpoint': value.get('endpoint', ''),
        'target': value.get('target', ''),
        'source_kind': value.get('source_kind', ''),
        'page': match.get('visual_page'),
        'table_index': match.get('visual_table_index'),
        'table_caption': match.get('visual_table_caption') or '',
        'source_cell': match.get('visual_source_cell'),
        'header_evidence': match.get('visual_header', ''),
        'evidence': match.get('visual_row', ''),
    }


def merge_assay_results(target, incoming):
    for subject, value in incoming.items():
        previous = target.get(subject)
        if isinstance(previous, dict) and isinstance(value, dict):
            before = previous.get('assay_match') or {}
            after = value.get('assay_match') or {}
            if before.get('visual_source_cell') and after.get('visual_source_cell') and not _from_another_table(previous, value):
                name = before.get('best_requested_assay')
                if name and name == after.get('best_requested_assay'):
                    existing = previous.get('condition_observations') or [_table_observation(name, previous)]
                    incoming_cells = value.get('condition_observations') or [_table_observation(name, value)]
                    target[subject] = {**previous, 'condition_observations': [
                        *existing, *(cell for cell in incoming_cells if cell not in existing),
                    ]}
                    continue
        if _from_another_table(previous, value):
            name = (previous.get('assay_match') or {}).get('best_requested_assay') or ''
            earlier = list(previous.get('condition_observations') or [_table_observation(name, previous)])
            caption = (value.get('assay_match') or {}).get('visual_table_caption') or ''
            target[subject] = {**previous, 'condition_observations': [
                *earlier, _table_observation(name, value, caption)]}
            continue
        earlier = previous.get('condition_observations') if isinstance(previous, dict) else None
        if not earlier:
            target[subject] = value
            continue
        later = value.get('condition_observations') if isinstance(value, dict) else None
        if not later:
            continue
        observations = list(earlier)
        for cell in later:
            if cell not in observations:
                observations.append(cell)
        target[subject] = {**value, 'condition_observations': observations}


ASSAY_FAILURE_SCOPES = frozenset({"page_assay", "chunk", "page", "assay_table_review", "assay_ocr"})


def record_assay_warnings(output_dir, warnings, assay_dicts, collected_warnings=None):
    if collected_warnings is not None:
        collected_warnings.extend(warnings)
        return
    if not warnings:
        return
    warnings_path = os.path.join(output_dir, 'assay_extraction_warnings.json')
    write_json_file(warnings_path, warnings)
    failures = [
        warning for warning in warnings
        if warning.get('scope') in ASSAY_FAILURE_SCOPES
    ]
    if failures and not _has_any_assay_records(assay_dicts):
        raise RuntimeError(f"Assay extraction produced no records after model errors: {failures[0]['error']}")


def assay_artifact_stems(assay_names):
    stems = {name: name.replace(' ', '_').replace('/', '_') for name in assay_names}
    counts = Counter(stems.values())
    occupied = set(stems.values())
    for name in sorted(stems):
        stem = stems[name]
        if counts[stem] == 1:
            continue
        index = 1
        while f'{stem}_{index}' in occupied:
            index += 1
        distinct = f'{stem}_{index}'
        stems[name] = distinct
        occupied.add(distinct)
    return stems


def extract_activity_data_multi(
    pdf_file,
    assay_page_start,
    assay_page_end,
    assay_names,
    compound_id_list,
    output_dir,
    pages_per_chunk=3,
    lang=DEFAULT_OCR_LANG,
    progress_callback=None,
    structure_records=None,
    *,
    collected_warnings=None,
    check_cancel=None,
):
    from utils.measurement_evidence import unique_assay_names

    assay_names = unique_assay_names(str(name).strip() for name in (assay_names or []) if str(name).strip())
    by_page = not assay_names or ASSAY_EXTRACTION_MODE in {'per_assay_page', 'page_assay', 'single_assay_page'}

    total_pages = assay_page_end - assay_page_start + 1
    assay_dicts: Dict[str, Dict[str, str]] = {assay_name: {} for assay_name in assay_names}

    def report_progress(current: int, total: int, message: str) -> None:
        if progress_callback:
            try:
                progress_callback(current, total, message)
            except TypeError:
                progress_callback(message)

    report_progress(0, total_pages, f"Extracting assays from pages {assay_page_start}-{assay_page_end}")

    extraction_warnings = []
    content_list = load_assay_page_contents(
        pdf_file=pdf_file,
        assay_page_start=assay_page_start,
        assay_page_end=assay_page_end,
        output_dir=output_dir,
        lang=lang,
        progress_callback=progress_callback,
        warnings=extraction_warnings,
        check_cancel=check_cancel,
    )

    _write_assay_page_contents_snapshot(output_dir, assay_page_start, content_list)

    chunk_count = (len(content_list) + pages_per_chunk - 1) // max(1, pages_per_chunk)
    if by_page:
        report_progress(0, total_pages, f"Extracting {len(assay_names)} assays across {total_pages} pages")
        print(f"Reading indexed measurements from {len(content_list)} pages.")
    else:
        report_progress(0, total_pages, f"Extracting assays in {chunk_count} page groups")
        print(f"Total {chunk_count} shared chunks to process for {len(assay_names)} assays.")
    model_audit_path = os.path.join(output_dir, 'model_calls.jsonl')

    if by_page:
        subjects = list(compound_id_list or [])
        official = {normalize_compound_id_text(name) for name in subjects}
        for offset, page_content in enumerate(content_list):
            if check_cancel:
                check_cancel()
            page_number = assay_page_start + offset
            report_progress(offset, total_pages, f"Reading measurements on page {page_number}")
            tables = _read_page_tables(
                pdf_file, page_number, assay_names, model_audit_path, extraction_warnings)
            for name, values in (tables or {}).items():
                contexts = {
                    key: build_alias_resolution_context(page_content, name, key, value)
                    for key, value in values.items()
                }
                records = remap_assay_dict_to_official_ids(
                    values, subjects, resolver_fn=resolve_compound_id_alias,
                    context_by_key=contexts, preserve_unresolved=True,
                )
                for subject, value in records.items():
                    value['source_page'] = page_number
                    if normalize_compound_id_text(subject) not in official:
                        value['assay_match']['structure_id_supported'] = False
                merge_assay_results(assay_dicts.setdefault(name, {}), records)
            report_progress(offset + 1, total_pages, f"Read measurements on page {page_number}")

        record_assay_warnings(output_dir, extraction_warnings, assay_dicts, collected_warnings)

        report_progress(total_pages, total_pages, "Assay extraction finished")
        return assay_dicts

    for idx, start in enumerate(range(0, len(content_list), pages_per_chunk), 1):
        chunk_pages = content_list[start:start + pages_per_chunk]
        first_page = assay_page_start + start
        chunk_page_numbers = list(range(first_page, first_page + len(chunk_pages)))
        chunk = "\n\n".join(chunk_pages)
        report_progress(start, total_pages, f"Processing assay page group {idx} of {chunk_count}")
        print(f"Processing shared chunk {idx}/{chunk_count}...")

        chunk_multi_assay_dict = {}
        try:
            if chunk.strip():
                model_chunk = _build_assay_model_content(chunk)
                chunk_candidate_ids = _build_page_candidate_compound_ids(
                    chunk,
                    compound_id_list,
                    max_candidates=ASSAY_EXTRACTION_MAX_PAGE_CANDIDATE_IDS,
                )
                chunk_multi_assay_dict = content_to_multi_assay_dict(
                    model_chunk,
                    assay_names,
                    compound_id_list=chunk_candidate_ids or compound_id_list,
                    retry=ASSAY_EXTRACTION_LLM_MAX_RETRIES,
                    timeout_seconds=ASSAY_EXTRACTION_LLM_TIMEOUT_SECONDS,
                    audit_path=model_audit_path,
                    metadata={
                        'scope': 'chunk',
                        'chunk_index': idx,
                        'pages': chunk_page_numbers,
                        'chunk_chars': len(str(chunk or '')),
                        'model_chunk_chars': len(str(model_chunk or '')),
                    },
                )
        except Exception as exc:
            if len(chunk_pages) <= 1 or isinstance(exc, ModelCapacityError):
                print(f"Warning: shared assay chunk {idx}/{chunk_count} failed: {exc}")
                extraction_warnings.append({
                    'scope': 'chunk',
                    'chunk_index': idx,
                    'pages': chunk_page_numbers,
                    'error_type': classify_exception(exc),
                    'error': str(exc),
                })
            else:
                print(
                    f"Warning: shared assay chunk {idx}/{chunk_count} failed: {exc}; "
                    "retrying page-by-page."
                )
                extraction_warnings.append({
                    'scope': 'chunk_retry',
                    'chunk_index': idx,
                    'pages': chunk_page_numbers,
                    'error_type': classify_exception(exc),
                    'error': str(exc),
                    'action': 'retrying page-by-page',
                })
                chunk_multi_assay_dict = {assay_name: {} for assay_name in assay_names}
                for page_offset, (page_number, page_content) in enumerate(zip(chunk_page_numbers, chunk_pages)):
                    if not page_content.strip():
                        continue
                    try:
                        model_page_content = _build_assay_model_content(page_content)
                        page_retry_candidate_ids = _build_page_candidate_compound_ids(
                            page_content,
                            compound_id_list,
                            max_candidates=ASSAY_EXTRACTION_MAX_PAGE_CANDIDATE_IDS,
                        )
                        page_result = content_to_multi_assay_dict(
                            model_page_content,
                            assay_names,
                            compound_id_list=page_retry_candidate_ids or compound_id_list,
                            retry=ASSAY_EXTRACTION_LLM_MAX_RETRIES,
                            timeout_seconds=ASSAY_EXTRACTION_LLM_TIMEOUT_SECONDS,
                            audit_path=model_audit_path,
                            metadata={
                                'scope': 'page_retry',
                                'chunk_index': idx,
                                'page': page_number,
                                'page_chars': len(str(page_content or '')),
                                'model_page_chars': len(str(model_page_content or '')),
                            },
                        )
                        page_result = _normalize_multi_assay_payload(page_result, assay_names)
                        for assay_name, assay_payload in page_result.items():
                            if assay_payload:
                                chunk_multi_assay_dict.setdefault(assay_name, {}).update(assay_payload)
                    except Exception as page_exc:
                        print(f"Warning: shared assay page {page_number} failed: {page_exc}")
                        extraction_warnings.append({
                            'scope': 'page',
                            'chunk_index': idx,
                            'page': page_number,
                            'pages': chunk_page_numbers[page_offset:] if isinstance(page_exc, ModelCapacityError) else [page_number],
                            'error_type': classify_exception(page_exc),
                            'error': str(page_exc),
                        })
                        if isinstance(page_exc, ModelCapacityError):
                            break
                        continue

        normalized_chunk = _normalize_multi_assay_payload(chunk_multi_assay_dict, assay_names)
        if _has_any_assay_records(normalized_chunk):
            normalized_chunk = _apply_visual_value_review(
                pdf_file=pdf_file,
                page_numbers=chunk_page_numbers,
                assay_dicts=normalized_chunk,
                ocr_context=chunk,
                audit_path=model_audit_path,
            )

        if ASSAY_VISUAL_VALUE_REVIEW_ENABLED:
            if len(chunk_page_numbers) == 1:
                normalized_chunk = _check_grouped_assay_table(
                    pdf_file, chunk_page_numbers[0], normalized_chunk, chunk, model_audit_path,
                    known_subjects=compound_id_list, warnings=extraction_warnings,
                )
            else:
                has_text_results = _has_any_assay_records(normalized_chunk)
                for offset, page_number in enumerate(chunk_page_numbers, start):
                    if has_text_results and content_list[offset].strip():
                        continue
                    page_results = _check_grouped_assay_table(
                        pdf_file, page_number, {name: {} for name in assay_names},
                        content_list[offset], model_audit_path,
                        known_subjects=compound_id_list, warnings=extraction_warnings,
                    )
                    for name, records in page_results.items():
                        merge_assay_results(normalized_chunk[name], records)

        if not _has_any_assay_records(normalized_chunk):
            print(f"Shared chunk {idx}/{chunk_count} produced no assay records.")
            continue

        for assay_name in assay_names:
            chunk_assay_dict = normalized_chunk.get(assay_name, {}) or {}
            if not chunk_assay_dict:
                continue
            context_by_key = {
                raw_key: build_alias_resolution_context(chunk, assay_name, raw_key, raw_value)
                for raw_key, raw_value in chunk_assay_dict.items()
            }
            chunk_assay_dict = remap_assay_dict_to_official_ids(
                chunk_assay_dict,
                compound_id_list,
                resolver_fn=resolve_compound_id_alias,
                context_by_key=context_by_key,
                preserve_unresolved=True,
            )
            if len(chunk_page_numbers) == 1:
                for value in chunk_assay_dict.values():
                    if isinstance(value, dict):
                        value.setdefault("source_page", chunk_page_numbers[0])
            merge_assay_results(assay_dicts[assay_name], chunk_assay_dict)

    record_assay_warnings(output_dir, extraction_warnings, assay_dicts, collected_warnings)

    report_progress(total_pages, total_pages, "Assay extraction finished")
    return assay_dicts

