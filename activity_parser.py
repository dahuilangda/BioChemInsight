import os
import sys
import json
import re
import tempfile
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from threading import Lock
from typing import Dict, Optional

import requests

from utils.paddleocr_client import (
    OcrJobError,
    extract_page_images,
    extract_page_markdowns,
    request_pdf_to_markdown,
    wait_for_ocr_retry,
)
from utils.llm_utils import (
    build_review_assay_values_prompt,
    content_to_dict,
    content_to_multi_assay_dict,
    identify_assay_visual_review_requests,
    parse_review_assay_values_payload,
    plan_assay_extraction_context,
    reconcile_assay_values_with_visual_report,
    resolve_compound_id_alias,
    route_assays_for_content,
    run_vision_json_task,
    text_model_capacity,
)
from utils import perception_provider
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
# Upper bound on signal-bearing pages per assay planner call; the remainder
# is sampled deterministically (first/last/evenly spaced) to bound the prompt.
ASSAY_PLANNER_MAX_PAGES = max(0, int(getattr(constants, 'ASSAY_PLANNER_MAX_PAGES', 48)))
# Single-page OCR retries: the shared service stalls transiently; remaining
# failures abort the assay stage loudly instead of recording blank text.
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
ASSAY_CHUNK_WORKERS = max(1, int(getattr(constants, 'ASSAY_CHUNK_WORKERS', 3)))
ASSAY_EXTRACTION_MODE = str(getattr(constants, 'ASSAY_EXTRACTION_MODE', 'per_assay_page') or 'per_assay_page').strip().lower()
ASSAY_EXTRACTION_MAX_PAGE_CANDIDATE_IDS = max(
    16,
    int(getattr(constants, 'ASSAY_EXTRACTION_MAX_PAGE_CANDIDATE_IDS', 96) or 96),
)
ASSAY_EXTRACTION_MAX_MODEL_CONTENT_CHARS = max(
    2000,
    int(getattr(constants, 'ASSAY_EXTRACTION_MAX_MODEL_CONTENT_CHARS', 12000) or 12000),
)
ASSAY_EXTRACTION_CHUNK_HEADER_LINES = max(
    0,
    int(getattr(constants, 'ASSAY_EXTRACTION_CHUNK_HEADER_LINES', 8) or 8),
)
ASSAY_EXTRACTION_MAX_TABLE_ROWS_PER_CHUNK = max(
    0,
    int(getattr(constants, 'ASSAY_EXTRACTION_MAX_TABLE_ROWS_PER_CHUNK', 12) or 12),
)
ASSAY_EXTRACTION_DOCUMENT_CONTEXT_CHARS = max(
    0,
    int(getattr(constants, 'ASSAY_EXTRACTION_DOCUMENT_CONTEXT_CHARS', 3000) or 3000),
)
ASSAY_EXTRACTION_CONTINUATION_CONTEXT_PAGES = max(
    0,
    int(getattr(constants, 'ASSAY_EXTRACTION_CONTINUATION_CONTEXT_PAGES', 1) or 1),
)
ASSAY_EXTRACTION_CONTINUATION_CONTEXT_CHARS = max(
    0,
    int(getattr(constants, 'ASSAY_EXTRACTION_CONTINUATION_CONTEXT_CHARS', 1800) or 1800),
)
ASSAY_EXTRACTION_STICKY_TABLE_HEADER_CONTEXT_CHARS = max(
    0,
    int(getattr(constants, 'ASSAY_EXTRACTION_STICKY_TABLE_HEADER_CONTEXT_CHARS', 1200) or 1200),
)


_ASSAY_PAGE_CONTENT_CACHE = OrderedDict()
_ASSAY_PAGE_CONTENT_CACHE_LOCK = Lock()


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


def _split_long_assay_line(line, max_chars):
    line = str(line or '')
    if len(line) <= max_chars:
        return [line]

    if '|' in line:
        return [line]

    return _split_long_assay_text(line, max_chars)


def _split_long_assay_text(text, max_chars):
    text = str(text or '')
    if len(text) <= max_chars:
        return [text] if text else []

    sentence_units = [
        unit
        for unit in re.split(r'(?<=[。！？.!?])\s+', text)
        if unit
    ]
    if len(sentence_units) <= 1:
        sentence_units = [
            unit
            for unit in re.split(r'(?<=[;；])\s*', text)
            if unit
        ]
    if len(sentence_units) <= 1:
        sentence_units = [part for part in re.split(r'(\s+)', text) if part]

    chunks = []
    current = ''
    for unit in sentence_units:
        if len(unit) > max_chars:
            if current:
                chunks.append(current.rstrip())
                current = ''
            chunks.extend(_split_oversized_text_unit(unit, max_chars))
            continue
        separator = '' if not current or unit.isspace() or current.endswith((' ', '\n')) else ' '
        candidate = f"{current}{separator}{unit}" if current else unit
        if current and len(candidate) > max_chars:
            chunks.append(current.rstrip())
            current = unit
        else:
            current = candidate
    if current:
        chunks.append(current.rstrip())
    return [chunk for chunk in chunks if chunk] or [text]


def _split_oversized_text_unit(text, max_chars):
    text = str(text or '')
    if len(text) <= max_chars:
        return [text] if text else []
    parts = [part for part in re.split(r'(\s+)', text) if part]

    if len(parts) <= 1:
        return [text[index:index + max_chars] for index in range(0, len(text), max_chars)]

    chunks = []
    current = ''
    for part in parts:
        if len(part) > max_chars:
            if current:
                chunks.append(current)
                current = ''
            chunks.extend(part[index:index + max_chars] for index in range(0, len(part), max_chars))
            continue
        if current and len(current) + len(part) > max_chars:
            chunks.append(current)
            current = part
        else:
            current += part
    if current:
        chunks.append(current)
    return chunks or [text]


def _is_assay_table_line(line):
    stripped = str(line or '').strip()
    if not stripped:
        return False
    return stripped.count('|') >= 2 and not stripped.startswith(('#', '* '))


def _pipe_table_cells(line):
    stripped = str(line or '').strip()
    if stripped.startswith('|') and stripped.endswith('|'):
        stripped = stripped[1:-1]
    return [cell.strip() for cell in stripped.split('|')]


def _is_pipe_table_delimiter(line):
    cells = _pipe_table_cells(line)
    return bool(cells) and all(re.fullmatch(r':?-{2,}:?', cell or '') for cell in cells)


def _is_html_table_start(line):
    return bool(re.search(r'<table\b', str(line or ''), flags=re.IGNORECASE))


def _is_html_table_end(line):
    return bool(re.search(r'</table\s*>', str(line or ''), flags=re.IGNORECASE))


def _is_probable_table_header(line):
    text = str(line or '').lower()
    text_no_space = re.sub(r'\s+', '', text)
    return any(token in text for token in (
        'example',
        'compound',
        'formula',
        'id',
        'no.',
        'tr-fret',
        'ec50',
        'ic50',
        'assay',
        'activity',
        'inhibition',
        '实施例',
        '化合物',
        '编号',
    )) or any(token in text_no_space for token in (
        'ec50',
        'ic50',
        'ed50',
        'ki',
        'kd',
    ))


def _is_probable_table_data_row(line):
    cells = [cell for cell in _pipe_table_cells(line) if cell]
    if len(cells) < 2:
        return False
    first_cell = cells[0]
    if re.fullmatch(r'(?:[A-Za-z]{0,4}\s*)?\d+[A-Za-z]?(?:[-–]\d+[A-Za-z]?)?', first_cell):
        return True
    return any(
        re.search(r'(?:[<>~=≤≥]?\s*)?\d+(?:\.\d+)?\s*(?:nM|uM|µM|mM|%|ng/mL|ug/mL|µg/mL)\b', cell, flags=re.IGNORECASE)
        for cell in cells[1:]
    )


def _is_valid_pipe_table_block(block_lines):
    table_lines = [line for line in block_lines if _is_assay_table_line(line)]
    if len(table_lines) < 2:
        return False
    cell_counts = [len(_pipe_table_cells(line)) for line in table_lines if not _is_pipe_table_delimiter(line)]
    if not cell_counts or max(cell_counts) < 2:
        return False
    common_count = max(set(cell_counts), key=cell_counts.count)
    consistent = sum(1 for count in cell_counts if count == common_count) >= max(2, len(cell_counts) // 2)
    has_delimiter = any(_is_pipe_table_delimiter(line) for line in table_lines[:3])
    if has_delimiter:
        return consistent
    if not consistent or len(table_lines) < 3:
        return False
    data_row_count = sum(1 for line in table_lines if _is_probable_table_data_row(line))
    return _is_probable_table_header(table_lines[0]) or data_row_count >= 2


def _append_text_blocks(blocks, text_lines):
    current = []
    for line in text_lines:
        if str(line or '').strip():
            current.append(line)
            continue
        if current:
            blocks.append({'type': 'text', 'lines': current})
            current = []
    if current:
        blocks.append({'type': 'text', 'lines': current})


def _build_assay_content_blocks(lines):
    blocks = []
    text_buffer = []
    index = 0
    while index < len(lines):
        line = lines[index]

        if _is_html_table_start(line):
            _append_text_blocks(blocks, text_buffer)
            text_buffer = []
            table_lines = [line]
            index += 1
            while index < len(lines):
                table_lines.append(lines[index])
                if _is_html_table_end(lines[index]):
                    index += 1
                    break
                index += 1
            blocks.append({'type': 'html_table', 'lines': table_lines})
            continue

        if _is_assay_table_line(line):
            candidate = []
            while index < len(lines) and _is_assay_table_line(lines[index]):
                candidate.append(lines[index])
                index += 1
            if _is_valid_pipe_table_block(candidate):
                _append_text_blocks(blocks, text_buffer)
                text_buffer = []
                blocks.append({'type': 'pipe_table', 'lines': candidate})
            else:
                text_buffer.extend(candidate)
            continue

        text_buffer.append(line)
        index += 1

    _append_text_blocks(blocks, text_buffer)
    return blocks


def _split_text_block_for_model(lines, max_chars):
    text = '\n'.join(lines).strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks = []
    current = []
    current_len = 0
    for part in _split_long_assay_text(text, max_chars):
        for line in str(part).splitlines() or [str(part)]:
            line_len = len(line) + 1
            if current and current_len + line_len > max_chars:
                chunks.append('\n'.join(current).strip())
                current = []
                current_len = 0
            current.append(line)
            current_len += line_len
    if current:
        chunks.append('\n'.join(current).strip())
    return [chunk for chunk in chunks if chunk]


def _pipe_table_header_lines(table_lines):
    delimiter_index = next(
        (idx for idx, line in enumerate(table_lines[:3]) if _is_pipe_table_delimiter(line)),
        None,
    )
    if delimiter_index is not None:
        return table_lines[: delimiter_index + 1]
    if table_lines and _is_probable_table_header(table_lines[0]):
        return [table_lines[0]]
    return []


def _split_pipe_table_block_for_model(lines, max_chars):
    table_lines = [str(line) for line in lines if str(line or '').strip()]
    if not table_lines:
        return []
    table_text = '\n'.join(table_lines).strip()
    row_limit = ASSAY_EXTRACTION_MAX_TABLE_ROWS_PER_CHUNK
    if len(table_text) <= max_chars and (row_limit <= 0 or len(table_lines) <= row_limit):
        return [table_text]

    header_lines = _pipe_table_header_lines(table_lines)
    rows = table_lines[len(header_lines):] if header_lines else table_lines
    chunks = []
    current = list(header_lines)
    current_len = sum(len(line) + 1 for line in current)
    min_payload_rows = 1 if header_lines else 0

    for row in rows:
        row_len = len(row) + 1
        if (
            len(current) > len(header_lines) + min_payload_rows - 1
            and (
                current_len + row_len > max_chars
                or (row_limit > 0 and len(current) - len(header_lines) >= row_limit)
            )
        ):
            chunks.append('\n'.join(current).strip())
            current = list(header_lines)
            current_len = sum(len(line) + 1 for line in current)
        current.append(row)
        current_len += row_len

    if len(current) > len(header_lines) or current:
        chunks.append('\n'.join(current).strip())
    return [chunk for chunk in chunks if chunk]


def _html_table_rowspan(row, remaining):
    spans = re.findall(
        r"""<(?:td|th)\b[^>]*?\srowspan\s*=\s*["']?(\d+)""",
        row,
        flags=re.IGNORECASE,
    )
    if '0' in spans:
        return float('inf')
    return max(max(0, remaining - 1), max(map(int, spans), default=1) - 1)


def _split_html_table_block_for_model(lines, max_chars):
    table_text = '\n'.join(str(line) for line in lines if str(line or '').strip()).strip()
    if not table_text:
        return []

    row_matches = list(re.finditer(r'<tr\b.*?</tr\s*>', table_text, flags=re.IGNORECASE | re.DOTALL))
    if not row_matches:
        return [table_text]
    row_limit = ASSAY_EXTRACTION_MAX_TABLE_ROWS_PER_CHUNK
    if len(table_text) <= max_chars and (row_limit <= 0 or len(row_matches) <= row_limit):
        return [table_text]

    prefix = table_text[: row_matches[0].start()]
    suffix = table_text[row_matches[-1].end():]
    rows = [match.group(0) for match in row_matches]
    gaps = [
        table_text[previous.end():following.start()]
        for previous, following in zip(row_matches, row_matches[1:])
    ]
    header_end = 0
    if re.search(r'<thead\b', prefix, flags=re.IGNORECASE):
        header_end = next(
            (index + 1 for index, gap in enumerate(gaps) if re.search(r'</thead\s*>', gap, flags=re.IGNORECASE)),
            len(rows),
        )
    else:
        for row in rows:
            if not re.search(r'<th\b', row, flags=re.IGNORECASE) or re.search(r'<td\b', row, flags=re.IGNORECASE):
                break
            header_end += 1
        if not header_end and _is_probable_table_header(re.sub(r'<[^>]+>', ' ', rows[0])):
            header_end = 1

    if header_end == len(rows):
        return [table_text]
    header_gap = header_end - 1
    if any(gap.strip() for index, gap in enumerate(gaps) if index != header_gap):
        return [table_text]
    header_rows = rows[:header_end]
    if header_rows:
        prefix += ''.join(header_rows) + gaps[header_gap]

    rowspan = 0
    for row in header_rows:
        rowspan = _html_table_rowspan(row, rowspan)
    if rowspan:
        return [table_text]

    chunks = []
    current_rows = []
    base_len = len(prefix) + len(suffix)
    current_len = base_len

    for row in rows[header_end:]:
        row_len = len(row)
        if (
            not rowspan
            and current_rows
            and (
                current_len + row_len > max_chars
                or (row_limit > 0 and len(current_rows) >= row_limit)
            )
        ):
            chunks.append(f"{prefix}{''.join(current_rows)}{suffix}".strip())
            current_rows = []
            current_len = base_len
        current_rows.append(row)
        current_len += row_len
        rowspan = _html_table_rowspan(row, rowspan)

    if current_rows:
        chunks.append(f"{prefix}{''.join(current_rows)}{suffix}".strip())
    return [chunk for chunk in chunks if chunk]


def _build_assay_chunk_header(lines, max_chars):
    if ASSAY_EXTRACTION_CHUNK_HEADER_LINES <= 0:
        return ''
    budget = min(600, max(120, max_chars // 3))
    selected = []
    current_len = 0
    for line in lines[:ASSAY_EXTRACTION_CHUNK_HEADER_LINES]:
        stripped = str(line or '').strip()
        if not stripped:
            continue
        if _is_html_table_start(stripped) or _is_assay_table_line(stripped):
            break
        remaining = budget - current_len
        if remaining <= 0:
            break
        if len(stripped) > remaining:
            selected.append(stripped[:remaining].rstrip())
            break
        selected.append(stripped)
        current_len += len(stripped) + 1
    return '\n'.join(selected).strip()


def _strip_assay_tables_for_context(page_content):
    text = str(page_content or '')
    if not text.strip():
        return ''
    without_html_tables = re.sub(
        r'<table\b.*?</table>',
        ' [OCR table omitted] ',
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    kept_lines = []
    in_pipe_table = False
    for line in without_html_tables.splitlines():
        stripped = str(line or '').strip()
        if not stripped:
            if kept_lines and kept_lines[-1]:
                kept_lines.append('')
            in_pipe_table = False
            continue
        if _is_assay_table_line(stripped):
            if not in_pipe_table:
                kept_lines.append('[OCR table omitted]')
            in_pipe_table = True
            continue
        in_pipe_table = False
        kept_lines.append(stripped)
    context = re.sub(r'\n{3,}', '\n\n', '\n'.join(kept_lines)).strip()
    context = re.sub(r'(?:\[OCR table omitted\]\s*){2,}', '[OCR table omitted]\n', context)
    return context.strip()


def _extract_assay_table_header_context(page_content, max_chars=900):
    if max_chars <= 0:
        return ''
    header_parts = []
    pipe_header_lines = []
    for line in str(page_content or '').splitlines():
        stripped = str(line or '').strip()
        if not stripped.startswith('|') or not stripped.endswith('|'):
            continue
        if _is_pipe_table_delimiter(stripped):
            continue
        if _is_probable_table_header(stripped):
            pipe_header_lines.append(' | '.join(_pipe_table_cells(stripped)))
            if len(pipe_header_lines) >= 3:
                break
    if pipe_header_lines:
        header_parts.append("pipe table candidate header rows:\n" + "\n".join(pipe_header_lines))
    for table_index, table in enumerate(_extract_ocr_tables(page_content), 1):
        if not table:
            continue
        header_row_index = None
        for row_index, row in enumerate(table[:8]):
            cells = [str(cell or '').strip() for cell in row]
            row_text = ' | '.join(cell for cell in cells if cell)
            if row_text and _is_probable_table_header(row_text):
                header_row_index = row_index
                break
        if header_row_index is None:
            continue
        selected_rows = []
        for row in table[header_row_index:header_row_index + 3]:
            cells = [str(cell or '').strip() for cell in row]
            row_text = ' | '.join(cell for cell in cells if cell)
            if not row_text:
                continue
            selected_rows.append(row_text)
        if selected_rows:
            header_parts.append(f"table {table_index} candidate header rows:\n" + "\n".join(selected_rows))
        if len("\n\n".join(header_parts)) >= max_chars:
            break
    text = "\n\n".join(header_parts).strip()
    return text[:max_chars].rstrip()


def _extract_structure_record_page_numbers(record):
    pages = set()
    if not isinstance(record, dict):
        return pages
    for key in ('PAGE_NUM', 'page', 'page_num'):
        value = record.get(key)
        try:
            if value not in (None, ''):
                pages.add(int(float(value)))
        except (TypeError, ValueError):
            pass
    source_pages = record.get('source_pages')
    if isinstance(source_pages, str):
        source_pages = re.findall(r'\d+', source_pages)
    if isinstance(source_pages, (list, tuple, set)):
        for value in source_pages:
            try:
                pages.add(int(float(value)))
            except (TypeError, ValueError):
                pass
    return pages


def _summarize_structure_anchor(record):
    if not isinstance(record, dict):
        return {}
    summary = {}
    for key in (
        'COMPOUND_ID',
        'SMILES',
        'PAGE_NUM',
        'source_pages',
        'BOX_COORDS_FILE',
        'PAGE_IMAGE_FILE',
        'SEGMENT_FILE',
        'IMAGE_FILE',
        'VISUAL_ROLE',
        'STRUCTURE_TYPE',
        'FILTERED_OUT',
        'CANONICAL_COMPOUND_ID',
        'RAW_COMPOUND_ID',
        'ALIAS_RESOLUTION_SOURCE',
        'MARKUSH_ASSEMBLY_STATUS',
        'MARKUSH_SCAFFOLD_REF',
        'MARKUSH_FRAGMENT_REFS',
        'MARKUSH_VARIABLE_POSITIONS',
        'MARKUSH_ASSEMBLY_METHOD',
        'MOLNEXTR_ROUTED_EXPERT',
        'MOLNEXTR_EXPERT_WEIGHTS',
        'MOLNEXTR_ROUTING_STRATEGY',
        'MOLNEXTR_ROUTING_CONFIDENCE',
        'MOLNEXTR_ROUTING_REQUIRED_THRESHOLD',
        'MOLNEXTR_CONFIDENCE',
        'MOLNEXTR_QUALITY_ISSUES',
    ):
        value = record.get(key)
        if value not in (None, ''):
            summary[key] = value
    box_file = str(record.get('BOX_COORDS_FILE') or '').strip()
    if box_file and os.path.exists(box_file):
        try:
            with open(box_file, 'r', encoding='utf-8') as handle:
                coords = json.load(handle)
            if isinstance(coords, dict):
                summary['BOX_COORDS'] = {
                    key: coords.get(key)
                    for key in ('box', 'page_width', 'page_height')
                    if key in coords
                }
        except (OSError, ValueError, TypeError):
            pass
    return summary


def _build_structure_anchors_by_page(structure_records):
    anchors_by_page = {}
    for record in structure_records or []:
        if not isinstance(record, dict):
            continue
        summary = _summarize_structure_anchor(record)
        if not summary:
            continue
        for page in _extract_structure_record_page_numbers(record):
            anchors_by_page.setdefault(page, []).append(summary)
    return anchors_by_page


def _build_assay_planner_page_contexts(content_list, page_numbers, structure_records=None, max_chars_per_page=1800, max_pages=ASSAY_PLANNER_MAX_PAGES):
    """Per-page planning contexts for the assay context planner.

    Signal-less pages are pre-decided non_assay (matching the planner's own
    rule) to keep the prompt bounded without changing decision semantics.
    """
    structure_anchors_by_page = _build_structure_anchors_by_page(structure_records)
    contexts = []
    pre_decided = []
    for index, page_content in enumerate(content_list or []):
        page_number = page_numbers[index] if index < len(page_numbers) else index + 1
        tables = _extract_ocr_tables(page_content)
        table_previews = []
        for table_index, table in enumerate(tables[:3], 1):
            rows = []
            for row in table[:8]:
                cells = [str(cell or '').strip() for cell in row]
                row_text = ' | '.join(cell for cell in cells if cell)
                if row_text:
                    rows.append(row_text)
            if rows:
                table_previews.append({
                    'table_index': table_index,
                    'rows': rows,
                })
        prose_context = _strip_assay_tables_for_context(page_content)
        header_context = _extract_assay_table_header_context(page_content, max_chars=max_chars_per_page // 2)
        anchors = structure_anchors_by_page.get(int(page_number), [])
        has_signal = bool(tables or header_context or anchors)
        if not has_signal:
            pre_decided.append(int(page_number))
            continue
        contexts.append({
            'page': int(page_number),
            'has_tables': bool(tables or header_context),
            'has_same_page_structure_anchors': bool(anchors),
            'same_page_structure_anchors': anchors[:12],
            'candidate_table_header_context': header_context,
            'table_previews': table_previews,
            'nearby_text': prose_context[:max_chars_per_page].rstrip(),
        })
    if max_pages > 0 and len(contexts) > max_pages:
        # deterministic spread (first/last/evenly spaced) so continuation
        # boundaries stay visible to the planner
        if max_pages == 1:
            keep = [0]
        else:
            keep = sorted(set(
                [0, len(contexts) - 1]
                + [round(i * (len(contexts) - 1) / (max_pages - 1)) for i in range(max_pages)]
            ))
        contexts = [contexts[i] for i in keep[:max_pages]]
    return contexts, pre_decided


def _build_assay_document_context(
    content_list,
    page_numbers=None,
    max_chars=ASSAY_EXTRACTION_DOCUMENT_CONTEXT_CHARS,
):
    if max_chars <= 0:
        return ''
    parts = []
    for page_offset, page_content in enumerate(content_list or [], 1):
        page_number = (
            page_numbers[page_offset - 1]
            if page_numbers and page_offset - 1 < len(page_numbers)
            else page_offset
        )
        context = _strip_assay_tables_for_context(page_content)
        if context:
            parts.append(f"Assay page {page_number} context:\n{context}")
    text = '\n\n'.join(parts).strip()
    if len(text) <= max_chars:
        return text
    head_budget = max_chars // 2
    tail_budget = max_chars - head_budget - 40
    return f"{text[:head_budget].rstrip()}\n\n[...context truncated...]\n\n{text[-tail_budget:].lstrip()}".strip()


def _build_assay_continuation_context(content_list, page_numbers, page_offset):
    max_chars = ASSAY_EXTRACTION_CONTINUATION_CONTEXT_CHARS
    if max_chars <= 0 or ASSAY_EXTRACTION_CONTINUATION_CONTEXT_PAGES <= 0:
        return ''
    page_numbers = [int(page) for page in (page_numbers or [])]
    start = max(0, page_offset - ASSAY_EXTRACTION_CONTINUATION_CONTEXT_PAGES)
    parts = []
    for index in range(start, page_offset):
        if index < 0 or index >= len(content_list):
            continue
        page_number = page_numbers[index] if index < len(page_numbers) else index + 1
        header_context = _extract_assay_table_header_context(content_list[index], max_chars=max_chars // 2)
        prose_context = _strip_assay_tables_for_context(content_list[index])
        prose_context = prose_context[: max(240, max_chars // 3)].rstrip() if prose_context else ''
        context_parts = []
        if header_context:
            context_parts.append(header_context)
        if prose_context:
            context_parts.append(f"nearby prose/context:\n{prose_context}")
        if context_parts:
            parts.append(f"Prior assay page {page_number} continuation context:\n" + "\n".join(context_parts))
    text = "\n\n".join(parts).strip()
    return text[:max_chars].rstrip()


def _build_assay_sticky_header_context(header_context, source_page_number):
    if ASSAY_EXTRACTION_STICKY_TABLE_HEADER_CONTEXT_CHARS <= 0:
        return ''
    context = str(header_context or '').strip()
    if not context:
        return ''
    context = context[:ASSAY_EXTRACTION_STICKY_TABLE_HEADER_CONTEXT_CHARS].rstrip()
    return (
        f"Sticky prior assay table header context from page {source_page_number}:\n"
        f"{context}"
    )


def _build_assay_context_packet(
    *,
    current_page_number,
    planner_decision=None,
    context_source_page=None,
    inherited_context='',
    local_continuation_context='',
    same_page_structure_anchors=None,
):
    context_pages = []
    if context_source_page and str(inherited_context or '').strip():
        context_pages.append({
            'page': int(context_source_page),
            'purpose': 'inherited_assay_record_context',
            'content': str(inherited_context or '').strip(),
        })
    if str(local_continuation_context or '').strip():
        context_pages.append({
            'page': 'prior_nearby',
            'purpose': 'nearby_continuation_context',
            'content': str(local_continuation_context or '').strip(),
        })
    return {
        'current_page': int(current_page_number),
        'extraction_scope': 'current_record_chunk_only',
        'planner_decision': planner_decision or {},
        'context_pages': context_pages,
        'same_page_structure_anchors': list(same_page_structure_anchors or [])[:12],
    }


def _format_assay_context_packet(packet):
    if not isinstance(packet, dict):
        return ''
    if not packet.get('context_pages') and not packet.get('same_page_structure_anchors'):
        return ''
    return json.dumps(packet, ensure_ascii=False, indent=2)


def _attach_assay_runtime_contexts(
    chunk_content,
    document_context,
    continuation_context,
    current_page_number,
    max_chars=ASSAY_EXTRACTION_MAX_MODEL_CONTENT_CHARS,
):
    chunk_text = str(chunk_content or '')
    document_context = str(document_context or '').strip()
    continuation_context = str(continuation_context or '').strip()
    if not document_context and not continuation_context:
        return chunk_text

    blocks = []
    fixed_overhead = len(chunk_text) + 260
    remaining = max(0, max_chars - fixed_overhead)
    continuation_budget = min(len(continuation_context), max(0, remaining // 2))
    document_budget = max(0, remaining - continuation_budget)

    if document_context and document_budget > 120:
        blocks.append(
            "ASSAY DOCUMENT CONTEXT. Use for target/method/endpoint disambiguation only; "
            "do not extract records from this block.\n"
            "<ASSAY_DOCUMENT_CONTEXT>\n"
            f"{document_context[:document_budget].rstrip()}\n"
            "</ASSAY_DOCUMENT_CONTEXT>"
        )
    if continuation_context and continuation_budget > 120:
        blocks.append(
            "ASSAY CONTINUATION CONTEXT. Use only to inherit table headers, units, assay method, "
            "column meaning, and assay ownership for continuation tables; do not extract records "
            "from this block.\n"
            "<ASSAY_CONTINUATION_CONTEXT>\n"
            f"{continuation_context[-continuation_budget:].lstrip()}\n"
            "</ASSAY_CONTINUATION_CONTEXT>"
        )

    blocks.append(
        f"<CURRENT_RECORD_CHUNK page=\"{current_page_number}\">\n"
        f"{chunk_text}\n"
        "</CURRENT_RECORD_CHUNK>"
    )
    return "\n\n".join(blocks)


def _split_assay_content_for_model(page_content, max_chars=ASSAY_EXTRACTION_MAX_MODEL_CONTENT_CHARS):
    text = str(page_content or '')
    if not text.strip():
        return []

    raw_lines = text.splitlines()
    lines = [str(line) for line in raw_lines]
    header = _build_assay_chunk_header(lines, max_chars)
    chunks = []
    current = []
    current_len = 0

    block_chunks = []
    for block in _build_assay_content_blocks(lines):
        if block.get('type') == 'pipe_table':
            block_chunks.extend(_split_pipe_table_block_for_model(block.get('lines') or [], max_chars))
        elif block.get('type') == 'html_table':
            block_chunks.extend(_split_html_table_block_for_model(block.get('lines') or [], max_chars))
        else:
            block_chunks.extend(_split_text_block_for_model(block.get('lines') or [], max_chars))

    for chunk_text in block_chunks:
        is_table_chunk = bool(
            re.search(r'<table\b', chunk_text, flags=re.IGNORECASE)
            or _is_valid_pipe_table_block(str(chunk_text or '').splitlines())
        )
        if is_table_chunk:
            if current:
                chunks.append('\n'.join(current).strip())
                current = []
                current_len = 0
            chunks.append(chunk_text.strip())
            continue
        chunk_len = len(chunk_text) + 2
        if current and current_len + chunk_len > max_chars:
            chunks.append('\n'.join(current).strip())
            current = []
            current_len = 0
        current.append(chunk_text)
        current_len += chunk_len

    if current:
        chunks.append('\n'.join(current).strip())

    normalized_chunks = []
    for index, chunk in enumerate(chunks):
        if not chunk:
            continue
        if index > 0 and header and header not in chunk[: len(header) + 20]:
            chunk_with_header = f"{header}\n\n{chunk}"
            if len(chunk_with_header) <= max_chars:
                chunk = chunk_with_header
        normalized_chunks.append(chunk)
    return normalized_chunks or [text]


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
            reports.append(_review_assay_values_with_vision(
                pdf_file,
                page_batch,
                review_payload,
                assay_dicts,
                audit_path=audit_path,
            ))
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
                    'visual_table_index', 'visual_source_region', 'visual_source_bbox',
                'visual_table_caption',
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
            cells.setdefault(key, {})[cell["value"]] = (subject, cell)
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
                qualified.setdefault(source, {})[cell["value"]] = cell
    for assay_name, values in assay_dicts.items():
        requested = endpoint_key(assay_name)
        alternatives = unitless_endpoints.get(requested, set())
        if requested not in endpoints and len(alternatives) == 1:
            requested = next(iter(alternatives))
        for subject in observed_subjects:
            variants = conditioned.get((subject, requested), {})
            verified = [
                next(iter(candidates.values())) for candidates in variants.values()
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
            matches = cells.get((subject, requested), {})
            if len(matches) != 1:
                continue
            candidate, (visual_subject, evidence) = next(iter(matches.items()))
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
            for field in ('table_index', 'source_region', 'source_bbox'):
                if evidence.get(field) is not None:
                    revised['assay_match'][f'visual_{field}'] = evidence[field]
            revised['value'] = candidate
            revised['unit'] = evidence['unit']
            revised['source_kind'] = evidence.get('source_kind') or revised.get('source_kind', '')
            revised['reason'] = visual_measurement_reason({**evidence, 'page': page_number})
            values[subject] = revised
    return assay_dicts


def _read_page_tables(pdf_file, page_number, assay_names, audit_path=None, warnings=None):
    """Result tables of one page as the answering agent read them, shaped
    {assay: {subject: value}}. None when the page shows no compound-level
    result table; a failed read also returns None, after recording why."""
    from utils.measurement_evidence import read_measurement_page, visual_measurement_reason
    try:
        report = read_measurement_page(pdf_file, page_number, audit_path=audit_path,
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
        warnings.extend({'scope': 'assay_table_review', 'page': page_number, **error}
                        for error in report.get('window_errors', ()))
    results = {}
    for record in report['records']:
        subject = record['compound_id']
        for cell in record['observations']:
            assay_name = str(cell.get('assay') or '').strip() or cell['column']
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
                'visual_row': cell.get('evidence') or '',
                'visual_subject': subject,
                'visual_page': page_number,
            }
            for field in ('table_index', 'source_region', 'source_bbox'):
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
            results.setdefault(assay_name, {})[subject] = current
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
    """Persist the shared OCR page text so later stages can reuse it.

    The file accumulates page text across assay groups so a document-level
    view is available regardless of which page ranges were extracted.
    """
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
                progress_callback(message)  # type: ignore[call-arg]

    cache_key = None
    if total_pages <= ASSAY_PAGE_TEXT_CACHE_MAX_PAGES:
        try:
            cache_key = (*_build_assay_page_cache_key(pdf_file, assay_page_start, assay_page_end, lang), tuple(requested_pages))
            cached = _get_cached_assay_page_contents(cache_key)
            if cached is not None:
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
                False,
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
            if len(page_numbers) == 1 and not str(content_list[0] or '').strip():
                # A re-fetch with identical parameters dedups to the same
                # completed server job and would return the same blank page,
                # so return it as-is; the caller fails loud on all-blank
                # documents rather than retrying a cache hit.
                return content_list
            return content_list
        except (requests.RequestException, ValueError, OcrJobError, _PaddleOCRBatchError) as exc:  # pragma: no cover - network dependant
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
    # submit in fixed-size chunks: a paddle job must finish inside the
    # client timeout, and an abandoned oversized job clogs the serial
    # paddle worker for hours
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
    """Whether a value contradicts the one already held for the subject and
    comes from a different printed table."""
    if not isinstance(previous, dict) or not isinstance(value, dict):
        return False
    before, after = previous.get('assay_match') or {}, value.get('assay_match') or {}
    if not before.get('visual_table_caption') or not after.get('visual_table_caption'):
        return False
    return previous.get('value') != value.get('value') and (
        before.get('visual_table_caption') != after.get('visual_table_caption')
        or before.get('visual_page') != after.get('visual_page'))


def _table_observation(assay_name, value, caption=''):
    """A table-read value as a cell qualified by its table's caption."""
    match = value.get('assay_match') or {}
    return {
        'column': f'{assay_name} · {caption}' if caption else assay_name,
        'conditions': caption,
        'value': value.get('value', ''),
        'unit': value.get('unit', ''),
        'endpoint': value.get('endpoint', ''),
        'target': value.get('target', ''),
        'source_kind': value.get('source_kind', ''),
        'page': match.get('visual_page'),
        'table_index': match.get('visual_table_index'),
        'header_evidence': match.get('visual_header', ''),
        'evidence': match.get('visual_row', ''),
    }


def merge_assay_results(target, incoming):
    for subject, value in incoming.items():
        previous = target.get(subject)
        if _from_another_table(previous, value):
            # Two tables measure the same endpoint of one subject differently:
            # the first stays in its column and each later one is kept beside it.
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
    artifact_stems = assay_artifact_stems(assay_names)
    if not assay_names:
        return {}

    total_pages = assay_page_end - assay_page_start + 1
    assay_dicts: Dict[str, Dict[str, str]] = {assay_name: {} for assay_name in assay_names}

    def report_progress(current: int, total: int, message: str) -> None:
        if progress_callback:
            try:
                progress_callback(current, total, message)
            except TypeError:
                progress_callback(message)  # type: ignore[call-arg]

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
    if ASSAY_EXTRACTION_MODE in {'per_assay_page', 'page_assay', 'single_assay_page'}:
        report_progress(0, total_pages, f"Extracting {len(assay_names)} assays across {total_pages} pages")
        print(f"Processing {len(content_list)} pages with assay-scoped model calls for {len(assay_names)} assays.")
    else:
        report_progress(0, total_pages, f"Extracting assays in {chunk_count} page groups")
        print(f"Total {chunk_count} shared chunks to process for {len(assay_names)} assays.")
    model_audit_path = os.path.join(output_dir, 'model_calls.jsonl')

    if ASSAY_EXTRACTION_MODE in {'per_assay_page', 'page_assay', 'single_assay_page'}:
        page_content_chunks = [
            _split_assay_content_for_model(page_content)
            for page_content in content_list
        ]
        page_numbers = list(range(assay_page_start, assay_page_end + 1))
        document_context = _build_assay_document_context(content_list, page_numbers=page_numbers)
        header_context_by_page = {
            page_number: _extract_assay_table_header_context(
                page_content,
                max_chars=ASSAY_EXTRACTION_STICKY_TABLE_HEADER_CONTEXT_CHARS,
            )
            for page_number, page_content in zip(page_numbers, content_list)
        }
        structure_anchors_by_page = _build_structure_anchors_by_page(structure_records)
        planner_decisions_by_page = {}
        try:
            planner_page_contexts, pre_decided_non_assay = _build_assay_planner_page_contexts(
                content_list,
                page_numbers,
                structure_records=structure_records,
            )
            extraction_context_plan = {}
            # The agent reads each result table whole, headers included, so
            # it has no use for a plan of inherited table context.
            if planner_page_contexts and perception_provider.resampling_enabled():
                extraction_context_plan = plan_assay_extraction_context(
                    planner_page_contexts,
                    assay_names,
                    retry=ASSAY_EXTRACTION_LLM_MAX_RETRIES,
                    timeout_seconds=ASSAY_EXTRACTION_LLM_TIMEOUT_SECONDS,
                    audit_path=model_audit_path,
                    metadata={
                        'scope': 'assay_context_planner',
                        'pages': page_numbers,
                        'planner_input_pages': len(planner_page_contexts),
                        'pre_decided_non_assay_pages': len(pre_decided_non_assay),
                    },
                )
            planner_decisions_by_page = {
                int(item.get('page')): item
                for item in extraction_context_plan.get('pages', [])
                if isinstance(item, dict) and item.get('page') is not None
            }
            for page_number in pre_decided_non_assay:
                planner_decisions_by_page.setdefault(page_number, {
                    'page': page_number,
                    'role': 'non_assay',
                    'use_prior_context': False,
                    'context_source_page': None,
                    'entity_anchor_strategy': 'unknown',
                    'confidence': 'high',
                })
        except Exception as exc:
            print(f"Warning: assay context planner failed; falling back to sticky header heuristic: {exc}")
            extraction_warnings.append({
                'scope': 'assay_context_planner',
                'pages': page_numbers,
                'error_type': classify_exception(exc),
                'error': str(exc),
            })
        total_model_calls = max(1, sum(len(chunks) for chunks in page_content_chunks) * len(assay_names))

        def merge_page_assays(page_results, names, page_content, candidate_ids, *, flag_unlinked=False):
            """Map a page's raw subject keys onto official compound ids and
            fold the page into the run's assays."""
            for assay_name in names:
                page_assay_dict = page_results.get(assay_name, {}) or {}
                if not page_assay_dict:
                    continue
                context_by_key = {
                    raw_key: build_alias_resolution_context(page_content, assay_name, raw_key, raw_value)
                    for raw_key, raw_value in page_assay_dict.items()
                }
                page_assay_dict = remap_assay_dict_to_official_ids(
                    page_assay_dict,
                    candidate_ids,
                    resolver_fn=resolve_compound_id_alias,
                    context_by_key=context_by_key,
                    preserve_unresolved=True,
                )
                if flag_unlinked:
                    official = {normalize_compound_id_text(name) for name in candidate_ids}
                    for subject, value in page_assay_dict.items():
                        if normalize_compound_id_text(subject) not in official:
                            value['assay_match']['structure_id_supported'] = False
                merge_assay_results(assay_dicts.setdefault(assay_name, {}), page_assay_dict)
        completed_model_calls = 0
        chunk_workers = min(ASSAY_CHUNK_WORKERS, text_model_capacity())
        sticky_header_context = ''
        sticky_header_page = None
        for page_offset, page_content in enumerate(content_list):
            page_number = assay_page_start + page_offset
            chunks_for_page = page_content_chunks[page_offset]
            current_header_context = header_context_by_page.get(page_number, '')
            planner_decision = planner_decisions_by_page.get(page_number, {})
            use_prior_context = planner_decision.get('use_prior_context')
            planned_context_source_page = None
            planned_inherited_context = ''
            local_continuation_context = ''
            if use_prior_context is True:
                source_page = planner_decision.get('context_source_page')
                if source_page in header_context_by_page and source_page < page_number:
                    planned_context_source_page = source_page
                    planned_inherited_context = header_context_by_page[source_page]
                    if not planned_inherited_context:
                        source_content = content_list[source_page - assay_page_start]
                        planned_inherited_context = _strip_assay_tables_for_context(source_content)[
                            :ASSAY_EXTRACTION_STICKY_TABLE_HEADER_CONTEXT_CHARS
                        ].rstrip()
            elif use_prior_context is None:
                planned_context_source_page = sticky_header_page
                planned_inherited_context = sticky_header_context
                local_continuation_context = _build_assay_continuation_context(
                    content_list,
                    page_numbers,
                    page_offset,
                )
            if current_header_context and planner_decision.get('role') != 'non_assay':
                sticky_header_context = current_header_context
                sticky_header_page = page_number
            context_packet = _build_assay_context_packet(
                current_page_number=page_number,
                planner_decision=planner_decision,
                context_source_page=planned_context_source_page,
                inherited_context=planned_inherited_context,
                local_continuation_context=local_continuation_context,
                same_page_structure_anchors=structure_anchors_by_page.get(page_number, []),
            )
            continuation_context = _format_assay_context_packet(context_packet)
            page_results = {assay_name: {} for assay_name in assay_names}
            page_candidate_ids = list(compound_id_list or [])
            def extract_chunk(item):
                chunk_index, chunk_content = item
                chunk_results = {}
                chunk_warnings = []
                contextual_chunk_content = _attach_assay_runtime_contexts(
                    chunk_content,
                    document_context,
                    continuation_context,
                    page_number,
                )
                model_chunk_content = _build_assay_model_content(contextual_chunk_content)
                candidate_ids = _build_page_candidate_compound_ids(
                    chunk_content,
                    compound_id_list,
                    max_candidates=ASSAY_EXTRACTION_MAX_PAGE_CANDIDATE_IDS,
                )
                chunk_label = (
                    f" chunk {chunk_index}/{len(chunks_for_page)}"
                    if len(chunks_for_page) > 1
                    else ""
                )
                assay_route = {assay_name: True for assay_name in assay_names}
                try:
                    assay_route = route_assays_for_content(
                        model_chunk_content,
                        assay_names,
                        retry=ASSAY_EXTRACTION_LLM_MAX_RETRIES,
                        timeout_seconds=ASSAY_EXTRACTION_LLM_TIMEOUT_SECONDS,
                        audit_path=model_audit_path,
                        metadata={
                            'scope': 'page_assay_route',
                            'page': page_number,
                            'chunk_index': chunk_index,
                            'chunk_count': len(chunks_for_page),
                            'candidate_id_count': len(candidate_ids or compound_id_list or []),
                            'chunk_chars': len(str(chunk_content or '')),
                            'model_chunk_chars': len(str(model_chunk_content or '')),
                            'continuation_context_chars': len(str(continuation_context or '')),
                            'current_page': page_number,
                            'planner_role': planner_decision.get('role', ''),
                            'planned_context_source_page': planned_context_source_page,
                            'entity_anchor_strategy': planner_decision.get('entity_anchor_strategy', ''),
                            'same_page_structure_anchor_count': len(structure_anchors_by_page.get(page_number, [])),
                        },
                    )
                except Exception as exc:
                    if isinstance(exc, ModelCapacityError):
                        return candidate_ids, chunk_results, [{
                            'scope': 'page_assay', 'page': page_number, 'chunk_index': chunk_index,
                            'error_type': classify_exception(exc), 'error': str(exc),
                        }]
                    print(
                        f"Warning: assay routing failed for page {page_number}"
                        f"{chunk_label}; extracting all requested assays: {exc}"
                    )
                    chunk_warnings.append({
                        'scope': 'page_assay_route',
                        'page': page_number,
                        'chunk_index': chunk_index,
                        'chunk_count': len(chunks_for_page),
                        'error_type': classify_exception(exc),
                        'error': str(exc),
                    })
                for assay_name in assay_names:
                    if assay_route.get(assay_name) is False:
                        continue
                    try:
                        assay_result = content_to_dict(
                            model_chunk_content,
                            assay_name,
                            compound_id_list=candidate_ids or compound_id_list,
                            assay_context_names=assay_names,
                            retry=ASSAY_EXTRACTION_LLM_MAX_RETRIES,
                            timeout_seconds=ASSAY_EXTRACTION_LLM_TIMEOUT_SECONDS,
                            audit_path=model_audit_path,
                            metadata={
                                'scope': 'page_assay',
                                'page': page_number,
                                'chunk_index': chunk_index,
                                'chunk_count': len(chunks_for_page),
                                'candidate_id_count': len(candidate_ids or compound_id_list or []),
                                'chunk_chars': len(str(chunk_content or '')),
                                'model_chunk_chars': len(str(model_chunk_content or '')),
                                'continuation_context_chars': len(str(continuation_context or '')),
                                'current_page': page_number,
                                'planner_role': planner_decision.get('role', ''),
                                'planned_context_source_page': planned_context_source_page,
                                'entity_anchor_strategy': planner_decision.get('entity_anchor_strategy', ''),
                                'same_page_structure_anchor_count': len(structure_anchors_by_page.get(page_number, [])),
                            },
                        )
                        normalized_assay_result = _normalize_multi_assay_payload(
                            {assay_name: assay_result},
                            [assay_name],
                        ).get(assay_name, {})
                        if normalized_assay_result:
                            chunk_results[assay_name] = normalized_assay_result
                    except Exception as exc:
                        print(
                            f"Warning: assay extraction failed for page {page_number}"
                            f"{chunk_label}, assay {assay_name}: {exc}"
                        )
                        chunk_warnings.append({
                            'scope': 'page_assay',
                            'page': page_number,
                            'chunk_index': chunk_index,
                            'chunk_count': len(chunks_for_page),
                            'assay_name': assay_name,
                            'error_type': classify_exception(exc),
                            'error': str(exc),
                        })
                        if isinstance(exc, ModelCapacityError):
                            break

                return candidate_ids, chunk_results, chunk_warnings

            chunks = list(enumerate(chunks_for_page, 1))
            report_progress(page_offset, total_pages, f"Extracting assays from page {page_number}")
            if not perception_provider.resampling_enabled():
                # The agent reads the page's tables directly; the text draft
                # exists only for pages that show no result table.
                table_results = _read_page_tables(
                    pdf_file, page_number, assay_names, model_audit_path, extraction_warnings)
                if table_results is not None:
                    merge_page_assays(table_results, list(table_results), page_content,
                                      list(compound_id_list or []), flag_unlinked=True)
                    report_progress(page_offset + 1, total_pages, f"Read result tables on page {page_number}")
                    continue
            if len(chunks) > 1 and chunk_workers > 1:
                with ThreadPoolExecutor(max_workers=min(len(chunks), chunk_workers)) as executor:
                    chunk_outputs = list(executor.map(extract_chunk, chunks))
            else:
                chunk_outputs = list(map(extract_chunk, chunks))

            for candidate_ids, chunk_results, chunk_warnings in chunk_outputs:
                page_candidate_ids.extend(candidate_ids or [])
                extraction_warnings.extend(chunk_warnings)
                for assay_name, values in chunk_results.items():
                    page_results[assay_name].update(values)
            page_candidate_ids = list(dict.fromkeys(page_candidate_ids))
            completed_model_calls += len(chunks) * len(assay_names)
            report_progress(
                page_offset + 1,
                total_pages,
                f"Processed assay chunks on page {page_number} ({completed_model_calls}/{total_model_calls})",
            )

            reviewed_page_results = page_results
            if _has_any_assay_records(page_results):
                reviewed_page_results = _apply_visual_value_review(
                    pdf_file=pdf_file,
                    page_numbers=[page_number],
                    assay_dicts=page_results,
                    ocr_context=page_content,
                    audit_path=model_audit_path,
                )
            if ASSAY_VISUAL_VALUE_REVIEW_ENABLED:
                reviewed_page_results = _check_grouped_assay_table(
                    pdf_file, page_number, reviewed_page_results, page_content, model_audit_path,
                    known_subjects=page_candidate_ids, warnings=extraction_warnings,
                )
            if not _has_any_assay_records(reviewed_page_results):
                print(f"Page {page_number} produced no assay records.")
                continue

            merge_page_assays(reviewed_page_results, assay_names, page_content, page_candidate_ids)

        artifact_stems = assay_artifact_stems(list(assay_dicts))
        for assay_name, assay_dict in assay_dicts.items():
            assay_name_clean = artifact_stems[assay_name]
            assay_dir = os.path.join(output_dir, assay_name_clean)
            os.makedirs(assay_dir, exist_ok=True)
            assay_json = os.path.join(assay_dir, 'assay_data.json')
            assay_json_named = os.path.join(assay_dir, f"{assay_name_clean}_assay_data.json")
            write_json_file(assay_json, assay_dict)
            write_json_file(assay_json_named, assay_dict)
            print(f"Saved per-assay page result for {assay_name} to {assay_json}")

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
            merge_assay_results(assay_dicts[assay_name], chunk_assay_dict)

    for assay_name, assay_dict in assay_dicts.items():
        assay_name_clean = artifact_stems[assay_name]
        assay_dir = os.path.join(output_dir, assay_name_clean)
        os.makedirs(assay_dir, exist_ok=True)
        assay_json = os.path.join(assay_dir, 'assay_data.json')
        assay_json_named = os.path.join(assay_dir, f"{assay_name_clean}_assay_data.json")
        write_json_file(assay_json, assay_dict)
        write_json_file(assay_json_named, assay_dict)
        print(f"Saved shared multi-assay result for {assay_name} to {assay_json}")

    record_assay_warnings(output_dir, extraction_warnings, assay_dicts, collected_warnings)

    report_progress(total_pages, total_pages, "Assay extraction finished")
    return assay_dicts

def extract_activity_data(
    pdf_file,
    assay_page_start,
    assay_page_end,
    assay_name,
    compound_id_list,
    output_dir,
    pages_per_chunk=3,
    lang=DEFAULT_OCR_LANG,
    progress_callback=None,
    structure_records=None,
):
    """
    根据PDF指定页码范围解析数据：上传 PaddleOCR 获取 Markdown，按 pages_per_chunk
    组合连续页面为 chunk（页码分隔），逐 chunk 调用 multi-assay 提取并保存为 JSON。
    """
    multi_result = extract_activity_data_multi(
        pdf_file=pdf_file,
        assay_page_start=assay_page_start,
        assay_page_end=assay_page_end,
        assay_names=[assay_name],
        compound_id_list=compound_id_list,
        output_dir=output_dir,
        pages_per_chunk=pages_per_chunk,
        lang=lang,
        progress_callback=progress_callback,
        structure_records=structure_records,
    )
    return multi_result.get(assay_name, {})
