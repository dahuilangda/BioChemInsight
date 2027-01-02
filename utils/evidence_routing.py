from __future__ import annotations

import json
import re
from pathlib import Path

from utils.assay_context import GENERIC_TERMS, LEGEND_CUES, NUMERIC_VALUE, PROTOCOL_CUES, column_terms, fold_text, is_heading, page_passages


PASSAGE_LIMIT = 4000
PASSAGE_CHARS = 600
MAX_PASSAGES = 40
PASSAGES_PER_ITEM = 3
TASK = 'select_evidence'
SOURCES = ('header', 'caption', 'notes', 'preceding_page', 'following_page', 'protocol', 'sequence_listing', 'none')


def missing_items(cells) -> list[dict]:
    seen = {}
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        address = cell.get('ocr_cell') or {}
        key = (cell.get('page'), address.get('table'), cell.get('column'))
        item = seen.setdefault(key, {
            'page': cell.get('page'), 'table': address.get('table'), 'column': cell.get('column'),
            'endpoint': cell.get('endpoint') or '', 'unit': cell.get('unit') or '', 'conditions': cell.get('conditions') or '',
            'target': cell.get('target') or '', 'identifier_header': cell.get('identifier_header') or '',
            'caption': cell.get('table_caption') or '', 'values': [],
        })
        if len(item['values']) < 6 and str(cell.get('value') or '').strip():
            item['values'].append(str(cell['value']))
    return [item for item in seen.values() if item['page'] is not None]


def lacks(item: dict) -> list[str]:
    missing = []
    for field, label in (('identifier_header', 'row identifiers'), ('endpoint', 'endpoint'), ('target', 'target'), ('conditions', 'conditions')):
        if not str(item.get(field) or '').strip():
            missing.append(label)
    if not str(item.get('unit') or '').strip() and any(NUMERIC_VALUE.fullmatch(value.strip()) for value in item.get('values') or []):
        missing.append('unit')
    return missing


def build_request(items, passages) -> dict:
    listed = [{**item, 'item': number, 'missing': item.get('missing') or lacks(item)} for number, item in enumerate(items, 1)]
    blocks = {int(page): page_passages(text) for page, text in (passages or {}).items() if str(page).isdigit() and str(text).strip()}
    passages = [{'page': page, 'text': block[:PASSAGE_CHARS]} for page, texts in sorted(blocks.items()) for block in texts]
    return {'items': listed, 'document_passages': passages[:MAX_PASSAGES], 'pages': sorted(blocks)}


def prompt(request: dict) -> str:
    from utils.skill_prompt_loader import render_skill_reference

    return render_skill_reference('biocheminsight-text-models', f'references/{TASK}_prompt.md', {
        'REQUEST_JSON': json.dumps(request, ensure_ascii=False),
    })


def response_schema(request: dict) -> dict:
    text = {'type': 'string'}
    return {
        'type': 'object', 'additionalProperties': False, 'required': ['choices', 'reason'],
        'properties': {
            'choices': {'type': 'array', 'minItems': len(request['items']), 'maxItems': len(request['items']), 'items': {
                'type': 'object', 'additionalProperties': False, 'required': ['item', 'for', 'sources'],
                'properties': {
                    'item': {'type': 'integer', 'enum': list(range(1, len(request['items']) + 1))},
                    'for': {'type': 'string', 'minLength': 1},
                    'sources': {'type': 'array', 'minItems': 1, 'items': {'type': 'string', 'enum': list(SOURCES)}},
                },
            }},
            'reason': {'type': 'string', 'minLength': 1},
        },
    }


def parse_response(text: str, request: dict) -> dict:
    from utils.model_harness import ModelContractError, require_json_object

    payload = require_json_object(text, TASK)
    if set(payload) != {'choices', 'reason'} or not isinstance(payload['choices'], list) or len(payload['choices']) != len(request['items']):
        raise ModelContractError(f'{TASK}: expected one choice per item and a reason')
    chosen = {}
    for number, choice in enumerate(payload['choices']):
        at = f'$.choices[{number}]'
        if not isinstance(choice, dict) or set(choice) != {'item', 'for', 'sources'} or not isinstance(choice['sources'], list):
            raise ModelContractError(f'{at}: expected exactly item, for and sources')
        if choice['item'] not in {item['item'] for item in request['items']} or choice['item'] in chosen:
            raise ModelContractError(f'{at}.item: must name each item once')
        if any(source not in SOURCES for source in choice['sources']):
            raise ModelContractError(f'{at}.sources: must name supplied sources')
        chosen[choice['item']] = {'for': str(choice['for']).strip(), 'sources': list(dict.fromkeys(choice['sources']))}
    if any(not entry['for'] for entry in chosen.values()):
        raise ModelContractError(f'{TASK}: each choice names what it is for')
    return chosen


def select_evidence(items, *, audit_path=None, check_cancel=None, passages=None) -> dict:
    from utils.llm_utils import run_text_json_task
    from utils.assay_context import load_page_text

    passages = passages if passages is not None else {str(page): text for page, text in (load_page_text(Path(audit_path).parent) if audit_path else {}).items()
                                                       if isinstance(text, str) and text.strip()}
    request = build_request(items, passages)
    if not any(item['missing'] for item in request['items']) or not request['document_passages']:
        return {}
    if check_cancel:
        check_cancel()
    return run_text_json_task(
        task_name=TASK, prompt=prompt(request), parser=lambda text: parse_response(text, request),
        response_schema=response_schema(request), audit_path=audit_path, timeout_seconds=150,
        metadata={'scope': 'evidence_selection', 'items': len(request['items']), 'pages': sorted(passages)},
    )


def source_passages(items, choices, pdf_file, page_number, *, audit_path=None, passages=None) -> list[dict]:
    from utils.assay_context import load_page_text

    pages = passages if passages is not None else (load_page_text(Path(audit_path).parent) if audit_path else {})
    blocks = {int(page): page_passages(text) for page, text in (pages or {}).items() if str(page).isdigit() and str(text).strip()}
    found = []
    for number, (item, choice) in enumerate(zip(items, [choices[key] for key in sorted(choices)])):
        near = item.get('page') or page_number or 0
        for source in choice['sources']:
            if source in {'preceding_page', 'following_page'}:
                page = page_number + (1 if source == 'following_page' else -1)
                text = page_context(pdf_file, page, audit_path) if pdf_file else ''
                if text:
                    found.append({'item': number + 1, 'kind': source, 'page': page, 'text': text})
            elif source in {'caption', 'header'}:
                text = item.get('caption') if source == 'caption' else choice['for']
                if text:
                    found.append({'item': number + 1, 'kind': source, 'page': item.get('page'), 'text': text})
            elif source == 'protocol':
                found.extend({'item': number + 1, 'kind': source, 'page': entry['page'], 'text': entry['text']} for entry in protocol_blocks(blocks, item, choice['for']))
            elif source == 'notes':
                found.extend({'item': number + 1, 'kind': source, 'page': entry['page'], 'text': entry['text']} for entry in legend_blocks(blocks, item))
    return found


def protocol_blocks(blocks, item, wanted_text) -> list[dict]:
    terms = column_terms(str(item.get('column') or ''))
    named = [term for term, _ in terms if term not in GENERIC_TERMS] or [term for term, _ in terms if len(term) > 1]
    wanted = column_terms(' · '.join([str(item.get('column') or ''), wanted_text]))
    symbols = [str(symbol) for symbol in item.get('values') or [] if str(symbol).strip() and not NUMERIC_VALUE.fullmatch(str(symbol).strip())]
    near = item.get('page') or 0
    scored = []
    for page, texts in blocks.items():
        sections, current = [], []
        for block in texts:
            if is_heading(block) and current:
                sections.append(' '.join(current))
                current = []
            current = [block] if is_heading(block) and current else [*current, block]
        if current:
            sections.append(' '.join(current))
        for section in sections:
            text = fold_text(section)
            legend = bool(LEGEND_CUES.search(section)) and symbols and all(
                re.search(rf'(?<![A-Za-z0-9]){re.escape(symbol)}(?![A-Za-z0-9])', section) for symbol in symbols)
            if named and not any(term in text for term in named) and not legend:
                continue
            score = sum(weight for term, weight in wanted if term in text) + (2 if legend else 0) + (1 if PROTOCOL_CUES.search(section) else 0)
            scored.append((score, page, section))
    ranked = sorted(scored, key=lambda entry: (-entry[0], abs(entry[1] - near), entry[1]))
    return [{'page': page, 'text': text[:PASSAGE_LIMIT]} for score, page, text in [entry for entry in ranked if entry[0] >= 2][:PASSAGES_PER_ITEM]]


def legend_blocks(blocks, item) -> list[dict]:
    symbols = [str(symbol) for symbol in item.get('values') or [] if str(symbol).strip() and not NUMERIC_VALUE.fullmatch(str(symbol).strip())]
    if not symbols:
        return []
    scored = []
    for page, texts in blocks.items():
        for block in texts:
            if LEGEND_CUES.search(block) and sum(bool(re.search(rf'(?<![A-Za-z0-9]){re.escape(symbol)}(?![A-Za-z0-9])', block)) for symbol in symbols):
                scored.append({'page': page, 'text': block, 'score': sum(symbol in block for symbol in symbols)})
    ranked = sorted(scored, key=lambda entry: (-entry['score'], abs(entry['page'] - (item.get('page') or 0)), entry['page']))
    return ranked[:1]


MISSING_COLUMN = 'what the column measures: its endpoint, target, unit and the method or scale that defines its values'


def column_items(columns) -> list[dict]:
    return [{'page': column.get('page'), 'column': column['header'] if 'header' in column else column['column'],
             'endpoint': column.get('header', column.get('endpoint', '')), 'unit': '', 'conditions': column.get('caption', ''),
             'target': '', 'identifier_header': column.get('identifier_header', ''), 'caption': column.get('caption', ''),
             'values': column.get('symbols', column.get('values') or []), 'missing': [MISSING_COLUMN]}
            for column in columns]


def routed_passages(columns, page_text) -> list[list[tuple]]:
    items = column_items(columns)
    pages = {str(page): text for page, text in (page_text or {}).items() if str(page).isdigit() and isinstance(text, str) and text.strip()}
    if not pages:
        return []
    choices = select_evidence(items, passages=pages)
    found = source_passages(items, choices, None, 0, passages=pages)
    return [[(item['kind'], item['page'], item['text']) for item in found if item['item'] == number] for number in range(1, len(items) + 1)]


def evidence_text(found) -> str:
    return '\n\n'.join(f"PDF page {item['page']} ({item['kind']}): {item['text']}" for item in found)


def _page_count(pdf_file) -> int:
    import fitz

    with fitz.open(pdf_file) as document:
        return len(document)


def page_context(pdf_file, number, audit_path=None) -> str:
    import fitz
    from utils.measurement_evidence import page_context as read_page

    if number < 1 or number > _page_count(pdf_file):
        return ''
    with fitz.open(pdf_file) as document:
        return read_page(document, number, audit_path)
