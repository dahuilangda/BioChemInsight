from __future__ import annotations

import json
from pathlib import Path

from utils.assay_context import NUMERIC_VALUE, PROTOCOL_CUES, TERMS, fold_text, page_passages


PASSAGE_LIMIT = 4000
PASSAGE_CHARS = 600
MAX_PASSAGES = 40
ROUTING_STOPWORDS = frozenset({'the', 'of', 'values', 'value', 'under', 'which', 'were', 'measured', 'does', 'not', 'print', 'column', 'heading'})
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
    listed = [{**item, 'item': number, 'missing': lacks(item)} for number, item in enumerate(items, 1)]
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


def select_evidence(items, *, audit_path=None, check_cancel=None) -> dict:
    from utils.llm_utils import run_text_json_task
    from utils.assay_context import load_page_text

    passages = {str(page): text for page, text in (load_page_text(Path(audit_path).parent) if audit_path else {}).items()
                if isinstance(text, str) and text.strip()}
    request = build_request(items, passages)
    if not any(item['missing'] for item in request['items']):
        return {}
    if check_cancel:
        check_cancel()
    return run_text_json_task(
        task_name=TASK, prompt=prompt(request), parser=lambda text: parse_response(text, request),
        response_schema=response_schema(request), audit_path=audit_path, timeout_seconds=150,
        metadata={'scope': 'evidence_selection', 'items': len(request['items']), 'pages': sorted(passages)},
    )


def source_passages(items, choices, pdf_file, page_number, *, audit_path=None) -> str:
    import fitz
    from utils.assay_context import load_page_text
    from utils.measurement_evidence import page_context

    lines = []
    with fitz.open(pdf_file) as document:
        for choice in choices.values():
            for source in choice['sources']:
                if source == 'preceding_page' and page_number > 1:
                    lines.append(f"PDF page {page_number - 1}:\n{page_context(document, page_number - 1, audit_path)}")
                elif source == 'following_page' and page_number < len(document):
                    lines.append(f"PDF page {page_number + 1}:\n{page_context(document, page_number + 1, audit_path)}")
    pages = load_page_text(Path(audit_path).parent) if audit_path else {}
    blocks = {int(page): page_passages(text) for page, text in pages.items() if str(page).isdigit() and str(text).strip()}
    cues = [(item['column'], choice['for']) for item, choice in zip(items, choices.values()) if 'protocol' in choice['sources']]
    terms = {}
    for column, wanted in cues:
        for token in TERMS.findall(f'{column} {wanted}'):
            key = fold_text(token)
            if len(key) > 1 and key not in ROUTING_STOPWORDS:
                terms[key] = max(terms.get(key, 0), 1)
    pages = sorted(blocks)
    wanted_pages = {item.get('page') for item in items if item.get('page') is not None} or {page_number}
    scored = sorted((dict(page=page, text=block, score=sum(weight for term, weight in terms.items() if term in fold_text(block))
                          + (1 if PROTOCOL_CUES.search(block) else 0)) for page, texts in blocks.items() for block in texts),
                    key=lambda item: (-item['score'], min(abs(item['page'] - page) for page in wanted_pages), item['page']))
    for passage in [item for item in scored if item['score'] >= 2][:3]:
        lines.append(f"PDF page {passage['page']} (protocol): {passage['text']}")
    return '\n\n'.join(line[:PASSAGE_LIMIT] for line in lines)


