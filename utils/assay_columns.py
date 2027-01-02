from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

TASK = 'resolve_assay_columns'
MERGE_TASK = 'merge_assays'
RESOLUTION_FILE = 'assay_columns.json'
KINDS = ('experimental', 'predicted', 'calculated', 'unknown')
CONFIDENCE = ('high', 'medium', 'low')
READINGS = ('endpoint', 'target', 'unit', 'conditions')
ROLES = ('result', 'subject', 'condition', 'other')
COLUMN_KEYS = {'column_id', 'role', 'assay_id', 'confidence', 'evidence', 'reason'}
ASSAY_KEYS = {'assay_id', 'requested_id', 'target', 'endpoint', 'unit', 'conditions', 'source_kind',
              'assay_class', 'result_type', 'evidence', 'reason'}
MERGE_KEYS = {'keys', 'target', 'endpoint', 'unit', 'conditions', 'source_kind', 'assay_class', 'result_type', 'reason'}
TEXT_FIELDS = ('target', 'unit', 'conditions', 'result_type')
MAX_EVIDENCE = 4
PASSAGE_CHARS = 700
PASSAGES_PER_COLUMN = 3
MAX_PASSAGES = 16
QUOTE_CHARS = 240


def _text(value) -> str:
    return re.sub(r'\s+', ' ', str(value or '')).strip()


def fold_text(text) -> str:
    return re.sub(r'[^a-z0-9]', '', unicodedata.normalize('NFKC', str(text)).lower())


def _most(counter: Counter) -> str:
    return counter.most_common(1)[0][0] if counter else ''


def _is_record(item: dict) -> bool:
    return isinstance(item.get('assay_match'), dict)


def _match(item: dict) -> dict:
    return item['assay_match'] if _is_record(item) else item


def source_location(item: dict) -> str | None:
    match = _match(item)
    page = match.get('visual_page', match.get('page'))
    table = match.get('visual_table_index', match.get('table_index'))
    if table is None:
        table = f'b{block}' if (block := match.get('visual_source_block', match.get('source_block'))) is not None else None
    position = (match.get('visual_ocr_cell') or match.get('ocr_cell') or {}).get('column')
    if position is None:
        position = match.get('visual_column_index')
    if page is None or table is None or position is None or isinstance(position, bool):
        return None
    return f'{page}:{table}:{position}'


def _readings(record: dict) -> list[dict]:
    observations = record.get('condition_observations')
    return [item for item in observations if isinstance(item, dict)] if observations else [record]


def _reading(item: dict, field: str) -> str:
    if field == 'conditions':
        return _text(_match(item).get('visual_conditions'))
    return _text(item.get(field))


def build_request(assay_dicts, requested, page_text=None) -> dict:
    from utils.assay_context import (
        OTHER_CLASS, STANDARD, column_symbols, column_terms, legend_passages, page_passages, protocol_passages,
    )

    requested = [str(name).strip() for name in (requested or []) if str(name).strip()]
    requested_ids = {name: f'a{number}' for number, name in enumerate(requested, 1)}
    physical: "OrderedDict[str, dict]" = OrderedDict()
    for name, records in (assay_dicts or {}).items():
        for record in (records or {}).values():
            if not isinstance(record, dict):
                continue
            for item in _readings(record):
                key = source_location(item)
                if not key:
                    continue
                entry = physical.setdefault(key, {
                    'filed': Counter(), 'headers': Counter(), 'captions': Counter(), 'assigned': Counter(),
                    'identifier_headers': Counter(), 'readings': {field: Counter() for field in READINGS},
                    'values': set(), 'records': 0,
                })
                match = _match(item)
                entry['filed'][str(name)] += 1
                entry['records'] += 1
                if header := _text(match.get('visual_header', match.get('header_evidence'))):
                    entry['headers'][header] += 1
                caption = _text(match.get('visual_table_caption') if _is_record(item) else item.get('table_caption', item.get('conditions')))
                if caption:
                    entry['captions'][caption] += 1
                if header := _text(match.get('visual_identifier_header')):
                    entry['identifier_headers'][header] += 1
                assigned = _text(match.get('best_requested_assay'))
                if assigned in requested_ids:
                    entry['assigned'][assigned] += 1
                for field in READINGS:
                    if value := _reading(item, field):
                        entry['readings'][field][value] += 1
                if len(entry['values']) < 20:
                    entry['values'].add(str(item.get('value') or '').strip())

    columns, keys, filed = [], {}, {}
    for number, (key, entry) in enumerate(physical.items(), 1):
        page, table, position = key.split(':', 2)
        columns.append({
            'column_id': f'c{number}',
            'page': int(page) if page.lstrip('-').isdigit() else page,
            'table': int(table) if table.lstrip('-').isdigit() else table,
            'position': int(position) if position.lstrip('-').isdigit() else position,
            'header': _most(entry['headers']),
            'other_header_readings': [header for header, _ in entry['headers'].most_common()[1:]],
            'caption': _most(entry['captions']),
            'identifier_header': _most(entry['identifier_headers']),
            'requested_id': requested_ids.get(_most(entry['assigned'])),
            'reader': {field: [value for value, _ in counter.most_common(3)] for field, counter in entry['readings'].items() if counter},
            'symbols': column_symbols(sorted(entry['values'])),
            'records': entry['records'],
            'sources': [],
        })
        keys[f'c{number}'] = key
        filed[f'c{number}'] = _most(entry['filed'])

    sources, index, passage_count = [], {}, 0

    def cite(kind, page, text):
        text = _text(text)[:PASSAGE_CHARS]
        if not text:
            return None
        key = (kind, str(page), text)
        if key not in index:
            index[key] = f's{len(sources) + 1}'
            sources.append({'source_id': index[key], 'kind': kind, 'page': page, 'text': text})
        return index[key]

    for column in columns:
        for header in dict.fromkeys([column['header'], *column['other_header_readings']]):
            if source_id := cite('header', column['page'], header):
                column['sources'].append(source_id)
        if source_id := cite('caption', column['page'], column['caption']):
            column['sources'].append(source_id)
    passages = {int(page): page_passages(text) for page, text in (page_text or {}).items()
                if str(page).isdigit() and str(text or '').strip()}
    if passages:
        for column in columns:
            if passage_count >= MAX_PASSAGES:
                break
            terms = column_terms(' · '.join(part for part in (column['header'], column['caption'], filed[column['column_id']]) if part))
            found = protocol_passages(passages, terms) + legend_passages(passages, column_symbols(column['symbols']))
            for item in found[:PASSAGES_PER_COLUMN]:
                if passage_count >= MAX_PASSAGES:
                    break
                if source_id := cite('passage', item['page'], item['text']):
                    passage_count += 1
                    if source_id not in column['sources']:
                        column['sources'].append(source_id)
    return {
        'requested': [{'requested_id': rid, 'name': name} for name, rid in requested_ids.items()],
        'requested_ids': set(requested_ids.values()),
        'columns': columns,
        'sources': sources,
        'keys': keys,
        'filed': filed,
        'classes': (*STANDARD, OTHER_CLASS),
    }


def prompt(request: dict) -> str:
    from utils.assay_context import standard_summary
    from utils.skill_prompt_loader import render_skill_reference

    text = render_skill_reference('biocheminsight-text-models', f'references/{TASK}_prompt.md', {
        'REQUESTED_JSON': json.dumps(request['requested'], ensure_ascii=False, indent=1),
        'COLUMNS_JSON': json.dumps(request['columns'], ensure_ascii=False, indent=1),
        'SOURCES_JSON': json.dumps(request['sources'], ensure_ascii=False),
    })
    return text + '\n\nStandard assay classes for assay_class:\n' + standard_summary() + '\n'


def response_schema(column_ids: list[str], requested_ids: set[str], classes: tuple[str, ...]) -> dict[str, Any]:
    text = {'type': 'string'}
    citation = {
        'type': 'object',
        'additionalProperties': False,
        'required': ['source_id', 'quote'],
        'properties': {'source_id': {'type': 'string'}, 'quote': {'type': 'string', 'minLength': 1}},
    }
    evidence = {'type': 'array', 'minItems': 1, 'maxItems': MAX_EVIDENCE, 'items': citation}
    positive = {'type': 'integer', 'minimum': 1}
    column = {
        'type': 'object',
        'additionalProperties': False,
        'required': sorted(COLUMN_KEYS),
        'properties': {
            'column_id': {'type': 'string', 'enum': column_ids},
            'role': {'type': 'string', 'enum': list(ROLES)},
            'assay_id': {'anyOf': [positive, {'type': 'null'}]},
            'confidence': {'type': 'string', 'enum': list(CONFIDENCE)},
            'evidence': evidence,
            'reason': {'type': 'string', 'minLength': 1},
        },
    }
    assay = {
        'type': 'object',
        'additionalProperties': False,
        'required': sorted(ASSAY_KEYS),
        'properties': {
            'assay_id': positive,
            'requested_id': {'type': ['string', 'null'], 'enum': [*sorted(requested_ids), None]},
            'target': text,
            'endpoint': {'type': 'string', 'minLength': 1},
            'unit': text,
            'conditions': text,
            'source_kind': {'type': 'string', 'enum': list(KINDS)},
            'assay_class': {'type': 'string', 'enum': list(classes)},
            'result_type': text,
            'evidence': evidence,
            'reason': {'type': 'string', 'minLength': 1},
        },
    }
    return {
        'type': 'object',
        'additionalProperties': False,
        'required': ['status', 'columns', 'assays', 'reason'],
        'properties': {
            'status': {'type': 'string', 'enum': ['completed', 'insufficient_evidence']},
            'columns': {'type': 'array', 'minItems': len(column_ids), 'maxItems': len(column_ids), 'items': column},
            'assays': {'type': 'array', 'minItems': 1, 'items': assay},
            'reason': text,
        },
    }


def canonical_name(assay: dict) -> str:
    from utils.measurement_evidence import is_result_label, measurement_column

    endpoint = _text(assay.get('endpoint'))
    if not is_result_label(endpoint):
        raise ValueError(f"assay {assay.get('assay_id')}: endpoint {endpoint!r} must name a measured quantity")
    return measurement_column({
        'endpoint': endpoint, 'target': _text(assay.get('target')), 'unit': _text(assay.get('unit')),
        'conditions': _text(assay.get('conditions')), 'source_kind': assay.get('source_kind') or 'unknown',
    })


def _group(name, assay: dict) -> dict:
    return {
        'name': name, 'target': _text(assay.get('target')), 'endpoint': _text(assay.get('endpoint')),
        'unit': _text(assay.get('unit')), 'conditions': _text(assay.get('conditions')),
        'source_kind': assay.get('source_kind') or 'unknown', 'assay_class': assay.get('assay_class') or 'Other',
        'result_type': _text(assay.get('result_type')), 'requested': [], 'evidence': [],
        'reason': _text(assay.get('reason')), 'columns': [], 'assay_ids': [],
    }


def parse_response(text: str, request: dict) -> dict:
    from utils.model_harness import ModelContractError, ModelEvidenceError, require_json_object

    payload = require_json_object(text, TASK, allow_wrapped=False)
    errors = []
    if set(payload) != {'status', 'columns', 'assays', 'reason'}:
        errors.append('$: expected exactly status, columns, assays, reason')
    status, reason = payload.get('status'), payload.get('reason')
    if not isinstance(reason, str):
        errors.append('$.reason: must be a string')
    if status == 'insufficient_evidence':
        if payload.get('columns') != [] or payload.get('assays') != [] or not isinstance(reason, str) or not reason.strip():
            raise ModelContractError(f'{TASK} insufficient_evidence requires empty columns and assays and a non-empty reason')
        raise ModelEvidenceError(f'{TASK}: {reason}')
    if status != 'completed':
        errors.append('$.status: must be completed or insufficient_evidence')
    sources = {item['source_id']: fold_text(item['text']) for item in request['sources']}

    def verified(items, path):
        kept = []
        if not isinstance(items, list) or not items:
            errors.append(f'{path}: must cite at least one supplied source')
            return kept
        if len(items) > MAX_EVIDENCE:
            errors.append(f'{path}: cites more than {MAX_EVIDENCE} sources')
        for number, item in enumerate(items[:MAX_EVIDENCE]):
            at = f'{path}[{number}]'
            if not isinstance(item, dict) or set(item) != {'source_id', 'quote'}:
                errors.append(f'{at}: expected exactly source_id, quote')
                continue
            quote = fold_text(item.get('quote'))
            if not isinstance(item.get('source_id'), str) or item['source_id'] not in sources:
                errors.append(f'{at}.source_id: must reference a supplied source ID')
            elif not quote or quote not in sources[item['source_id']]:
                errors.append(f"{at}.quote: must be copied verbatim from source {item['source_id']}")
            else:
                kept.append({'source_id': item['source_id'], 'quote': _text(item['quote'])[:QUOTE_CHARS]})
        return kept

    expected = {column['column_id'] for column in request['columns']}
    decided, column_evidence = {}, {}
    raw = payload.get('columns')
    if not isinstance(raw, list):
        errors.append('$.columns: must be a list with exactly one decision per column')
        raw = []
    for number, decision in enumerate(raw):
        at = f'$.columns[{number}]'
        if not isinstance(decision, dict):
            errors.append(f'{at}: must be an object')
            continue
        if set(decision) != COLUMN_KEYS:
            errors.append(f'{at}: expected exactly ' + ', '.join(sorted(COLUMN_KEYS)))
        cid = decision.get('column_id')
        if cid not in expected:
            errors.append(f'{at}.column_id: must reference a supplied column ID')
        elif cid in decided:
            errors.append(f'{at}.column_id: duplicate decision for {cid}')
        else:
            decided[cid] = decision
            column_evidence[cid] = verified(decision.get('evidence'), f'{at}.evidence')
        if decision.get('confidence') not in CONFIDENCE:
            errors.append(f'{at}.confidence: must be high, medium or low')
        role, aid = decision.get('role'), decision.get('assay_id')
        if role not in ROLES:
            errors.append(f'{at}.role: must be result, subject, condition or other')
        if role == 'result' and (type(aid) is not int or aid < 1):
            errors.append(f'{at}.assay_id: a result column must name the positive integer ID of the assay it measures')
        if role != 'result' and aid is not None:
            errors.append(f'{at}.assay_id: a {role} column measures no assay; assay_id must be null')
        if not isinstance(decision.get('reason'), str) or not decision['reason'].strip():
            errors.append(f'{at}.reason: must be a non-empty source-based explanation')
    if missing := expected - decided.keys():
        errors.append('$.columns: missing column IDs ' + ', '.join(sorted(missing)))

    assays, members, assay_evidence, assay_names = {}, {}, {}, {}
    raw = payload.get('assays')
    if not isinstance(raw, list) or not raw:
        errors.append('$.assays: must describe every assay')
        raw = []
    for number, assay in enumerate(raw):
        at = f'$.assays[{number}]'
        if not isinstance(assay, dict):
            errors.append(f'{at}: must be an object')
            continue
        if set(assay) != ASSAY_KEYS:
            errors.append(f'{at}: expected exactly ' + ', '.join(sorted(ASSAY_KEYS)))
        aid = assay.get('assay_id')
        if type(aid) is not int or aid < 1:
            errors.append(f'{at}.assay_id: must be a positive integer')
            continue
        if aid in assays:
            errors.append(f'{at}.assay_id: duplicate description of assay {aid}')
            continue
        assays[aid] = assay
        members[aid] = []
        assay_evidence[aid] = verified(assay.get('evidence'), f'{at}.evidence')
        for key in TEXT_FIELDS:
            if not isinstance(assay.get(key), str):
                errors.append(f'{at}.{key}: must be a string')
        for key in ('endpoint', 'reason'):
            if not isinstance(assay.get(key), str) or not assay[key].strip():
                errors.append(f'{at}.{key}: must be a non-empty string')
        if assay.get('source_kind') not in KINDS:
            errors.append(f'{at}.source_kind: must be experimental, predicted, calculated or unknown')
        if assay.get('assay_class') not in request['classes']:
            errors.append(f'{at}.assay_class: must be a standard assay class or Other')
        if assay.get('requested_id') is not None and assay.get('requested_id') not in request['requested_ids']:
            errors.append(f'{at}.requested_id: must reference a supplied requested ID or be null')
    for cid, decision in decided.items():
        aid = decision.get('assay_id')
        if aid is None:
            continue
        if aid in assays:
            members[aid].append(cid)
        else:
            errors.append(f'$.columns[{cid}].assay_id: assay {aid} is not described')
    for aid, assay in assays.items():
        if not members[aid] and assay.get('requested_id') is None:
            errors.append(f'$.assays[{aid}]: covers no column and no requested assay')
        if len(members[aid]) > 1 and any(decided[cid].get('confidence') != 'high' for cid in members[aid]):
            errors.append(f'$.assays[{aid}]: columns {", ".join(members[aid])} share one assay and each requires high confidence')
        try:
            assay_names[aid] = canonical_name(assay)
        except ValueError as exc:
            errors.append(f'$.assays[{aid}]: {exc}')
    if errors:
        raise ModelContractError(f'{TASK} invalid response ({len(errors)} violations):\n' + '\n'.join(errors[:40]))

    groups: "OrderedDict[str, dict]" = OrderedDict()
    for aid, assay in sorted(assays.items()):
        group = groups.setdefault(assay_names[aid], _group(assay_names[aid], assay))
        group['assay_ids'].append(aid)
        if assay['requested_id'] is not None and assay['requested_id'] not in group['requested']:
            group['requested'].append(assay['requested_id'])
        group['evidence'].extend(item for item in assay_evidence[aid] if item not in group['evidence'])
        for cid in members[aid]:
            group['columns'].append({
                'column_id': cid, 'key': request['keys'][cid], 'assay': group['name'],
                'confidence': decided[cid]['confidence'], 'evidence': column_evidence[cid],
                'reason': decided[cid]['reason'].strip(),
            })
    non_results = [{'column_id': cid, 'key': request['keys'][cid], 'role': decided[cid]['role'],
                    'evidence': column_evidence[cid], 'reason': decided[cid]['reason'].strip()}
                   for cid in sorted(decided) if decided[cid]['role'] != 'result']
    return {'status': 'completed', 'reason': reason.strip(), 'requested': request['requested'], 'groups': list(groups.values()),
            'non_results': non_results}


def _record_from_observation(observation: dict, name: str, previous: dict) -> dict:
    from utils.measurement_evidence import visual_measurement_reason

    header = _text(observation.get('header_evidence'))
    page = observation.get('page')
    before = previous.get('assay_match') or {}
    return {
        'endpoint': str(observation.get('endpoint') or ''), 'target': str(observation.get('target') or ''),
        'source_kind': str(observation.get('source_kind') or ''), 'value': observation.get('value', ''),
        'unit': str(observation.get('unit') or ''), 'method': name, 'description': '', 'confidence': 'high',
        'reason': visual_measurement_reason(observation) if header else '', 'source_page': page,
        'assay_match': {
            'compound_id_verified_by': 'read_measurement_table', 'compound_id_verification_confidence': 'high',
            'compound_id_verification_reason': f'Identifier read from the table row on PDF page {page}',
            'verified_by': 'read_measurement_table', 'verification_confidence': 'high', 'verification_reason': header,
            'value_verified_by': 'read_measurement_table', 'value_verification_confidence': 'high',
            'value_verification_reason': header, 'target': name, 'candidate': header, 'compatible': True,
            'best_requested_assay': name, 'reason': header, 'visual_header': header,
            'visual_row': str(observation.get('evidence') or ''), 'visual_page': page,
            'visual_table_index': observation.get('table_index'), 'visual_source_cell': observation.get('source_cell'),
            'visual_ocr_cell': observation.get('ocr_cell'),
            'visual_source_block': observation.get('source_block'),
            'visual_table_caption': str(observation.get('table_caption') or ''),
            **({'structure_id_supported': False} if before.get('structure_id_supported') is False else {}),
        },
    }


def _label(canonical: str, observation: dict) -> str:
    qualifier = str(observation.get('qualifier') or '').strip()
    return f'{canonical} · {qualifier}' if qualifier else canonical


def _renamed(record: dict, canonical: str) -> dict:
    record = dict(record)
    match = dict(record.get('assay_match') or {})
    if match:
        match['best_requested_assay'] = canonical
        match['target'] = canonical
        record['assay_match'] = match
        record['method'] = canonical
    return record


def _described(record: dict, group: dict | None) -> dict:
    match = record.get('assay_match')
    if not group or not isinstance(match, dict) or match.get('value_verified_by') != 'read_measurement_table':
        return record
    record = dict(record)
    if group['endpoint']:
        record['endpoint'] = group['endpoint']
    if group['target']:
        record['target'] = group['target']
    if group['unit'] and not str(record.get('unit') or '').strip():
        record['unit'] = group['unit']
    return record


def apply_resolution(assay_dicts, resolution: dict) -> "OrderedDict[str, dict]":
    from activity_parser import merge_assay_results

    described = {group['name']: group for group in resolution['groups']}
    by_column = {column['key']: group['name'] for group in resolution['groups'] for column in group['columns']}
    owners: dict[str, list[str]] = {}
    for group in resolution['groups']:
        for rid in group['requested']:
            owners.setdefault(rid, []).append(group['name'])
    by_requested = {rid: names[0] for rid, names in owners.items() if len(names) == 1}
    requested_ids = {item['name']: item['requested_id'] for item in resolution.get('requested', [])}
    resolved: "OrderedDict[str, dict]" = OrderedDict((group['name'], {}) for group in resolution['groups'])
    for name, records in (assay_dicts or {}).items():
        for subject, record in (records or {}).items():
            if not isinstance(record, dict):
                continue
            observations = record.get('condition_observations')
            groups: "OrderedDict[str, list]" = OrderedDict()
            for item in _readings(record):
                canonical = by_column.get(source_location(item)) or by_requested.get(requested_ids.get(name)) or name
                groups.setdefault(canonical, []).append(item)
            for canonical, items in groups.items():
                if observations:
                    first = _record_from_observation(items[0], canonical, record)
                    new = first if len(items) == 1 else {
                        **first,
                        'condition_observations': [{**item, 'column': _label(canonical, item)} for item in items],
                    }
                else:
                    new = _renamed(record, canonical)
                merge_assay_results(resolved.setdefault(canonical, {}), {subject: _described(new, described.get(canonical))})
    return OrderedDict((name, records) for name, records in resolved.items() if records)


def save_resolution(output_dir, resolution: dict) -> None:
    payload = {key: value for key, value in resolution.items() if key in {'status', 'reason', 'requested', 'groups', 'names'}}
    path = Path(output_dir) / RESOLUTION_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
    temporary.replace(path)


def load_resolution(output_dir) -> dict:
    try:
        data = json.loads((Path(output_dir) / RESOLUTION_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def resolved_names(output_dir) -> list[str]:
    return [str(name) for name in load_resolution(output_dir).get('names') or [] if str(name).strip()]


def realised_names(output_dir) -> set[str]:
    resolution = load_resolution(output_dir)
    requested = {item['requested_id']: item['name'] for item in resolution.get('requested', [])}
    return {requested[rid] for group in resolution.get('groups', []) for rid in group.get('requested', []) if rid in requested}


STEP_COLUMNS = 6
STEP_CHARS = 60000


def _column_parts(request: dict, send, concurrency=1) -> list[tuple[dict, dict]]:
    from utils.model_harness import ModelContractError
    from utils.model_steps import run_item_steps

    def part_of(columns):
        cited = {source for column in columns for source in column['sources']}
        return {**request, 'columns': columns, 'sources': [item for item in request['sources'] if item['source_id'] in cited]}

    def decide(columns, depth):
        part = part_of(columns)
        return [(send(part, depth), part)]

    def salvage(columns, exc):
        complete = exc.complete[0] if exc.complete else {}
        decided = complete.get('columns')
        if not isinstance(decided, list) or not isinstance(complete.get('assays'), list):
            return ()
        kept = []
        for column, decision in zip(columns, decided):
            if not isinstance(decision, dict) or decision.get('column_id') != column['column_id']:
                break
            kept.append(column)
        if not kept:
            return ()
        part = part_of(kept)
        answer = json.dumps({'status': 'completed', 'reason': 'decided before the output limit',
                             'columns': decided[:len(kept)], 'assays': complete['assays']})
        try:
            return kept, [(parse_response(answer, part), part)]
        except ModelContractError:
            return ()

    return run_item_steps(request['columns'], lambda columns: len(prompt(part_of(columns))), decide,
                          size=STEP_COLUMNS, budget=STEP_CHARS, concurrency=concurrency, splits=2, salvage=salvage, reasks=1)


def assay_descriptions(request: dict, parts: list[tuple[dict, dict]]) -> list[tuple[dict, dict]]:
    columns = {column['column_id']: column for column in request['columns']}
    requested = {item['requested_id']: item['name'] for item in request['requested']}
    descriptions = []
    for number, (resolution, part) in enumerate(parts, 1):
        sources = {source['source_id']: source for source in part['sources']}
        for group in resolution['groups']:
            descriptions.append(({
                'key': f'{number}:{group["assay_ids"][0]}',
                **{field: group[field] for field in (*TEXT_FIELDS, 'endpoint', 'source_kind', 'assay_class', 'reason')},
                'requested': [requested[rid] for rid in group['requested']],
                'evidence': [{'kind': sources[item['source_id']]['kind'], 'page': sources[item['source_id']]['page'],
                              'quote': item['quote']} for item in group['evidence']],
                'columns': [{'page': columns[item['column_id']]['page'], 'header': columns[item['column_id']]['header'],
                             'caption': columns[item['column_id']]['caption'], 'symbols': columns[item['column_id']]['symbols'],
                             'reason': item['reason']} for item in group['columns']],
            }, group))
    return descriptions


def merge_prompt(descriptions: list[tuple[dict, dict]]) -> str:
    from utils.assay_context import standard_summary
    from utils.skill_prompt_loader import render_skill_reference

    text = render_skill_reference('biocheminsight-text-models', f'references/{MERGE_TASK}_prompt.md', {
        'ASSAYS_JSON': json.dumps([item for item, _ in descriptions], ensure_ascii=False, indent=1),
    })
    return text + '\n\nStandard assay classes for assay_class:\n' + standard_summary() + '\n'


def merge_schema(keys: list[str], classes: tuple[str, ...]) -> dict[str, Any]:
    text = {'type': 'string'}
    return {
        'type': 'object',
        'additionalProperties': False,
        'required': ['assays', 'reason'],
        'properties': {
            'assays': {'type': 'array', 'minItems': 1, 'items': {
                'type': 'object',
                'additionalProperties': False,
                'required': sorted(MERGE_KEYS),
                'properties': {
                    'keys': {'type': 'array', 'minItems': 1, 'items': {'type': 'string', 'enum': keys}},
                    'target': text,
                    'endpoint': {'type': 'string', 'minLength': 1},
                    'unit': text,
                    'conditions': text,
                    'source_kind': {'type': 'string', 'enum': list(KINDS)},
                    'assay_class': {'type': 'string', 'enum': list(classes)},
                    'result_type': text,
                    'reason': {'type': 'string', 'minLength': 1},
                },
            }},
            'reason': text,
        },
    }


def parse_merge(text: str, descriptions: list[tuple[dict, dict]], request: dict) -> dict:
    from utils.model_harness import ModelContractError, require_json_object

    payload = require_json_object(text, MERGE_TASK, allow_wrapped=False)
    errors = []
    if set(payload) != {'assays', 'reason'}:
        errors.append('$: expected exactly assays, reason')
    if not isinstance(payload.get('reason'), str):
        errors.append('$.reason: must be a string')
    raw = payload.get('assays')
    if not isinstance(raw, list):
        errors.append('$.assays: must be a list of assays')
        raw = []
    members = {item['key']: group for item, group in descriptions}
    assays, united = [], []
    for number, assay in enumerate(raw):
        at = f'$.assays[{number}]'
        if not isinstance(assay, dict):
            errors.append(f'{at}: must be an object')
            continue
        if set(assay) != MERGE_KEYS:
            errors.append(f'{at}: expected exactly ' + ', '.join(sorted(MERGE_KEYS)))
        keys = assay.get('keys')
        if not isinstance(keys, list) or not keys or any(key not in members for key in keys):
            errors.append(f'{at}.keys: must name keys of the supplied descriptions')
            continue
        united.extend(keys)
        for key in (*TEXT_FIELDS, 'endpoint', 'reason'):
            if not isinstance(assay.get(key), str):
                errors.append(f'{at}.{key}: must be a string')
        for key in ('endpoint', 'reason'):
            if isinstance(assay.get(key), str) and not assay[key].strip():
                errors.append(f'{at}.{key}: must be a non-empty string')
        if assay.get('source_kind') not in KINDS:
            errors.append(f'{at}.source_kind: must be experimental, predicted, calculated or unknown')
        if assay.get('assay_class') not in request['classes']:
            errors.append(f'{at}.assay_class: must be a standard assay class or Other')
        assays.append(assay)
    if sorted(united) != sorted(members):
        errors.append('$.assays: must unite every description key exactly once')
    if not assays:
        errors.append('$.assays: must describe every assay')
    names = []
    for number, assay in enumerate(assays):
        try:
            names.append(canonical_name(assay))
        except ValueError as exc:
            errors.append(f'$.assays[{number}]: {exc}')
    if errors:
        raise ModelContractError(f'{MERGE_TASK} invalid response ({len(errors)} violations):\n' + '\n'.join(errors[:40]))

    groups: "OrderedDict[str, dict]" = OrderedDict()
    for name, assay in zip(names, assays):
        group = groups.setdefault(name, {**_group(name, assay), 'assay_ids': [], 'requested': [], 'evidence': [], 'columns': []})
        for key in assay['keys']:
            member = members[key]
            for field in ('assay_ids', 'requested', 'evidence'):
                group[field].extend(item for item in member[field] if item not in group[field])
            group['columns'].extend({**column, 'assay': name} for column in member['columns'])
    return {'status': 'completed', 'reason': payload['reason'].strip(), 'groups': list(groups.values())}


def _merge(request: dict, parts: list[tuple[dict, dict]], send) -> dict:
    resolution = parts[0][0] if len(parts) == 1 else send(assay_descriptions(request, parts))
    resolution = {**resolution, 'requested': request['requested']}
    _order(resolution)
    return resolution


def _order(resolution: dict) -> None:
    order = {item['requested_id']: number for number, item in enumerate(resolution.get('requested', []))}
    resolution['groups'].sort(key=lambda group: (
        min((order.get(rid, len(order)) for rid in group['requested']), default=len(order)), group['name']))


def resolve_assay_columns(assay_dicts, requested, output_dir, *, audit_path=None, check_cancel=None) -> "OrderedDict[str, dict]":
    from utils.assay_context import load_page_text
    from utils.llm_utils import LLM_TEXT_MODEL_CONCURRENCY, run_text_json_task

    requested = [str(name).strip() for name in (requested or []) if str(name).strip()]
    request = build_request(assay_dicts, requested, load_page_text(output_dir))
    if not request['columns']:
        save_resolution(output_dir, {'status': 'skipped', 'reason': 'No table columns were read', 'requested': request['requested'], 'names': requested, 'groups': []})
        return OrderedDict(assay_dicts or {})
    if check_cancel:
        check_cancel()

    def send(part, depth):
        if check_cancel:
            check_cancel()
        return run_text_json_task(
            task_name=TASK,
            prompt=prompt(part),
            parser=lambda text: parse_response(text, part),
            response_schema=response_schema(
                [column['column_id'] for column in part['columns']], part['requested_ids'], part['classes']),
            audit_path=audit_path,
            timeout_seconds=150,
            metadata={
                'column_count': len(request['columns']),
                'part': [column['column_id'] for column in part['columns']],
                'source_count': len(request['sources']),
                'requested': requested,
                'split': depth,
                'source_sha256': hashlib.sha256(json.dumps(request['sources'], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16],
            },
        )

    parts = _column_parts(request, send, LLM_TEXT_MODEL_CONCURRENCY)

    def merge(descriptions):
        if check_cancel:
            check_cancel()
        return run_text_json_task(
            task_name=MERGE_TASK,
            prompt=merge_prompt(descriptions),
            parser=lambda text: parse_merge(text, descriptions, request),
            response_schema=merge_schema([item['key'] for item, _ in descriptions], request['classes']),
            audit_path=audit_path,
            timeout_seconds=150,
            metadata={'scope': 'assay_identity', 'parts': len(parts), 'assays': len(descriptions), 'requested': requested},
        )

    resolution = _merge(request, parts, merge)
    resolved = apply_resolution(assay_dicts, resolution)
    resolution['names'] = list(resolved)
    save_resolution(output_dir, resolution)
    return resolved
