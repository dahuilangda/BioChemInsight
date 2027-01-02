from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

TASK = 'resolve_subjects'
STRUCTURE = 'structure'
SEQUENCE_ID = 'sequence_id'
SEQUENCE_LABEL = 'sequence_label'
FIXED = (STRUCTURE, SEQUENCE_ID, SEQUENCE_LABEL)
MAX_OVERLAPS = 200


def page_layouts(output_dir, pages) -> dict[int, dict]:
    layouts = {}
    for page in pages:
        path = Path(output_dir) / 'assay_layout' / f'{page}.json'
        if not path.is_file():
            continue
        try:
            layout = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if isinstance(layout, dict):
            layouts[page] = layout
    return layouts


def table_namespaces(layouts) -> list[dict]:
    from utils.ocr_tables import reading_units

    tables, previous = [], None
    for page, layout in sorted(layouts.items()):
        for unit in reading_units(layout):
            text = unit.text
            tables.append({
                'key': f't{page}.{unit.index}', 'page': page, 'rows': unit.rows,
                'first_rows': [row[:4] for row in text[:3]],
                'row_ids': [row[0] for row in text[1:] if row and row[0]][:12],
                'context': unit.context[-400:], 'after': previous,
            })
            previous = tables[-1]['key']
    return tables


def sequence_evidence(structure_records) -> tuple[dict, dict, dict]:
    from utils.compound_id_utils import normalize_compound_id_text

    by_ref, by_label, structure_pages = defaultdict(list), defaultdict(list), defaultdict(set)
    for row in structure_records or []:
        if not isinstance(row, dict):
            continue
        identifier = normalize_compound_id_text(row.get('COMPOUND_ID'))
        if row.get('STRUCTURE_TYPE') == 'sequence_only':
            text = ' '.join(str(row.get('SEQUENCE_TEXT') or '').split())[:80]
            ref = normalize_compound_id_text(row.get('SEQUENCE_REF'))
            if ref and text:
                by_ref[ref].append({'page': row.get('PAGE_NUM'), 'sequence': text})
            elif identifier and text:
                by_label[identifier].append({'page': row.get('PAGE_NUM'), 'sequence': text})
        elif identifier and str(row.get('PAGE_NUM') or '').isdigit():
            structure_pages[identifier].add(int(row['PAGE_NUM']))
    return by_ref, by_label, structure_pages


def readings(read_pages) -> dict:
    from utils.compound_id_utils import normalize_compound_id_text

    printed = defaultdict(lambda: defaultdict(list))
    for _, _, tables in read_pages or []:
        for values in (tables or {}).values():
            for subject, value in values.items():
                match = value.get('assay_match') or {}
                table = (match.get('visual_ocr_cell') or {}).get('table')
                if table is None or match.get('visual_page') is None:
                    continue
                cells = printed[(int(match['visual_page']), int(table))][normalize_compound_id_text(subject)]
                if len(cells) < 4 and str(value.get('value') or '').strip():
                    cells.append([match.get('visual_header') or match.get('candidate') or '', str(value['value'])])
    return printed


def build_request(layouts, structure_records, official_ids, read_pages=()) -> dict:
    from utils.compound_id_utils import normalize_compound_id_text

    tables = table_namespaces(layouts)
    by_ref, by_label, structure_pages = sequence_evidence(structure_records)
    printed = readings(read_pages)
    official = {normalize_compound_id_text(name) for name in (official_ids or []) if normalize_compound_id_text(name)}
    official |= set(structure_pages)
    where = defaultdict(set)
    for table in tables:
        for identifier in printed.get((table['page'], int(table['key'].split('.')[1])), {}):
            where[identifier].add(table['key'])
    for identifier in official:
        where[identifier].add(STRUCTURE)
    for identifier in by_ref:
        where[identifier].add(SEQUENCE_ID)
    for identifier in by_label:
        where[identifier].add(SEQUENCE_LABEL)
    overlaps = []
    for identifier, namespaces in sorted(where.items(), key=lambda item: (len(item[0]), item[0])):
        if len(namespaces) < 2 or not identifier:
            continue
        evidence = [{'key': SEQUENCE_ID, **item} for item in by_ref.get(identifier, [])[:1]]
        evidence += [{'key': SEQUENCE_LABEL, **item} for item in by_label.get(identifier, [])[:1]]
        if structure_pages.get(identifier):
            evidence.append({'key': STRUCTURE, 'pages': sorted(structure_pages[identifier])[:4]})
        evidence += [{'key': table['key'], 'values': printed[(table['page'], int(table['key'].split('.')[1]))][identifier]}
                     for table in tables if table['key'] in namespaces and printed[(table['page'], int(table['key'].split('.')[1]))].get(identifier)]
        overlaps.append({'id': identifier, 'where': sorted(namespaces), 'evidence': evidence})
    overlaps = overlaps[:MAX_OVERLAPS]
    return {
        'structures': {'count': len(official), 'label_examples': sorted(official)[:40]},
        'tables': tables,
        'overlaps': overlaps,
    }


def prompt(request: dict) -> str:
    from utils.skill_prompt_loader import render_skill_reference

    return render_skill_reference(
        'biocheminsight-text-models', f'references/{TASK}_prompt.md',
        {'REQUEST_JSON': json.dumps(request, ensure_ascii=False)},
    )


def expected_keys(request: dict) -> set[str]:
    keys = {table['key'] for table in request['tables']} | {SEQUENCE_ID, SEQUENCE_LABEL}
    return keys | {STRUCTURE} if request['structures']['count'] else keys


def response_schema(request: dict) -> dict:
    members = {'type': 'array', 'minItems': 1, 'items': {'type': 'string', 'enum': sorted(expected_keys(request))}}
    verdicts = {'type': 'array', 'minItems': 0, 'maxItems': 0, 'items': {'type': 'object'}}
    if request['overlaps']:
        verdicts = {'type': 'array', 'minItems': len(request['overlaps']), 'maxItems': len(request['overlaps']), 'items': {
            'type': 'object', 'additionalProperties': False, 'required': ['id', 'same_substance'],
            'properties': {'id': {'type': 'string', 'enum': [item['id'] for item in request['overlaps']]},
                           'same_substance': {'type': 'boolean'}},
        }}
    return {
        'type': 'object', 'additionalProperties': False, 'required': ['groups', 'overlaps', 'reason'],
        'properties': {
            'groups': {'type': 'array', 'minItems': 1, 'items': {
                'type': 'object', 'additionalProperties': False, 'required': ['name', 'members'],
                'properties': {'name': {'type': 'string', 'minLength': 1}, 'members': members},
            }},
            'overlaps': verdicts,
            'reason': {'type': 'string', 'minLength': 1},
        },
    }


def parse_response(text: str, request: dict) -> 'SubjectNamespaces':
    from utils.model_harness import ModelContractError, require_json_object

    payload = require_json_object(text, TASK)
    if set(payload) != {'groups', 'overlaps', 'reason'} or not all(isinstance(payload[key], list) for key in ('groups', 'overlaps')):
        raise ModelContractError(f'{TASK}: expected exactly groups, overlaps and reason')
    placement = {}
    for number, group in enumerate(payload['groups']):
        at = f'$.groups[{number}]'
        if not isinstance(group, dict) or set(group) != {'name', 'members'} or not str(group['name']).strip() or not isinstance(group['members'], list):
            raise ModelContractError(f'{at}: expected exactly name and members with a non-empty name')
        for member in group['members']:
            if member not in expected_keys(request):
                raise ModelContractError(f'{at}.members: {member!r} is not a supplied namespace')
            if member in placement:
                raise ModelContractError(f'{at}.members: {member!r} is placed in two groups')
            placement[member] = group['name'].strip()
    if missing := sorted(expected_keys(request) - placement.keys()):
        raise ModelContractError(f'$.groups: every namespace must be placed exactly once; missing {", ".join(missing[:8])}')
    expected = [item['id'] for item in request['overlaps']]
    verdicts = {}
    for number, verdict in enumerate(payload['overlaps']):
        if not isinstance(verdict, dict) or set(verdict) != {'id', 'same_substance'} or type(verdict['same_substance']) is not bool:
            raise ModelContractError(f'$.overlaps[{number}]: expected exactly id and a boolean same_substance')
        if verdict['id'] not in expected or verdict['id'] in verdicts:
            raise ModelContractError(f'$.overlaps[{number}].id: {verdict["id"]!r} must name each supplied overlap once')
        verdicts[verdict['id']] = verdict['same_substance']
    if len(verdicts) != len(expected):
        raise ModelContractError(f'$.overlaps: decide every overlap; {len(expected) - len(verdicts)} are missing')
    return SubjectNamespaces(placement, {identifier for identifier, same in verdicts.items() if same})


class SubjectNamespaces:
    def __init__(self, placement: dict, shared: set):
        self.placement = placement
        self.shared = set(shared)
        self.structure_group = placement.get(STRUCTURE)

    @classmethod
    def uniform(cls):
        return cls({STRUCTURE: 'compound'}, set())

    def keyed(self, values: dict) -> dict:
        keyed = {}
        for identifier, value in values.items():
            match = value.get('assay_match') or {}
            table = (match.get('visual_ocr_cell') or {}).get('table')
            key, separate = self.separate(match.get('visual_page'), table, match.get('visual_identifier_header'), identifier)
            if separate:
                match['structure_id_supported'] = False
                match['subject_namespace'] = self.placement.get(f't{match.get("visual_page")}.{table}')
            keyed.setdefault(key, value)
        return keyed

    def separate(self, page, table, header, identifier) -> tuple[str, bool]:
        from utils.compound_id_utils import normalize_compound_id_text

        group = self.placement.get(f't{page}.{table}')
        if group is None or group == self.structure_group or normalize_compound_id_text(identifier) in self.shared:
            return identifier, False
        return f'{header} {identifier}' if header else f'{group} {identifier}', True


def resolve_subjects(layouts, structure_records, official_ids, read_pages=(), *, audit_path=None, check_cancel=None) -> SubjectNamespaces:
    from utils.llm_utils import run_text_json_task

    request = build_request(layouts, structure_records, official_ids, read_pages)
    if not request['tables']:
        return SubjectNamespaces.uniform()
    if check_cancel:
        check_cancel()
    return run_text_json_task(
        task_name=TASK, prompt=prompt(request), parser=lambda text: parse_response(text, request),
        response_schema=response_schema(request), audit_path=audit_path, timeout_seconds=150,
        metadata={'scope': 'subject_namespaces', 'tables': len(request['tables']), 'overlaps': len(request['overlaps'])},
    )
