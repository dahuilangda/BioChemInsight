from __future__ import annotations

import json
import hashlib
import os
import re
import unicodedata
from pathlib import Path

from utils.assay_columns import fold_text
from utils.ocr_tables import normalise_bbox, reading_units
from utils.word_locator import layout_words, to_page

import constants
from utils import perception_provider
from utils.vision_schema import measurement_schema
from utils.compound_id_utils import RECORDLESS_ROLES, is_nonfinal_label
from utils.compound_labels import complete_compound_label

KINDS = {'experimental', 'predicted', 'calculated', 'unknown'}
IDENTIFIER_SOURCES = ('drawing', 'heading', 'none', 'unresolved')
PRINTED_SOURCES = frozenset({'drawing', 'heading'})
STRUCTURE_VIEWS = ('page', 'spread', 'following')
STRUCTURE_ROLES = frozenset({'final_product', 'product', 'intermediate', 'reactant', 'reagent_or_condition',
                             'table_entry', 'standalone_compound', 'unknown'})
SHARED_PAGE_BOXES = range(2, 13)
GENERIC_TYPE = 'markush'
IDENTIFIER_EVIDENCE = {
    'drawing': 'Whole page reading: identifier printed with the drawing',
    'heading': 'Whole page reading: identifier from the record heading',
    'none': 'Whole page reading: no identifier printed for the drawing',
}
MEASUREMENT_DISCOVERY_DPI = int(getattr(constants, 'MEASUREMENT_DISCOVERY_DPI', 150))
_TRAILING_PARENTHETICAL = re.compile(r'\s*\([^()]*\)\s*$')
_UNIT = r'(?:[pnmuµμ]?M|[µμmunp]?g/mL|h|hrs?|hours?|min|minutes?|sec|seconds?|days?)'
_NUMERIC_OR_UNIT = re.compile(rf'[\W\d]+(?:[eE][+-]?\d+)?(?:\s*{_UNIT})?')
_UNIT_ONLY = re.compile(rf'(?:(?i:s\.?[de]\.?m?\.?)|{_UNIT})')
READ_ATTEMPTS = 3


def measurement_reader_prompt():
    from utils.skill_prompt_loader import load_skill_reference

    return load_skill_reference('biocheminsight-vision-models', 'references/read_measurement_table_prompt.md')


def measurement_reader_revision():
    return hashlib.sha256(
        f"source_result_columns:anchors-v2:{measurement_reader_prompt()}:{measurement_reviewer_prompt()}".encode()
    ).hexdigest()


def measurement_reviewer_prompt():
    from utils.skill_prompt_loader import load_skill_reference

    return load_skill_reference('biocheminsight-vision-models', 'references/review_measurement_records_prompt.md')


def missing_result_endpoints(requested, results, realised=()):
    populated = [label for label, records in (results or {}).items() if records]
    return [
        label for label in requested
        if label not in realised and not any(result == label or result.startswith(f'{label} · ') for result in populated)
    ]


def is_result_label(value: object) -> bool:
    label = unicodedata.normalize('NFKC', str(value or '')).strip().split('__', 1)[0]
    parts = [part.strip() for part in label.split(' · ')]
    parts = [part for part in parts if part.casefold() not in KINDS]
    if not parts:
        return False
    for part in parts[:2]:
        endpoint = _TRAILING_PARENTHETICAL.sub('', part).strip()
        if not endpoint or _NUMERIC_OR_UNIT.fullmatch(endpoint):
            return False
        if _UNIT_ONLY.fullmatch(endpoint):
            return False
    return True


def result_fields(record: dict) -> dict:
    return {key: value for key, value in record.items() if is_result_label(key)}


def structure_result_fields(record: dict) -> dict:
    result = result_fields(record)
    try:
        observations = json.loads(str(record.get('BIOACTIVITY_OBSERVATIONS') or '[]'))
    except (ValueError, TypeError):
        return result
    if isinstance(observations, list):
        valid = [
            item for item in observations
            if isinstance(item, dict) and is_result_label(item.get('column'))
            and is_result_label(item.get('endpoint', item.get('column')))
            and ('value' not in item or (item['value'] is not None and str(item['value']).strip()))
        ]
        if len(valid) != len(observations):
            result['BIOACTIVITY_OBSERVATIONS'] = json.dumps(valid, ensure_ascii=False)
    return result


def normalize_unit(value):
    return unicodedata.normalize('NFKC', str(value or '')).strip().replace('μ', 'µ').replace('uM', 'µM')


def unit_key(value):
    return normalize_unit(value).replace('µ', 'u').casefold()


def normalize_assay_units(name):
    return re.sub(r'\(\s*[uμµ]M\s*\)', '(µM)', name)


def unique_assay_names(names):
    unique = {}
    for name in names:
        unique.setdefault(normalize_assay_units(name), name)
    return list(unique.values())


def assay_column_with_unit(name, unit):
    column = normalize_assay_units(name)
    unit = normalize_unit(unit)
    if unit and f'({unit})' not in column:
        return f'{column} ({unit})'
    return column


def measurement_column(observation):
    endpoint = unicodedata.normalize('NFKC', str(observation.get('endpoint') or '').strip())
    if not is_result_label(endpoint):
        raise ValueError('Invalid scientific result endpoint')
    return _format_measurement_column(observation, endpoint)


def _format_measurement_column(observation, endpoint):
    unit = normalize_unit(observation.get('unit'))
    header_unit = re.search(r'\(([^()]*)\)$', endpoint)
    if unit and header_unit and unit_key(header_unit[1]) == unit_key(unit):
        endpoint = endpoint[:header_unit.start()].rstrip()
    endpoint = re.sub(r'\s*(?:±|\+/-)\s*(?:S\.?D\.?|S\.?E\.?(?:M\.?)?|standard deviation|standard error)\s*$', '', endpoint, flags=re.IGNORECASE).strip()
    target = str(observation.get('target') or '').strip()
    target_in_endpoint = bool(target and re.search(r'(?<!\w)' + re.escape(target) + r'(?!\w)', endpoint, re.IGNORECASE))
    name = f'{target} · {endpoint}' if target and not target_in_endpoint else endpoint
    if unit:
        name += f' ({unit})'
    conditions = str(observation.get('conditions') or '').strip()
    if conditions:
        name += f' · {conditions}'
    kind = str(observation.get('source_kind') or 'unknown')
    if kind in {'predicted', 'calculated'}:
        name += f' · {kind}'
    return name


def parse_local_evidence(text, *, anchors):
    from utils.model_harness import extract_json_content
    content = extract_json_content(text)
    if content is None:
        raise ValueError('Local evidence returned no JSON object')
    payload = json.loads(content)
    for key in ('compound_id', 'identifier_source', 'name', 'name_source', 'annotation_text', 'confidence', 'gap'):
        if not isinstance(payload.get(key), str):
            raise ValueError(f'Local evidence missing {key}')
    if payload['identifier_source'] not in IDENTIFIER_SOURCES:
        raise ValueError('Unknown identifier source')
    if payload['name_source'] not in IDENTIFIER_SOURCES:
        raise ValueError('Unknown name source')
    if payload['confidence'] not in {'high', 'medium', 'low'} or not isinstance(payload.get('observations'), list):
        raise ValueError('Invalid local evidence contract')
    subject = payload['compound_id'].strip()
    accepted, rejected = [], []
    for item in payload['observations']:
        if not isinstance(item, dict):
            raise ValueError('Observation must be an object')
        for key in ('subject_id', 'endpoint', 'target', 'unit', 'value', 'source_kind', 'evidence'):
            if not isinstance(item.get(key), str):
                raise ValueError(f'Observation missing {key}')
        if item['source_kind'] not in KINDS:
            raise ValueError('Unknown measurement provenance')
        if not subject or item['subject_id'].strip() != subject or not is_result_label(item['endpoint']) or not item['value'].strip() or not item['evidence'].strip():
            rejected.append(item)
            continue
        address = item.pop('source_id', None)
        if type(address) is not int or address not in anchors:
            raise ValueError('Local observation requires an indexed source')
        item['source_cell'] = {'box': anchors[address]}
        item['column'] = measurement_column(item)
        accepted.append(item)
    payload['observations'] = accepted
    payload['rejected_observations'] = rejected
    return payload


def parse_page_evidence(text):
    from utils.model_harness import extract_json_content
    content = extract_json_content(text)
    if content is None:
        raise ValueError('Measurement page review returned no JSON object')
    payload = json.loads(content)
    if not isinstance(payload, dict):
        raise ValueError('Measurement page review must be an object')
    decision = payload.get('decision')
    if decision not in ('results', 'no_results', 'unresolved'):
        raise ValueError('Measurement page review needs `decision` set to results, no_results or unresolved')
    if payload.get('confidence') not in ('high', 'medium', 'low'):
        raise ValueError('Invalid measurement-page confidence')
    protocol = str(payload.get('protocol')).strip().lower() in {'true', 'yes', 'y', '1'}
    protocol_evidence = payload.get('protocol_evidence')
    if protocol and (not isinstance(protocol_evidence, str) or not protocol_evidence.strip()):
        raise ValueError('A protocol page requires evidence naming its assays')
    for field in ('evidence', 'gap'):
        if not isinstance(payload.get(field), str):
            raise ValueError(f'Measurement page review requires {field}')
    endpoints = payload.get('endpoints')
    if not isinstance(endpoints, list):
        raise ValueError('Measurement page review requires endpoints')
    if decision == 'results' and not (payload['evidence'].strip() and (endpoints or payload['gap'].strip())):
        raise ValueError('Result records require source evidence and endpoints or a coverage gap')
    if decision == 'no_results' and (endpoints or not payload['evidence'].strip() or payload['gap'].strip()):
        raise ValueError('A negative review requires evidence and no endpoints or gaps')
    if decision == 'unresolved' and (endpoints or not payload['gap'].strip()):
        raise ValueError('Unresolved review requires a specific evidence gap and no confirmed endpoints')
    for item in endpoints:
        if not isinstance(item, dict) or any(not isinstance(item.get(key), str) for key in ('endpoint', 'target', 'unit', 'source_kind')):
            raise ValueError('Invalid endpoint descriptor')
        endpoint = unicodedata.normalize('NFKC', item['endpoint']).strip()
        if not endpoint or item['source_kind'] not in KINDS:
            raise ValueError('Endpoint name and measurement provenance are required')
        item['column'] = _format_measurement_column(item, endpoint)
    payload['has_result_records'] = None if decision == 'unresolved' else decision == 'results'
    payload['has_protocol'] = protocol
    return payload


def read_evidence(image_file, task, *, audit_path=None, metadata=None, preceding_text='', preceding_image=None,
                  view='', generic=False):
    from utils.llm_utils import run_vision_json_task
    from utils.skill_prompt_loader import load_skill_reference, render_skill_reference
    local = task == 'local_structure_evidence'
    if local and view not in STRUCTURE_VIEWS:
        raise ValueError(f'Unknown structure view: {view!r}')
    reference = 'local_structure_evidence_prompt.md' if local else 'discover_measurement_page_prompt.md'
    shown = ''
    if local:
        shown = load_skill_reference('biocheminsight-vision-models', f'references/views/{view}.md')
        if generic:
            shown += ' ' + load_skill_reference('biocheminsight-vision-models', 'references/views/generic.md')
    variables = {'STRUCTURE_VIEW': shown} if local else {}
    prompt = render_skill_reference('biocheminsight-vision-models', f'references/{reference}', variables)
    if task == 'discover_measurement_page':
        prompt = render_skill_reference(
            'biocheminsight-vision-models', 'references/review_measurement_scope.md',
            {'MEASUREMENT_SCOPE': prompt},
        )
    if preceding_text:
        prompt += '\n' + continuation_context(preceding_text)
    images = source_images(image_file, preceding_image)
    if local:
        from utils.source_geometry import image_anchors
        sheet = Path(image_file).with_name('local-index.png')
        anchors = image_anchors(image_file, sheet)
        if anchors:
            images = {'image_files': [*images.get('image_files', [str(image_file)]), str(sheet)]}
            prompt += f'\nThe last panel indexes the marked page. Cite the blue number above the printed value (1–{len(anchors)}).'
        else:
            prompt += '\nNo indexed regions available. Return no observations and report missing positions in gap.'
    if preceding_image and not local:
        prompt += '\nPanel 2 is the preceding page; read result rows only from panel 1.'
    return run_vision_json_task(task_name=task, **images, prompt=prompt,
        parser=(lambda text: parse_local_evidence(text, anchors=anchors)) if local else parse_page_evidence, audit_path=audit_path, metadata=metadata,
        context={'contract': 'source_result_columns' if local else 'measurement_page_review'})


def parse_structure_role(text):
    from utils.model_harness import extract_json_content
    content = extract_json_content(text)
    if content is None:
        raise ValueError('Role reading returned no JSON object')
    payload = json.loads(content)
    if (not isinstance(payload, dict) or payload.get('role') not in STRUCTURE_ROLES
            or not isinstance(payload.get('evidence'), str)):
        raise ValueError('Invalid role contract')
    return {'role': payload['role'], 'evidence': payload['evidence']}


def read_role(image_file, *, audit_path=None, metadata=None):
    from utils.llm_utils import run_vision_json_task
    from utils.skill_prompt_loader import load_skill_reference, render_skill_reference
    prompt = render_skill_reference(
        'biocheminsight-vision-models', 'references/structure_role_prompt.md',
        {'STRUCTURE_VIEW': load_skill_reference('biocheminsight-vision-models', 'references/views/page.md')})
    return run_vision_json_task(task_name='structure_role', image_file=image_file, prompt=prompt,
        parser=parse_structure_role, audit_path=audit_path, metadata=metadata)


def settled_name(evidence):
    return evidence['name'].strip() if evidence['name_source'] in PRINTED_SOURCES else ''


def identifier_verdict(evidence, record):
    source = evidence['identifier_source']
    subject = evidence['compound_id'].strip() if source in PRINTED_SOURCES else ''
    if subject and subject.casefold() == settled_name(evidence).casefold():
        subject = ''
    verified = (evidence['confidence'] == 'high' and source != 'unresolved'
                and (not subject or complete_compound_label(subject)))
    printed = str(record.get('COMPOUND_ID') or '') if record.get('ID_SOURCE') == 'document_text' else ''
    if printed and printed.casefold().split() != subject.casefold().split():
        verified = False
    return subject, verified


def reading_for_role(evidence, role):
    if str(role or '').strip().lower() not in RECORDLESS_ROLES:
        return evidence
    if evidence['identifier_source'] == 'heading':
        evidence = dict(evidence, compound_id='', identifier_source='none', gap='')
    if evidence['name_source'] == 'heading':
        evidence = dict(evidence, name='', name_source='none')
    return evidence


def role_for_label(role, subject):
    if role == 'intermediate' and subject and not is_nonfinal_label(subject):
        return 'product'
    return role


def _locked(record, field):
    value = record.get('USER_LOCKED_FIELDS')
    try:
        fields = json.loads(value) if isinstance(value, str) else []
    except (TypeError, ValueError):
        fields = []
    return isinstance(fields, list) and field in fields


def _drop_local_label(record):
    if record.get('ID_SOURCE') == 'local_label' and not _locked(record, 'COMPOUND_ID'):
        record.pop('COMPOUND_ID', None)
        record.pop('ID_CONFIDENCE', None)
        record.pop('ID_EVIDENCE', None)
        record['ID_SOURCE'] = 'none'


def _clear_measurements(record):
    try:
        current = json.loads(str(structure_result_fields(record).get('BIOACTIVITY_OBSERVATIONS') or '[]'))
    except (ValueError, TypeError):
        current = []
    for item in current if isinstance(current, list) else []:
        record.pop(item['column'], None)
        record.pop(f"{item['column']}__source_kind", None)
    record['BIOACTIVITY_OBSERVATIONS'] = '[]'
    record.update(user_measurement_edits(record))


def apply_local_evidence(record, evidence):
    previous = str(record.get('COMPOUND_ID') or '')
    subject, verified = identifier_verdict(evidence, record)
    record['LOCAL_EVIDENCE_JSON'] = json.dumps(evidence, ensure_ascii=False)
    if _locked(record, 'COMPOUND_ID'):
        if verified and subject == previous:
            record['LOCAL_EVIDENCE_STATUS'] = 'verified'
        return
    record['LOCAL_EVIDENCE_STATUS'] = 'verified' if verified else 'needs_review'
    record['PREVIOUS_ANNOTATION_TEXT'] = record.get('ANNOTATION_TEXT', '')
    record['ANNOTATION_TEXT'] = evidence['annotation_text'] if verified else ''
    if not verified:
        _drop_local_label(record)
        previous = str(record.get('COMPOUND_ID') or '')

    try:
        current = json.loads(str(structure_result_fields(record).get('BIOACTIVITY_OBSERVATIONS') or '[]'))
    except (ValueError, TypeError):
        current = []
    observations = []
    if isinstance(current, list):
        for item in current:
            if item.get('table_index') is not None and item.get('subject_id') == (subject if verified else previous):
                observations.append(item)
            else:
                column = item['column']
                record.pop(column, None)
                record.pop(f'{column}__source_kind', None)
    if verified:
        if previous and previous != subject:
            record['PREVIOUS_COMPOUND_ID'] = previous
            record['OWNERSHIP_CORRECTION'] = 'local region evidence conflicts with previous assignment'
        if record.get('ID_SOURCE') != 'document_text':
            record['COMPOUND_ID'] = subject
            record['ID_SOURCE'] = 'local_region_evidence' if subject else 'none'
            record['ID_CONFIDENCE'] = evidence['confidence']
            record['ID_EVIDENCE'] = IDENTIFIER_EVIDENCE.get(
                evidence['identifier_source'] if subject else 'none', IDENTIFIER_EVIDENCE['none'])
        name = settled_name(evidence)
        if name and not str(record.get('COMPOUND_NAME') or '').strip() and not _locked(record, 'COMPOUND_NAME'):
            record['COMPOUND_NAME'] = name
        observations.extend(evidence['observations'])
        for item in evidence['observations']:
            record[f"{item['column']}__source_kind"] = item['source_kind']
    record['BIOACTIVITY_OBSERVATIONS'] = json.dumps(observations, ensure_ascii=False)
    record.update(observation_values(record))


def _marked_page(image, core, path):
    from PIL import ImageDraw
    marked = image.copy()
    ImageDraw.Draw(marked).rectangle(core, outline='#e64a3d', width=max(3, image.width // 200))
    marked.save(path)
    return path


def _preceding_page(image_path):
    match = re.fullmatch(r'(.*page_)(\d+)(\.\w+)', str(image_path))
    if match is None or int(match.group(2)) < 2:
        return None
    path = Path(f'{match.group(1)}{int(match.group(2)) - 1}{match.group(3)}')
    return path if path.is_file() else None


def _page_views(image_path, role):
    views = [{'view': 'page'}]
    previous = _preceding_page(image_path)
    if previous and role not in RECORDLESS_ROLES:
        views.append({'view': 'spread', 'preceding_image': previous})
    following = _following_page(image_path)
    if following and role not in RECORDLESS_ROLES:
        views.append({'view': 'following', 'preceding_image': following})
    return views


def _following_page(image_path):
    match = re.fullmatch(r'(.*page_)(\d+)(\.\w+)', str(image_path))
    if match is None:
        return None
    path = Path(f'{match.group(1)}{int(match.group(2)) + 1}{match.group(3)}')
    return path if path.is_file() else None


def review_structure_regions(jobs, *, audit_path=None, require_answers=False):
    from PIL import Image
    import tempfile
    from utils.model_harness import ModelCapacityError, ModelCircuitOpenError
    reviewed = 0
    loaded_page = None
    image = None
    for job in jobs:
        row = job.get('row')
        if (row is None or row.get('ID_SOURCE') == 'manual'
                or row.get('LOCAL_EVIDENCE_STATUS') == 'verified'):
            continue
        try:
            box_path = job.get('box_json_path') or row.get('BOX_COORDS_FILE')
            image_path = job.get('page_image_path') or row.get('PAGE_IMAGE_FILE')
            if not box_path or not image_path:
                continue
            box = json.loads(Path(box_path).read_text())
            if image_path != loaded_page:
                with Image.open(image_path) as source:
                    image = source.convert('RGB')
                loaded_page = image_path
            x1, y1, x2, y2 = box['box']
            sx = image.width / box['page_width']; sy = image.height / box['page_height']
            core = (max(0, int(x1*sx)), max(0, int(y1*sy)), min(image.width, int(x2*sx)), min(image.height, int(y2*sy)))
            if core[2] - core[0] < 2 or core[3] - core[1] < 2:
                raise ValueError('Empty evidence crop')
            attempts = []
            last_error = None
            waiting = False
            generic = str(row.get('STRUCTURE_TYPE') or '').strip().lower() == GENERIC_TYPE
            with tempfile.TemporaryDirectory(prefix='bci-local-evidence-') as temporary:
                page = _marked_page(image, core, Path(temporary) / 'page.png')
                if job.get('page_structures') in SHARED_PAGE_BOXES and not row.get('ROLE_EVIDENCE'):
                    try:
                        reading = read_role(page, audit_path=audit_path, metadata={
                            'page': job.get('page_num'), 'box_file': str(box_path), 'scope': 'structure_role'})
                    except perception_provider._Deferred:
                        if require_answers:
                            raise
                        waiting = True
                    except Exception as exc:
                        if isinstance(exc, (ModelCapacityError, ModelCircuitOpenError)):
                            raise
                        print(f"Warning: structure role reading failed for page {job.get('page_num')}: {exc}")
                    else:
                        row.update(VISUAL_ROLE=reading['role'], ROLE_EVIDENCE=reading['evidence'])
                role = str(row.get('VISUAL_ROLE') or '').strip().lower()
                views = _page_views(image_path, role) if row.get('LOCAL_EVIDENCE_STATUS') != 'verified' else [{'view': 'page'}]
                for attempt, view in enumerate(views, 1):
                    try:
                        reading = read_evidence(
                            page, 'local_structure_evidence', audit_path=audit_path,
                            preceding_image=view.get('preceding_image'), view=view['view'], generic=generic,
                            metadata={'page': job.get('page_num'), 'box_file': str(box_path),
                                      'scope': 'local_ownership', 'attempt': attempt})
                    except perception_provider._Deferred:
                        raise
                    except Exception as exc:
                        last_error = exc
                        if isinstance(exc, (ModelCapacityError, ModelCircuitOpenError)):
                            break
                        continue
                    if waiting:
                        break
                    for observation in reading['observations']:
                        observation['page'] = job.get('page_num') or row['PAGE_NUM']
                    reading = reading_for_role(reading, role)
                    attempts.append(reading)
                    subject, verified = identifier_verdict(reading, row)
                    if verified and (subject or settled_name(reading)):
                        break
            if waiting:
                continue
            if not attempts:
                raise last_error
            if last_error is not None:
                row['LOCAL_EVIDENCE_ERROR'] = f'{type(last_error).__name__}: {str(last_error)[:180]}'
            else:
                row.pop('LOCAL_EVIDENCE_ERROR', None)
            verdicts = [(item, identifier_verdict(item, row)) for item in attempts]
            verified = [(item, verdict) for item, verdict in verdicts if verdict[1]]
            final, (subject, _) = verified[-1] if verified else (attempts[-1], ('', False))
            apply_local_evidence(row, final)
            if verified and row.get('ROLE_EVIDENCE'):
                row['VISUAL_ROLE'] = role_for_label(role, subject)
            row['LOCAL_EVIDENCE_ATTEMPTS'] = json.dumps(attempts, ensure_ascii=False)
            reviewed += 1
        except perception_provider._Deferred:
            if require_answers:
                raise
            continue
        except Exception as exc:
            row['LOCAL_EVIDENCE_STATUS'] = 'failed'
            row['LOCAL_EVIDENCE_ERROR'] = f'{type(exc).__name__}: {str(exc)[:180]}'
            _clear_measurements(row)
            _drop_local_label(row)
    return reviewed


_DISCOVERY_ROUNDS = 4
_DISCOVERY_ATTEMPTS = 2
_READ_AGAIN = {'timeout', 'provider_error'}


class MeasurementDiscoveryIncompleteError(RuntimeError):
    def __init__(self, failures):
        self.failures = failures
        super().__init__(f'Measurement page review incomplete on pages {sorted(failures)}')


def discover_pdf_measurements(pdf_file, pages, *, audit_path=None, progress_callback=None, check_cancel=None, checkpoint_dir=None):
    import fitz
    import tempfile
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    from utils.llm_utils import VISION_MODEL_CONCURRENCY
    from utils.model_harness import ModelCapacityError, classify_exception
    decisions = {}
    failures = {}
    completed = 0
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def record(page_number, reading):
        nonlocal completed
        decisions[page_number], markdowns[page_number] = reading
        completed += 1
        if progress_callback:
            progress_callback({'stage': 'llm', 'current': completed, 'total': len(pages),
                'message': f'Reviewed measurement evidence on {completed}/{len(pages)} pages'})

    def read(page_number):
        checkpoint = checkpoint_dir / f'{page_number}.json' if checkpoint_dir is not None else None
        if checkpoint is not None and checkpoint.is_file():
            saved = json.loads(checkpoint.read_text(encoding='utf-8'))
            return saved['decision'], saved['text']
        with tempfile.TemporaryDirectory(prefix='bci-measurement-page-') as temporary, fitz.open(pdf_file) as document:
            page = document[page_number - 1]
            image = Path(temporary) / 'page.png'
            page.get_pixmap(dpi=MEASUREMENT_DISCOVERY_DPI, alpha=False).save(image)
            text = page.get_text()
            result = read_evidence(image, 'discover_measurement_page', audit_path=audit_path,
                metadata={'page': page_number, 'scope': 'measurement_page_discovery'})
        endpoints = result['endpoints']
        decision = {
            'has_assay_data': result['has_result_records'],
            'has_protocol': bool(result.get('has_protocol')),
            'protocol_evidence': str(result.get('protocol_evidence') or ''),
            'confidence': result['confidence'],
            'assay_names': [item['column'] for item in endpoints],
            'reason': result['evidence'],
            'endpoint_descriptors': endpoints,
            'gap': result.get('gap', ''),
            'status': 'reviewed',
        }
        if checkpoint is not None:
            with tempfile.TemporaryDirectory(dir=checkpoint_dir) as temporary:
                staged = Path(temporary) / checkpoint.name
                staged.write_text(json.dumps({'decision': decision, 'text': text}, ensure_ascii=False), encoding='utf-8')
                os.replace(staged, checkpoint)
        return decision, text

    markdowns = {}
    if perception_provider.resampling_enabled():
        workers = min(4, VISION_MODEL_CONCURRENCY)
        executor = ThreadPoolExecutor(max_workers=workers)
        try:
            for _ in range(_DISCOVERY_ATTEMPTS):
                if check_cancel:
                    check_cancel()
                pending = [page for page in pages if page not in decisions
                           and (page not in failures or failures[page] in _READ_AGAIN)]
                for page in pending:
                    failures.pop(page, None)
                remaining = iter(pending)
                futures = {}
                while True:
                    if check_cancel:
                        check_cancel()
                    for _ in range(workers - len(futures)):
                        number = next(remaining, None)
                        if number is None:
                            break
                        futures[executor.submit(read, number)] = number
                    if not futures:
                        break
                    ready, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for future in ready:
                        number = futures.pop(future)
                        try:
                            reading = future.result()
                        except Exception as exc:
                            failures[number] = classify_exception(exc)
                            if isinstance(exc, ModelCapacityError):
                                remaining = iter(())
                        else:
                            record(number, reading)
        finally:
            executor.shutdown(cancel_futures=True)
    else:
        with perception_provider.CollectRequests() as batch:
            for _ in range(_DISCOVERY_ROUNDS):
                for number in pages:
                    if check_cancel:
                        check_cancel()
                    if number in decisions or number in failures:
                        continue
                    try:
                        reading = read(number)
                    except perception_provider._Deferred:
                        continue
                    except Exception as exc:
                        failures[number] = classify_exception(exc)
                    else:
                        record(number, reading)
                if not batch.flush():
                    break
    incomplete = {page: failures.get(page, 'not_reviewed') for page in pages if page not in decisions}
    if incomplete:
        raise MeasurementDiscoveryIncompleteError(incomplete)
    selected = sorted(page for page, decision in decisions.items() if decision['has_assay_data'])
    names = [name for page in selected for name in decisions[page]['assay_names']]
    decisions = {page: decisions[page] for page in sorted(decisions)}
    markdowns = {page: markdowns[page] for page in sorted(markdowns)}
    return selected, list(dict.fromkeys(names)), decisions, markdowns


def user_measurement_edits(record):
    value = record.get('USER_MEASUREMENT_EDITS')
    if not isinstance(value, str):
        return {}
    try:
        parsed = json.loads(value)
    except (ValueError, TypeError):
        return {}
    return {str(key): str(value) for key, value in parsed.items()} if isinstance(parsed, dict) else {}


def result_column(row, column):
    parameter = row.get('parameter', '').strip()
    if not parameter:
        return column
    cell = {**column, 'conditions': ' · '.join(filter(None, [column.get('conditions'), parameter]))}
    return {**cell, 'column': measurement_column(cell)}


def printed_number(text):
    match = re.search(r'[-−–]?\d+(?:[.,]\d+)*', unicodedata.normalize('NFKC', str(text)))
    if not match:
        return None
    printed = match.group(0)
    sign = -1 if printed[0] in '-−–' else 1
    digits = printed.lstrip('-−–')
    whole, *rest = re.split(r'[.,]', digits)
    if not rest:
        return sign * int(whole)
    separators = [ch for ch in digits if ch in '.,']
    if len(set(separators)) == 2:
        head, tail = digits.rsplit(separators[-1], 1)
        return sign * float(head.replace('.', '').replace(',', '') + '.' + tail)
    if separators[0] == ',' and whole != '0' and all(len(group) == 3 for group in rest):
        return sign * int(whole + ''.join(rest))
    return sign * float(whole + '.' + ''.join(rest))


def prints_value(word, value):
    printed, reported = printed_number(word), printed_number(value)
    if printed is None and reported is None:
        text = re.sub(r'[^\w+<>≤≥]', '', unicodedata.normalize('NFKC', str(value)).lower())
        return bool(text) and re.search(rf'(?<!\w){re.escape(text)}(?!\w)', unicodedata.normalize('NFKC', str(word)).lower()) is not None
    return printed == reported


def parse_measurement_table(text, *, schema=None, unit=None, final=False, assays=(), table_blocks=()):
    from utils.model_harness import extract_json_content
    if schema:
        from jsonschema import Draft202012Validator

        result = json.loads(text)
        error = next(Draft202012Validator(schema).iter_errors(result), None)
        if error:
            raise ValueError(f'Invalid measurement at {error.json_path}: {error.message}')
    else:
        result = json.loads(extract_json_content(text))
    if not isinstance(result, dict) or not isinstance(result.get('tables'), list) or not isinstance(result.get('gaps'), list):
        raise ValueError('Missing table coverage contract')
    excluded = result.get('excluded')
    if not isinstance(excluded, list) or any(
        not isinstance(item, dict) or set(item) != {'header_evidence', 'reason'}
        or not str(item['header_evidence']).strip() or not str(item['reason']).strip()
        for item in excluded
    ):
        raise ValueError('excluded must list {header_evidence, reason} for every column left out as not a result')
    absence = result.get('no_result_evidence', '')
    if not isinstance(absence, str) or (absence.strip() and (result['tables'] or result['gaps'])):
        raise ValueError('Absence evidence requires a readable page without result tables or gaps')
    for table in result['tables']:
        if not isinstance(table, dict):
            raise ValueError('Invalid table')
        columns, rows = table.get('columns'), table.get('rows')
        if not isinstance(columns, list) or not columns or not isinstance(rows, list):
            raise ValueError('Invalid table shape')
        if table.get('subject_axis') == 'columns':
            rows = [{**row, 'compound_id': column['header_evidence'], 'values': [None] * index + [cell] + [None] * (len(columns) - index - 1)}
                    for row in rows for index, (column, cell) in enumerate(zip(columns, row['values'])) if cell]
            table['rows'] = rows
        for column in columns:
            if not isinstance(column, dict):
                raise ValueError('Invalid table column')
            header = column.get('header_evidence')
            kind = column.get('source_kind')
            if not isinstance(kind, str) or kind not in KINDS or not isinstance(header, str) or not header.strip():
                raise ValueError(f"Column {column.get('endpoint')!r} lacks header_evidence or a known source_kind; copy the "
                                 'shortest exact phrase that establishes the endpoint and its provenance')
            if 'conditions' in column and not isinstance(column['conditions'], str):
                raise ValueError('Invalid result conditions')
            if 'assay' in column and not isinstance(column['assay'], str):
                raise ValueError('Invalid endpoint assignment')
            assigned = column.get('assay')
            if assigned:
                if not re.fullmatch(r'a[1-9][0-9]*', assigned) or int(assigned[1:]) > len(assays):
                    raise ValueError(f"Column {column.get('endpoint')!r} assay {assigned!r} does not name a detected assay ID")
                column['assay'] = assays[int(assigned[1:]) - 1]
                assay_unit = re.search(r'\(([^()]*)\)$', column['assay'])
                if assay_unit and normalize_unit(column.get('unit')) and unit_key(assay_unit[1]) != unit_key(column.get('unit')):
                    raise ValueError(f"Column {column.get('endpoint')!r} prints {column['unit']!r} but assay {column['assay']!r} is reported "
                                     f'in {assay_unit[1]!r}; leave assay empty for a relative change or a different unit')
            column['column'] = measurement_column(column)
        seen, kept = set(), []
        for row in list(rows):
            if not isinstance(row, dict):
                raise ValueError('Invalid table row')
            if row.get('source_block') in table_blocks:
                raise ValueError(f"Row {row.get('compound_id')!r} cites block B{row['source_block']}, which is a table read by its own request; "
                                 'report only results printed outside every table block')
            subject = row.get('compound_id')
            if not isinstance(subject, str):
                raise ValueError('Invalid row identifier')
            index = row.get('ocr_row')
            drawing_only = unit is not None and type(index) is int and 0 <= index < unit.rows and not unit.cell(index, 0).strip()
            if not subject.strip() and not drawing_only:
                raise ValueError('Missing source-owned row identifier')
            sequence_ref = row.get('sequence_ref', '')
            sequence_evidence = row.get('sequence_reference_evidence', '')
            if (
                not isinstance(sequence_ref, str) or not isinstance(sequence_evidence, str)
                or bool(sequence_ref.strip()) != bool(sequence_evidence.strip())
            ):
                raise ValueError('A sequence identifier requires a source association')
            subject_key = (unicodedata.normalize('NFKC', subject).strip(), str(row.get('parameter') or '').strip())
            if subject_key in seen and subject.strip():
                raise ValueError('Duplicate subject within table; preserve replicate context explicitly')
            seen.add(subject_key)
            cells = row.get('values')
            if not isinstance(cells, list) or len(cells) != len(columns):
                problem = (f"Row {subject!r} has {len(cells) if isinstance(cells, list) else 'no'} values for "
                           f'{len(columns)} columns; give exactly one value per column in column order, null for blanks')
                if not final:
                    raise ValueError(problem)
                result['gaps'].append(f'Rejected row: {problem}')
                continue
            row['values'], row['printed'] = [], []
            for cell in cells:
                if cell is None:
                    row['values'].append(None)
                    row['printed'].append('')
                    continue
                if not isinstance(cell, dict) or set(cell) != {'value', 'printed'}:
                    raise ValueError(f"Row {subject!r} has a cell that is not {{value, printed}}")
                value, printed = cell['value'], cell['printed']
                if value is not None and (not isinstance(value, str) or not isinstance(printed, str)
                                          or not any(prints_value(word, value) for word in printed.split())):
                    raise ValueError(f"Row {subject!r} value {value!r}: printed must be the phrase the image shows around that value")
                row['values'].append(value)
                row['printed'].append(printed)
            kept.append(row)
        rows[:] = kept
        if unit is not None:
            verify_against_ocr(table, unit, result['gaps'])
        table.pop('continued_header', None)
    return result


def printed_identifier_header(table, unit) -> str:
    if table.get('subject_axis') == 'columns':
        return ''
    caption = ''.join(str(table.get('caption') or '').split()).casefold()
    first = min((row['ocr_row'] for row in table['rows'] if type(row.get('ocr_row')) is int), default=unit.rows)
    for index in range(first - 1, -1, -1):
        text = unit.cell(index, 0).strip()
        if text and ''.join(text.split()).casefold() != caption:
            return text
    return ''


def verify_against_ocr(table, unit, gaps):
    table['identifier_header'] = printed_identifier_header(table, unit) or (table.get('continued_header') or '').strip()
    for column in table['columns']:
        if type(column.get('ocr_column')) is not int or column['ocr_column'] < 0:
            raise ValueError(f"Column {column.get('endpoint')!r} cites OCR column {column.get('ocr_column')!r}; cite a non-negative integer")
    for row in table['rows']:
        index = row.get('ocr_row')
        if type(index) is not int or index < 0:
            raise ValueError(f"Row {row.get('compound_id')!r} cites OCR row {index!r}; cite a non-negative integer")
        row['ocr_confirmed'] = []
        if index >= unit.rows:
            gaps.append(f"OCR row {index} not in the OCR grid (OCR read {unit.rows} rows): {row['compound_id']!r}")
            continue
        printed_subject = unit.cell(index, 0)
        if printed_subject and not (prints_value(printed_subject, row['compound_id']) or prints_value(row['compound_id'], printed_subject)):
            gaps.append(f"Identifier differs from OCR row {index}: {row['compound_id']!r} (OCR reads {printed_subject!r})")
        for position, (column, value) in enumerate(zip(table['columns'], row['values'])):
            if value is None or not str(value).strip():
                continue
            printed = unit.cell(index, column['ocr_column']) if column['ocr_column'] < unit.columns else ''
            if printed and prints_value(printed, value):
                row['ocr_confirmed'].append(position)
            else:
                gaps.append(f"Value differs from OCR cell r{index}c{column['ocr_column']}: {value!r} (OCR reads {printed!r})")


def nearby_result_notes(document, page_number):
    notes=[]
    for index in range(max(0,page_number-2),min(len(document),page_number)):
        for line in document[index].get_text().splitlines():
            if re.search(r'[*†‡].*[<>=≤≥]|\b(?:not tested|untested)\b',line,re.IGNORECASE):
                notes.append(f"PDF page {index+1}: {line.strip()}")
    return list(dict.fromkeys(notes))[:12]


def page_box(row, base_dir=None):
    path = row.get('BOX_COORDS_FILE') if isinstance(row, dict) else None
    if not path:
        return None
    path = Path(path)
    if not path.is_absolute() and base_dir:
        path = Path(base_dir) / path
    try:
        box = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None
    except (OSError, ValueError):
        box = None
    if not isinstance(box, dict) or len(box.get("box") or []) != 4 or not box.get("page_width") or not box.get("page_height"):
        return None
    x1, y1, x2, y2 = box['box']
    return [round(x1 / box['page_width'], 4), round(y1 / box['page_height'], 4), round(x2 / box['page_width'], 4), round(y2 / box['page_height'], 4)]


def structure_boxes_at(structure_records, page, base_dir=None) -> list[dict]:
    boxes = []
    for row in structure_records or []:
        if not isinstance(row, dict) or str(row.get('PAGE_NUM') or '') != str(page) or row.get('STRUCTURE_TYPE') == 'sequence_only':
            continue
        box = page_box(row, base_dir)
        if box:
            boxes.append({'index': len(boxes) + 1, 'page': page, 'compound_id': str(row.get('COMPOUND_ID') or '').strip(), 'box': box})
    return boxes


def _badged_page(pdf_file, page_number, rows, structures, temporary) -> str:
    import fitz
    from PIL import Image, ImageDraw, ImageFont

    with fitz.open(pdf_file) as document:
        pixmap = document[page_number - 1].get_pixmap(dpi=150, alpha=False)
    image = Image.frombytes('RGB', (pixmap.width, pixmap.height), pixmap.samples)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=22)
    for items, colour in ((structures, '#1d4ed8'), (rows, '#b91c1c')):
        for item in items:
            x1, y1, x2, y2 = item['box']
            x, y = x1 * image.width, y1 * image.height
            draw.rectangle((x, y, x2 * image.width, y2 * image.height), outline=colour, width=2)
            badge = str(item['index'])
            draw.rounded_rectangle((x - 1, y - 26, x + 8 + 14 * len(badge), y - 2), radius=4, fill=colour)
            draw.text((x + 4, y - 24), badge, fill='white', font=font)
    path = Path(temporary) / f'association_p{page_number}.png'
    image.save(path)
    return str(path)


def associate_unidentified_values(read_pages, structure_records, pdf_file, *, base_dir=None, audit_path=None, check_cancel=None) -> int:
    import tempfile
    from utils.llm_utils import run_vision_json_task
    from utils.model_harness import ModelContractError, require_json_object
    from utils.skill_prompt_loader import render_skill_reference

    pages = {}
    for page, _, tables in read_pages or []:
        for values in (tables or {}).values():
            for value in values.values():
                match = value.get('assay_match') or {}
                if match.get('visual_row_address'):
                    pages.setdefault(page, {}).setdefault(match['visual_row_address'], []).append(value)
    associated = 0
    for page, rows in sorted(pages.items()):
        if check_cancel:
            check_cancel()
        structures = structure_boxes_at(structure_records, page, base_dir)
        if not structures:
            continue
        items = []
        for address, values in sorted(rows.items()):
            cells = [{'column': value['assay_match'].get('visual_header') or '', 'value': str(value.get('value') or ''),
                      'box': (value['assay_match'].get('visual_source_cell') or {}).get('box')} for value in values]
            boxes = [cell['box'] for cell in cells if cell['box']]
            if boxes:
                items.append({'index': len(items) + 1, 'row': address, 'values': cells,
                              'box': [min(box[0] for box in boxes), min(box[1] for box in boxes),
                                      max(box[2] for box in boxes), max(box[3] for box in boxes)]})
        with tempfile.TemporaryDirectory(prefix='bci-association-') as temporary:
            image = _badged_page(pdf_file, page, items, structures, Path(temporary))

            def parse(text, items=items, structures=structures):
                payload = require_json_object(text, 'associate_values')
                placed = payload.get('rows') if set(payload) == {'rows'} else None
                if not isinstance(placed, list) or len(placed) != len(items):
                    raise ModelContractError('associate_values must return one entry per row')
                chosen = {}
                for number, entry in enumerate(placed):
                    if not isinstance(entry, dict) or set(entry) != {'row', 'structure'} or entry['row'] != number + 1:
                        raise ModelContractError(f'$.rows[{number}]: expected {{row, structure}} for row {number + 1}')
                    structure = entry['structure']
                    if structure is not None and (type(structure) is not int or not 1 <= structure <= len(structures)):
                        raise ModelContractError(f'$.rows[{number}].structure: must be a numbered structure or null')
                    chosen[number + 1] = structure
                return chosen

            schema = {'type': 'object', 'additionalProperties': False, 'required': ['rows'], 'properties': {'rows': {
                'type': 'array', 'minItems': len(items), 'maxItems': len(items), 'items': {
                    'type': 'object', 'additionalProperties': False, 'required': ['row', 'structure'],
                    'properties': {'row': {'type': 'integer', 'enum': list(range(1, len(items) + 1))},
                                   'structure': {'type': ['integer', 'null'], 'minimum': 1, 'maximum': len(structures)}}}}}}
            chosen = run_vision_json_task(
                task_name='associate_values', image_file=image, audit_path=audit_path, response_schema=schema,
                prompt=render_skill_reference('biocheminsight-vision-models', 'references/associate_values_prompt.md', {
                    'ROWS_JSON': json.dumps([{key: value for key, value in item.items() if key != 'index'} | {'row': item['index']} for item in items], ensure_ascii=False),
                    'STRUCTURES_JSON': json.dumps(structures, ensure_ascii=False)}),
                parser=parse, metadata={'scope': 'value_structure_association', 'page': page, 'rows': len(items), 'structures': len(structures)})
        for item in items:
            if chosen.get(item['index']):
                box = structures[chosen[item['index']] - 1]
                for value in rows[item['row']]:
                    value['assay_match']['visual_structure_box'] = {'page': page, 'box': box['box']}
                    value['assay_match'].pop('structure_id_supported', None)
                associated += 1
    return associated


def assay_id(assay_names, name):
    return f'a{[str(item).strip() for item in assay_names].index(str(name).strip()) + 1}'


def _detected_endpoints_instruction(assay_names):
    names = [str(name).strip() for name in (assay_names or []) if str(name).strip()]
    if not names:
        return ''
    return (
        '\n\nAssays already detected in this document, each with a stable ID:'
        + '\n'.join(f'- {assay_id(names, name)} = {name}' for name in names)
        + '\nAssign each result column to the detected assay it measures, in a string field `assay` of that column, '
          'by its ID. Judge the assay by what the column measures, the quantity and the unit, not by the wording of '
          'its header: a header printed with a subscript or an abbreviation still belongs to the assay it measures. '
          'Leave assay empty when no detected assay applies, including a relative change such as a fold increase '
          'over a comparator.'
    )


def page_context(document, number: int, audit_path=None) -> str:
    if number < 1 or number > len(document):
        return ''
    page = document[number - 1]
    text = page.get_text(sort=True).strip()
    blocks = []
    for block in page_layout(document.name, number, audit_path).get('parsing_res_list') or []:
        if isinstance(block, dict) and block.get('block_label') in {'text', 'title', 'table_title', 'table', 'figure_title'}:
            content = re.sub(r'</tr>', '\n', str(block.get('block_content') or ''))
            content = re.sub(r'<[^>]+>', ' | ', content)
            content = re.sub(r'( \| )+', ' | ', re.sub(r'\s+', ' ', content)).strip(' |')
            if content:
                blocks.append(content)
    ocr_text = '\n'.join(blocks).strip()
    if ocr_text:
        text = ocr_text if not text else text + '\n' + ocr_text
    if len(text) > 6000:
        text = text[:3000] + '\n[…]\n' + text[-3000:]
    return text


def preceding_page_context(document, page_number: int, directory: Path, audit_path=None) -> tuple[str, Path | None]:
    if page_number == 1:
        return '', None
    image = directory / 'preceding.png'
    document[page_number - 2].get_pixmap(dpi=125, alpha=False).save(image)
    return page_context(document, page_number - 1, audit_path), image


def source_images(image, preceding_image) -> dict:
    if preceding_image:
        return {'image_files': [str(image), str(preceding_image)]}
    return {'image_file': str(image)}


def continuation_context(text: str) -> str:
    return (
        'Preceding PDF page (context only). Use its headings only when the current table '
        'explicitly continues the same table or its layout and caption establish continuity. '
        'Never import its rows.\n' + text
    )


def table_continues(unit) -> bool:
    words = re.compile(r'[A-Za-z]{2,}')
    rows = [[cell['text'].strip() for cell in row] for row in unit.grid]
    if len(rows) < 2:
        return True
    return sum(bool(words.search(text)) for text in rows[0]) < 2 and sum(bool(words.search(text)) for text in rows[1]) < 2


CONTINUATION = (
    '\nPanel 2 is the preceding page. This block prints no column header of its own, so it may continue '
    'a table there. When it does, read it as that table\'s continuation: name each row by what the continued '
    'table\'s identifier column holds for that row, take endpoint, unit, target and conditions from the continued '
    'table\'s header and caption when this block repeats none, and report in continued_header the column heading '
    'the continued table prints above its identifiers, for example "Cpd No." or "SEQ ID NO.". A number printed '
    'beside the values is an identifier only when the continued table has an identifier column; otherwise it is a '
    'value. When the block continues no table, read it on its own. Read results only from panel 1.'
)


def page_layout(pdf_file, page_number, audit_path):
    path = Path(audit_path).parent / 'assay_layout' / f'{page_number}.json' if audit_path else None
    if not path or not path.is_file():
        return {}
    layout = json.loads(path.read_text(encoding='utf-8'))
    return layout if isinstance(layout, dict) else {}


def ocr_blocks(layout):
    blocks = [block for block in (layout.get('parsing_res_list') or []) if isinstance(block, dict)]
    return [block for block in blocks if normalise_bbox(block.get('block_bbox'), layout.get('width'), layout.get('height'))]


def crop(image, bbox, target, scale=2):
    from PIL import Image
    with Image.open(image) as source:
        width, height = source.size
        box = (int(bbox[0] * width) - 12, int(bbox[1] * height) - 12, int(bbox[2] * width) + 12, int(bbox[3] * height) + 12)
        part = source.convert('RGB').crop((max(0, box[0]), max(0, box[1]), min(width, box[2]), min(height, box[3])))
        if part.width * scale <= 2400 and part.height * scale <= 2400:
            part = part.resize((part.width * scale, part.height * scale), Image.LANCZOS)
        part.save(target)
    return target


def without_tables(image, units, target, page_size):
    from PIL import Image, ImageDraw
    with Image.open(image) as source:
        part = source.convert('RGB').copy()
    width, height = part.size
    draw = ImageDraw.Draw(part)
    for unit in units:
        x0, y0, x1, y1 = unit.bbox
        draw.rectangle((x0 * width - 6, y0 * height - 6, x1 * width + 6, y1 * height + 6), fill='white')
    part.save(target)
    return target


def block_lines(blocks, labels):
    lines = []
    for block in blocks:
        if block.get('block_label') in labels:
            text = re.sub(r'<[^>]+>', ' ', str(block.get('block_content') or ''))
            text = re.sub(r'\s+', ' ', text).strip()
            if text:
                lines.append(f"[B{block.get('block_id')}] {text}")
    return lines


def measurement_requests(layout, image, directory, assay_names):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    requests = []
    units = reading_units(layout)
    for unit in units:
        path = directory / f'ocr_table_{unit.index}.png'
        crop(image, unit.bbox, path)
        rows = '\n'.join(f'r{number}: ' + ' | '.join(cell['text'] for cell in row) for number, row in enumerate(unit.grid))
        requests.append({
            'kind': 'table', 'unit': unit, 'image': str(path), 'bbox': unit.bbox,
            'instruction': (
                '\n\nOCR read the table below as a grid of cells; row and column numbers are OCR indices.\n'
                f'TABLE T{unit.index} (OCR block {unit.block_id}), {unit.rows} rows x {unit.columns} columns:\n{rows}\n'
                'The image is this table cropped from the page. Use it to check every OCR cell against what is printed.\n'
                'Decide from the printed table which rows are headers, which rows are data, what each column measures, '
                'and whether the subjects run down the rows or across the columns.\n'
                'For every result, copy the value exactly as printed and cite ocr_row and ocr_column of the cell you read it from; '
                'the address is what places the value on the page, so it must name the cell that prints the value itself, '
                'never the identifier cell beside it.\n'
                'A cell OCR misread is corrected from the image; the cited cell is still the one printed there.\n'
                'A headerless block that continues a table from the preceding page is read with the preceding page context.\n'
                'Rows and columns that hold no result are not emitted.'
            ),
            'context': unit.context,
        })
    blocks = ocr_blocks(layout)
    prose = block_lines(blocks, {'text', 'title', 'table_title', 'figure_title', 'footnote', 'number', 'header', 'aside_text'})
    page_image = str(image)
    if units:
        page_image = without_tables(image, units, Path(directory) / 'page_without_tables.png', (layout.get('width'), layout.get('height')))
    requests.append({
        'kind': 'page', 'unit': None, 'image': page_image, 'bbox': [0, 0, 1, 1],
        'instruction': (
            '\n\nThis is the page with its tables removed; OCR found the text blocks below, each with a block id [B n].\n'
            + ('\n'.join(prose) + '\n' if prose else 'No text blocks were read.\n')
            + 'Read compound-level results that are NOT inside a table: results stated in prose, in captions, in footnotes '
              'bound to a subject, and explicit labelled marks of plots. For each result copy the value exactly as printed and '
              'cite source_block: the block id whose printed text carries the value. Every table on this page is read by its own '
              'request; a result printed inside a table block is never reported here. Use one table per statement or endpoint group.'

        ),
        'context': '',
    })
    return requests


_PAGE_WORDS = {}


def page_words(image, layout, audit_path):
    import requests
    from PIL import Image
    from utils.paddleocr_client import fetch_word_boxes
    import constants
    server_url = getattr(constants, 'PADDLEOCR_SERVER_URL', '')
    if not server_url or not layout.get('width') or not layout.get('height'):
        return [], 'Word boxes are unavailable: no OCR layout or server.'
    key = (str(image), os.path.getmtime(image), layout.get('width'), layout.get('height'))
    if key in _PAGE_WORDS:
        return _PAGE_WORDS[key], ''
    try:
        with Image.open(image) as source:
            size = source.size
        words = fetch_word_boxes(image, server_url)
    except (requests.RequestException, RuntimeError, OSError) as exc:
        return [], f'Word boxes are unavailable: {exc}'
    _PAGE_WORDS.clear()
    _PAGE_WORDS[key] = layout_words(words, size, (layout['width'], layout['height']))
    return _PAGE_WORDS[key], ''


DRAWN_SUBJECT = '(the row prints a structure drawing and no identifier)'
GROUNDING_RESULTS = 40


def ground_results(results, words, *, audit_path=None):
    from utils.llm_utils import run_text_json_task
    from utils.model_steps import run_item_steps
    from utils.skill_prompt_loader import render_skill_reference
    from utils.word_locator import numbered_lines

    transcript = numbered_lines(words)
    if not transcript:
        return [None] * len(results)

    def listed(items):
        return json.dumps([{key: item[key] for key in ('compound_id', 'column', 'value')} for item in items], ensure_ascii=False)

    def parse(text, items):
        from utils.model_harness import ModelContractError, require_json_object
        placed = require_json_object(text, 'ground_results').get('grounding')
        if not isinstance(placed, list) or len(placed) != len(items):
            raise ModelContractError('ground_results must return one word_id per result, in order')
        boxes = []
        for entry in placed:
            word_id = entry.get('word_id') if isinstance(entry, dict) and set(entry) == {'word_id'} else None
            if word_id is None and entry != {'word_id': None}:
                raise ModelContractError('each grounding entry is {"word_id": N or null}')
            if word_id is not None and (type(word_id) is not int or not 1 <= word_id <= len(words)):
                raise ModelContractError(f'word_id {word_id!r} is not a numbered word on this page')
            boxes.append(words[word_id - 1][1] if word_id is not None else None)
        return boxes

    def send(items, depth):
        schema = {'type': 'object', 'additionalProperties': False, 'required': ['grounding'], 'properties': {
            'grounding': {'type': 'array', 'minItems': len(items), 'maxItems': len(items), 'items': {
                'type': 'object', 'additionalProperties': False, 'required': ['word_id'],
                'properties': {'word_id': {'type': ['integer', 'null'], 'minimum': 1, 'maximum': len(words)}}}}}}
        prompt = render_skill_reference(
            'biocheminsight-text-models', 'references/ground_results_prompt.md',
            {'TRANSCRIPT': transcript, 'RESULTS': '\n'.join(json.dumps(item, ensure_ascii=False) for item in json.loads(listed(items)))},
        )
        return run_text_json_task(
            task_name='ground_results', prompt=prompt, parser=lambda text: parse(text, items),
            response_schema=schema, audit_path=audit_path, metadata={'scope': 'result_grounding', 'results': len(items), 'split': depth},
        )

    return run_item_steps(results, listed, send, size=GROUNDING_RESULTS, reasks=1)


def read_measurement_page(pdf_file, page_number, *, audit_path=None, assay_names=None, feedback='', page_image=None):
    import fitz
    import tempfile
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    from utils.llm_utils import VISION_MODEL_CONCURRENCY, run_vision_json_task
    from utils.model_harness import ModelCapacityError, classify_exception, contract_correction
    observations, all_tables, all_gaps, all_excluded, request_errors = [], [], [], [], []
    no_result_evidence = ''
    last_error = None
    with tempfile.TemporaryDirectory(prefix='bci-result-table-') as temporary:
        image = Path(page_image) if page_image else Path(temporary) / 'page.png'
        with fitz.open(pdf_file) as document:
            page = document[page_number - 1]
            if not page_image:
                page.get_pixmap(dpi=180, alpha=False).save(image)
            layout = page_layout(pdf_file, page_number, audit_path)
            source_notes = nearby_result_notes(document, page_number)
            preceding_text, preceding_image = preceding_page_context(document, page_number, Path(temporary), audit_path)
        words, word_problem = page_words(image, layout, audit_path)
        if word_problem:
            all_gaps.append(word_problem)
        requests = measurement_requests(layout, image, Path(temporary) / 'requests', assay_names)
        block_boxes = {block.get('block_id'): normalise_bbox(block.get('block_bbox'), layout.get('width'), layout.get('height'))
                       for block in ocr_blocks(layout)}
        table_blocks = {unit.block_id for unit in reading_units(layout)}
        detected_names = list(dict.fromkeys(str(name).strip() for name in (assay_names or []) if str(name).strip()))
        prompt = measurement_reader_prompt() + _detected_endpoints_instruction(detected_names)

        def schema_for(request):
            return measurement_schema(request['kind'], assays=[assay_id(detected_names, name) for name in detected_names])

        def read(request):
            instruction = prompt + request['instruction']
            if request['context']:
                instruction += '\nPreceding text on this page (context only):\n' + request['context']
            images = [request['image']]
            if preceding_image and request['kind'] == 'page':
                images.append(str(preceding_image))
                instruction += '\nPanel 2 is the preceding page. Read results only from panel 1.'
            if preceding_text and request['kind'] == 'table':
                instruction += '\n' + continuation_context(preceding_text)
            if preceding_image and request['kind'] == 'table' and table_continues(request['unit']):
                images.append(str(preceding_image))
                instruction += CONTINUATION
            if source_notes:
                instruction += '\nPrinted source notes (use only when they apply; preserve category symbols in cells):\n' + '\n'.join(source_notes)
            if feedback:
                instruction = contract_correction(instruction, feedback)
            attempt = 0

            schema = schema_for(request)

            def parse(text):
                nonlocal attempt
                attempt += 1
                return parse_measurement_table(text, schema=schema, unit=request['unit'], final=attempt >= READ_ATTEMPTS,
                                               assays=detected_names, table_blocks=table_blocks)

            try:
                return run_vision_json_task(
                    task_name='read_measurement_table', image_files=images, prompt=instruction,
                    parser=parse, retry=READ_ATTEMPTS, audit_path=audit_path, response_schema=schema,
                    metadata={'page': page_number, 'scope': 'result_record_recovery',
                              'source_region': f"ocr:{request['kind']}:{request['unit'].block_id if request['unit'] else 'page'}"},
                    context={'assay_names': detected_names, 'contract': 'source_result_columns',
                             'reader_revision': measurement_reader_revision()},
                )
            except Exception as exc:
                return exc

        workers = min(len(requests), VISION_MODEL_CONCURRENCY)
        results, exhausted, remaining = {}, None, iter(enumerate(requests))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            pending = {}
            while True:
                if exhausted is None:
                    for _ in range(workers - len(pending)):
                        item = next(remaining, None)
                        if item is None:
                            break
                        index, request = item
                        pending[executor.submit(read, request)] = index
                if not pending:
                    break
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    payload = future.result()
                    results[pending.pop(future)] = payload
                    if isinstance(payload, ModelCapacityError):
                        exhausted = payload

        for index, request in enumerate(requests):
            payload = results.get(index, exhausted)
            if isinstance(payload, Exception):
                last_error = payload
                request_errors.append({
                    'source_region': f"ocr:{request['kind']}", 'error_type': classify_exception(payload), 'error': str(payload),
                    'attempted': index in results,
                })
                continue
            all_gaps.extend(payload['gaps'])
            all_excluded.extend({'source_region': f"ocr:{request['kind']}:{request['unit'].block_id if request['unit'] else 'page'}", **item}
                                for item in payload['excluded'])
            if request['kind'] == 'page':
                no_result_evidence = payload.get('no_result_evidence', '').strip()
            unit, table_index = request['unit'], request['unit'].index if request['unit'] else None
            for table in payload['tables']:
                all_tables.append(table)
                for row in table['rows']:
                    cells = []
                    for position, (column, value, phrase) in enumerate(zip(table['columns'], row['values'], row['printed'])):
                        if value is None or not str(value).strip():
                            continue
                        block_id = unit.block_id if unit else row.get('source_block')
                        cell = {**result_column(row, column), 'subject_id': row['compound_id'], 'value': str(value),
                                'printed': phrase, 'evidence': row['compound_id'], 'page': page_number, 'table_index': table_index,
                                'table_caption': table.get('caption', ''), 'identifier_header': table.get('identifier_header') or '',
                                'parameter': row.get('parameter') or '',
                                'column_index': position, 'source_kind': column.get('source_kind') or '',
                                'ocr_agrees': position in (row.get('ocr_confirmed') or []),
                                'source_region': f"ocr:{request['kind']}:{block_id}",
                                'source_bbox': block_boxes.get(block_id) or request['bbox'],
                                'ocr_cell': {'table': unit.index, 'row': row['ocr_row'], 'column': column['ocr_column']} if unit else None,
                                'source_block': block_id if not unit else None}
                        cells.append(cell)
                    if cells:
                        observations.append({
                            'compound_id': row['compound_id'], 'page': page_number, 'table_index': table_index,
                            'observations': cells, 'notes': table.get('notes') or [],
                            'sequence_ref': row.get('sequence_ref', ''), 'sequence_reference_evidence': row.get('sequence_reference_evidence', ''),
                        })
    if request_errors and len(request_errors) == len(requests):
        raise last_error
    cells = [cell for record in observations for cell in record['observations']]
    if cells and not word_problem:
        page = (layout['width'], layout['height'])
        boxes = ground_results(
            [{'compound_id': cell['subject_id'], 'column': cell['column'], 'value': cell['value']} for cell in cells],
            words, audit_path=audit_path)
        for cell, box in zip(cells, boxes):
            if box is not None:
                cell['source_cell'] = {'box': to_page(box, page)}
            else:
                all_gaps.append(f"Position not located on page {page_number}: {cell['subject_id']} · {cell['column']} · {cell['value']}")
    return {
        'records': observations, 'tables': all_tables, 'gaps': all_gaps, 'excluded': all_excluded,
        'window_count': len(requests), 'window_errors': request_errors, 'no_result_evidence': no_result_evidence,
    }


def removed_measurements(records):
    removed = set()
    for record in records:
        try: values = json.loads(str(record.get('USER_REMOVED_MEASUREMENTS') or '[]'))
        except (ValueError, TypeError): continue
        if isinstance(values, list): removed.update(value for value in values if isinstance(value, str))
    return removed


def measurement_link_status(smiles):
    from rdkit import Chem

    graphs = set()
    missing = False
    for text in {str(value).strip() for value in smiles}:
        molecule = Chem.MolFromSmiles(text) if text else None
        if molecule is None or not molecule.GetNumAtoms():
            missing = True
        else:
            graphs.add(Chem.MolToSmiles(molecule, isomericSmiles=True))
    if not graphs:
        return "structure_not_found"
    if missing or len(graphs) > 1:
        return "ambiguous_identity"
    return ""


def split_unverified_measurements(values):
    suffix = '__structure_id_supported'
    unverified_columns = {
        key.removesuffix(suffix) for key, value in values.items()
        if key.endswith(suffix) and str(value).strip().casefold() == 'false'
    }
    linked, unverified = {}, {}
    for key, value in values.items():
        column = key.rpartition('__')[0] if '__' in key else key
        target = unverified if column in unverified_columns or key in unverified_columns else linked
        target[key] = value
    return linked, unverified


def measurement_location(cell, *, page_prefix='p.'):
    page = cell.get('page')
    location = f"{page_prefix} {page}" if page else 'source'
    if caption := str(cell.get('table_caption') or '').strip():
        location += f", {caption}"
    elif cell.get('table_index') is not None:
        location += f", table {int(cell['table_index']) + 1}"
    return location


def visual_measurement_reason(cell):
    location = measurement_location(cell, page_prefix='PDF page')
    return f"Visual table on {location}: {cell['header_evidence']} / {cell['evidence']}"


def assay_source_columns(column, item):
    match = item.get('assay_match') if isinstance(item, dict) else None
    match = match if isinstance(match, dict) else {}
    values = {}
    if not isinstance(item, dict):
        return values
    page = match.get('visual_page') or item.get('source_page') or item.get('page')
    cell = match.get('visual_source_cell') or item.get('source_cell')
    if isinstance(cell, dict) and cell.get('page'):
        if page and str(page) != str(cell['page']):
            cell = None
        else:
            page = cell['page']
    if page:
        values[f'{column}__source_page'] = str(page)
        if cell:
            values[f'{column}__source_cell'] = cell if isinstance(cell, str) else json.dumps(cell, separators=(',', ':'))
    if match.get('structure_id_supported') is False:
        values[f'{column}__structure_id_supported'] = 'false'
    if match.get('visual_structure_box'):
        values[f'{column}__structure_box'] = json.dumps(match['visual_structure_box'], separators=(',', ':'))
    return values


def assigned_assay(value) -> str:
    match = value.get('assay_match') if isinstance(value, dict) else None
    if not isinstance(match, dict) or match.get('value_verified_by') != 'read_measurement_table':
        return ''
    return str(match.get('best_requested_assay') or '').strip()


def condition_measurement_values(item):
    if not isinstance(item, dict):
        return {}
    by_column = {}
    for cell in item.get('condition_observations') or ():
        if is_result_label(cell.get('column')):
            by_column.setdefault(cell['column'], []).append(cell)
    values = {}
    for column, cells in by_column.items():
        distinct_values = {cell['value'] for cell in cells}
        if len(distinct_values) == 1:
            values[column] = cells[0]['value']
        else:
            values[column] = '; '.join(dict.fromkeys(
                f"{cell['value']} [{measurement_location(cell)}]" for cell in cells
            ))
        values[f'{column}__reason'] = '; '.join(dict.fromkeys(
            visual_measurement_reason(cell)
            for cell in cells
        ))
        values.update(assay_source_columns(column, item))
        values.pop(f'{column}__source_cell', None)
        if len(cells) == 1 and cells[0].get('source_cell'):
            values[f'{column}__source_cell'] = json.dumps(cells[0]['source_cell'], separators=(',', ':'))
        elif any(cell.get('source_cell') for cell in cells):
            regions = [{**(cell.get('source_cell') or {}), 'page': cell['page']}
                       for cell in cells if type(cell.get('page')) is int]
            values[f'{column}__source_cell'] = json.dumps(regions, separators=(',', ':'))
        pages = sorted({cell['page'] for cell in cells if type(cell.get('page')) is int})
        if pages:
            values[f'{column}__source_page'] = ', '.join(map(str, pages))
    return values


def flatten_assay_records(assay_name, values):
    records = {}
    if not is_result_label(assay_name):
        return records
    for subject, item in (values or {}).items():
        qualified = condition_measurement_values(item)
        if qualified:
            records[str(subject)] = qualified
            continue
        if isinstance(item, dict):
            raw = item.get('value', item.get('VALUE', ''))
            unit = str(item.get('unit') or item.get('UNIT') or '').strip()
            if item.get('endpoint'):
                if not is_result_label(item['endpoint']):
                    continue
                column = measurement_column(item)
            else:
                column = assay_column_with_unit(str(assay_name), unit)
            record = {column: '' if raw is None else str(raw)}
            record.update(assay_source_columns(column, item))
            for field in ('method', 'description', 'source_kind', 'confidence', 'reason'):
                if item.get(field): record[f'{column}__{field}'] = str(item[field])
        else:
            record = {str(assay_name): '' if item is None else str(item)}
        records[str(subject)] = record
    return records


def observation_values(record):
    try: observations = json.loads(str(record.get('BIOACTIVITY_OBSERVATIONS') or '[]'))
    except (ValueError, TypeError): return {}
    if not isinstance(observations, list): return {}
    groups = {}
    subject = str(record.get('USER_ORIGINAL_SAMPLE_ID') or record.get('COMPOUND_ID') or '')
    for item in observations:
        if isinstance(item, dict) and item.get('association_status') != 'needs_review' and item.get('subject_id') == subject and isinstance(item.get('column'), str) and is_result_label(item['column']) and isinstance(item.get('value'), str):
            groups.setdefault(item['column'], []).append(item)
    result = {}
    for column, items in groups.items():
        if len({item['value'] for item in items}) == 1:
            result[column] = items[0]['value']
        else:
            result[column] = '; '.join(
                f"{item['value']} [{measurement_location(item)}]" for item in items
            )
    return result


REVIEW_ROUNDS = 2
REVIEW_FIELDS = ('value', 'unit', 'endpoint', 'target', 'conditions', 'subject')




def _unprinted(quotes, printed):
    printed = fold_text(printed)
    for quote in quotes:
        for segment in filter(None, re.split(r'\.\.\.|…', re.sub(r'\s*[|│]\s*', ' ', str(quote)))):
            if fold_text(segment) not in printed:
                return quote
    return None


def parse_measurement_review(text, candidates, page_text):
    from utils.model_harness import require_json_object

    result = require_json_object(text, 'review_measurement_records')
    items, omissions = result.get('records'), result.get('omissions')
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise ValueError('Measurement review requires a records list of objects')
    if not isinstance(omissions, list) or any(
        not isinstance(item, dict) or not all(isinstance(item.get(key), str) and item[key].strip() for key in ('subject', 'value', 'endpoint'))
        for item in omissions
    ):
        raise ValueError('Measurement review omissions name a subject, a value and an endpoint')
    by_id = {item.get('cell_id'): item for item in items}
    if len(by_id) != len(items) or set(by_id) != {cell_id for cell_id, _ in candidates}:
        raise ValueError('Measurement review must cover every record exactly once')
    issues, unverified = [], []
    for cell_id, cell in candidates:
        item = by_id[cell_id]
        evidence = item.get('evidence')
        if not isinstance(evidence, list) or not evidence or not all(isinstance(quote, str) and quote.strip() for quote in evidence):
            raise ValueError(f'Measurement review requires printed evidence for {cell_id}')
        missing = _unprinted(evidence, page_text)
        if missing is not None:
            unverified.append(f"Review evidence not printed verbatim: {cell['subject_id']} · {cell['column']} · {cell['value']}: {missing!r}")
            continue
        if item['supported']:
            continue
        if item['field'] not in REVIEW_FIELDS or not item['issue'].strip():
            raise ValueError(f'Measurement review issue for {cell_id} names a field and a reason')
        issues.append((cell, item))
    kept_omissions = []
    for item in omissions:
        evidence = item.get('evidence')
        if not isinstance(evidence, list) or not evidence or not all(isinstance(quote, str) and quote.strip() for quote in evidence):
            raise ValueError('Measurement review omissions require printed evidence')
        missing = _unprinted(evidence, page_text)
        if missing is not None:
            unverified.append(f"Review omission evidence not printed verbatim: {item['subject']} · {item['endpoint']} · {item['value']}: {missing!r}")
            continue
        kept_omissions.append(item)
    return issues, kept_omissions, unverified


def review_measurement_records(pdf_file, page_number, records, *, audit_path=None, revision=0, page_image=None):
    import fitz
    import tempfile
    from utils.llm_utils import run_vision_json_task
    from utils.vision_schema import measurement_review_schema

    cells = [cell for record in records for cell in record['observations']]
    if not cells:
        return [], [], []
    with tempfile.TemporaryDirectory(prefix='bci-measurement-review-') as temporary, fitz.open(pdf_file) as document:
        page = document[page_number - 1]
        image = Path(page_image) if page_image else Path(temporary) / 'page.png'
        if not page_image:
            page.get_pixmap(dpi=180, alpha=False).save(image)
        layout = page_layout(pdf_file, page_number, audit_path)
        units = {unit.index: unit for unit in reading_units(layout)}
        blocks = {block.get('block_id'): re.sub(r'<[^>]+>', ' ', str(block.get('block_content') or '')) for block in ocr_blocks(layout)}
        candidates = [(f'c{index}', cell) for index, cell in enumerate(cells, 1)]
        lines = []
        for cell_id, cell in candidates:
            ocr_printed = ''
            address = cell.get('ocr_cell')
            if address and address['table'] in units:
                unit = units[address['table']]
                ocr_printed = f"r{address['row']}c{address['column']}: {unit.cell(address['row'], address['column'])!r}, subject cell: {unit.cell(address['row'], 0)!r}"
            elif cell.get('source_block') is not None:
                ocr_printed = f"B{cell['source_block']}: {blocks.get(cell['source_block'], '')[:200]!r}"
            lines.append(json.dumps({
                'cell_id': cell_id, 'subject': cell['subject_id'] or DRAWN_SUBJECT, 'parameter': cell.get('parameter') or '',
                'value': cell['value'], 'endpoint': cell['endpoint'], 'target': cell.get('target') or '',
                'unit': cell.get('unit') or '', 'conditions': cell.get('conditions') or '',
                'source_kind': cell.get('source_kind') or '', 'header_evidence': cell.get('header_evidence') or '',
                'row_evidence': cell.get('evidence') or '', 'ocr_printed': ocr_printed,
                'ocr_agrees': bool(cell.get('ocr_agrees')), 'word_located': bool(cell.get('source_cell')),
                'box': (cell.get('source_cell') or {}).get('box'),
            }, ensure_ascii=False))
        prompt = measurement_reviewer_prompt() + '\n\nCANDIDATE RECORDS:\n' + '\n'.join(lines)
        ocr_text = ' '.join(blocks[number] for number in sorted(blocks, key=lambda value: (value is None, value)))
        transcript = page.get_text()
        words, _ = page_words(image, layout, audit_path)
        printed = ' '.join(part for part in (ocr_text, ' '.join(word for word, _ in words), transcript) if part.strip())
        if printed.strip():
            prompt += '\n\nPAGE TEXT (OCR reading and text layer; the image decides where they differ):\n' + printed[:20000]
        return run_vision_json_task(
            task_name='review_measurement_records', image_files=(str(image),), prompt=prompt,
            parser=lambda text: parse_measurement_review(text, candidates, printed),
            response_schema=measurement_review_schema([cell_id for cell_id, _ in candidates]),
            audit_path=audit_path,
            metadata={'page': page_number, 'scope': 'record_review', 'revision': revision, 'records': len(candidates)},
            context={'contract': 'record_review', 'reviewer_revision': measurement_reader_revision()},
        )


def read_reviewed_measurement_page(pdf_file, page_number, *, audit_path=None, assay_names=None):
    import fitz
    import tempfile

    with tempfile.TemporaryDirectory(prefix='bci-reviewed-page-') as temporary:
        image = Path(temporary) / 'page.png'
        with fitz.open(pdf_file) as document:
            document[page_number - 1].get_pixmap(dpi=180, alpha=False).save(image)
        return _review_page(pdf_file, page_number, str(image), audit_path=audit_path, assay_names=assay_names)


def routed_sources(cells, pdf_file, page_number, *, audit_path=None) -> str:
    from utils.evidence_routing import evidence_text, missing_items, select_evidence, source_passages

    items = missing_items(cells)
    found = source_passages(items, select_evidence(items, audit_path=audit_path), pdf_file, page_number, audit_path=audit_path)
    return evidence_text(found)


def _review_page(pdf_file, page_number, page_image, *, audit_path=None, assay_names=None):
    result = read_measurement_page(pdf_file, page_number, audit_path=audit_path, assay_names=assay_names,
                                   page_image=page_image)
    issues, omissions, unverified = review_measurement_records(pdf_file, page_number, result['records'], audit_path=audit_path,
                                                               page_image=page_image)
    result['gaps'].extend(unverified)
    cells = [cell for record in result['records'] for cell in record['observations']]
    routed = routed_sources(cells, pdf_file, page_number, audit_path=audit_path) if not (issues or omissions) else ''
    for revision in range(1, REVIEW_ROUNDS):
        if not issues and not omissions and not routed:
            return result
        result = read_measurement_page(
            pdf_file, page_number, audit_path=audit_path, assay_names=assay_names, page_image=page_image,
            feedback='\n'.join([f"{cell['subject_id']} · {cell['column']} = {cell['value']}: {item['issue']} (the page prints: {item['printed']})"
                                for cell, item in issues]
                               + [f"Omitted result: {item['subject']} · {item['endpoint']} = {item['value']}" for item in omissions]
                               + ([f"Evidence found elsewhere in the document for the items above:\n{routed}"] if routed else [])),
        )
        issues, omissions, unverified = review_measurement_records(pdf_file, page_number, result['records'], audit_path=audit_path,
                                                                   revision=revision, page_image=page_image)
        result['gaps'].extend(unverified)
        cells = [cell for record in result['records'] for cell in record['observations']]
        routed = ''
        if not issues and not omissions:
            return result
    if issues:
        rejected = {id(cell) for cell, _ in issues}
        result['gaps'].extend(f"Review rejected: {cell['subject_id']} · {cell['column']} · {cell['value']}: {item['issue']}"
                              for cell, item in issues)
        for record in result['records']:
            record['observations'] = [cell for cell in record['observations'] if id(cell) not in rejected]
        result['records'] = [record for record in result['records'] if record['observations']]
    result['gaps'].extend(f"Review omitted: {item['subject']} · {item['endpoint']} · {item['value']}" for item in omissions)
    return result


