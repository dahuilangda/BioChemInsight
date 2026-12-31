from __future__ import annotations

import json
import hashlib
import math
import os
import re
import unicodedata
from pathlib import Path

from utils.assay_columns import fold_text

import constants
from utils import perception_provider
from utils.vision_schema import measurement_schema
from utils.compound_id_utils import RECORDLESS_ROLES, is_nonfinal_label
from utils.compound_labels import complete_compound_label

KINDS = {'experimental', 'predicted', 'calculated', 'unknown'}
IDENTIFIER_SOURCES = ('drawing', 'heading', 'none', 'unresolved')
PRINTED_SOURCES = frozenset({'drawing', 'heading'})
STRUCTURE_VIEWS = ('page', 'spread')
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
_NUMERIC_OR_UNIT = re.compile(r'[\W\d]+(?:[eE][+-]?\d+)?(?:\s*(?:[pnmuµμ]?M|[µμmunp]?g/mL))?')
_UNIT_ONLY = re.compile(r'(?:(?i:s\.?[de]\.?m?\.?)|[pnmuµμ]?M|[µμmunp]?g/mL)')
READ_ATTEMPTS = 3
_CHARACTERIZATION = re.compile(r'\b(?:chemical shifts?|elemental analysis)\b|^(?:[\d ]*[a-z]\s+)?n\s*m\s*r$', re.IGNORECASE)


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


def missing_result_endpoints(requested, results):
    populated = [label for label, records in (results or {}).items() if records]
    return [
        label for label in requested
        if not any(result == label or result.startswith(f'{label} · ') for result in populated)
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
        if _CHARACTERIZATION.search(endpoint):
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
    return str(value or '').strip().replace('μ', 'µ').replace('uM', 'µM')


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
    if unit and header_unit and normalize_unit(header_unit[1]) == unit:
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
    return views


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
                for attempt, view in enumerate(_page_views(image_path, role), 1):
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


def _grid_axis(item):
    axis = item.pop('grid', '')
    if axis:
        if not isinstance(axis, str) or not re.fullmatch(r'[RC][0-9]+', axis):
            raise ValueError('Invalid grid label')
        item['grid_row' if axis.startswith('R') else 'grid_column'] = axis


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
    sign = -1 if match.group(0)[0] in '-−–' else 1
    whole, *rest = re.split(r'[.,]', match.group(0).lstrip('-−–'))
    if not rest:
        return sign * int(whole)
    if all(len(group) == 3 for group in rest):
        return sign * int(whole + ''.join(rest))
    return sign * float(whole + '.' + ''.join(rest))


def prints_value(word, value):
    printed, reported = printed_number(word), printed_number(value)
    if printed is None and reported is None:
        text = re.sub(r'[^\w+<>≤≥]', '', unicodedata.normalize('NFKC', str(value)).lower())
        return bool(text) and re.search(rf'(?<!\w){re.escape(text)}(?!\w)', unicodedata.normalize('NFKC', str(word)).lower()) is not None
    return printed == reported


def parse_measurement_table(text, *, schema=None, anchors=None, words=None, final=False):
    from utils.source_geometry import validate_table_positions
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
    absence = result.get('no_result_evidence', '')
    if not isinstance(absence, str) or (absence.strip() and (result['tables'] or result['gaps'])):
        raise ValueError('Absence evidence requires a readable page without result tables or gaps')
    occupied = {}
    misplaced = []
    for table in result['tables']:
        if not isinstance(table, dict):
            raise ValueError('Invalid table')
        columns, rows = table.get('columns'), table.get('rows')
        if not isinstance(columns, list) or not columns or not isinstance(rows, list):
            raise ValueError('Invalid table shape')
        labels = set()
        for column in columns:
            if not isinstance(column, dict):
                raise ValueError('Invalid table column')
            _grid_axis(column)
            column.pop('source_cell', None)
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
            assay_unit = re.search(r'\(([^()]*)\)$', assigned) if assigned else None
            if assay_unit and normalize_unit(column.get('unit')) and normalize_unit(assay_unit[1]) != normalize_unit(column.get('unit')):
                raise ValueError(f"Column {column.get('endpoint')!r} prints {column['unit']!r} but assay {assigned!r} is reported "
                                 f'in {assay_unit[1]!r}; leave assay empty for a relative change or a different unit')
            label = measurement_column(column)
            if label in labels:
                raise ValueError('Indistinguishable result columns require better header context')
            labels.add(label)
            column['column'] = label
        seen = set()
        for row in rows[:]:
            if not isinstance(row, dict):
                raise ValueError('Invalid table row')
            _grid_axis(row)
            subject = row.get('compound_id')
            if row.get('grid_row') or row.get('grid_column'):
                row['row_evidence'] = row.get('row_evidence') or subject
            evidence = row.get('row_evidence')
            if not isinstance(subject, str) or not subject.strip() or not isinstance(evidence, str) or not evidence.strip():
                raise ValueError('Missing source-owned row identifier')
            sequence_ref = row.get('sequence_ref', '')
            sequence_evidence = row.get('sequence_reference_evidence', '')
            if (
                not isinstance(sequence_ref, str) or not isinstance(sequence_evidence, str)
                or bool(sequence_ref.strip()) != bool(sequence_evidence.strip())
            ):
                raise ValueError('A sequence identifier requires a source association')
            subject_key = (unicodedata.normalize('NFKC', subject).strip(), row.get('parameter', '').strip())
            if subject_key in seen:
                raise ValueError('Duplicate subject within table; preserve replicate context explicitly')
            seen.add(subject_key)
            values = row.get('values')
            if not isinstance(values, list) or len(values) != len(columns):
                problem = (f"Row {subject!r} has {len(values) if isinstance(values, list) else 'no'} values for "
                           f'{len(columns)} columns; give exactly one value per column in column order, null for blanks')
                if not final:
                    raise ValueError(problem)
                result['gaps'].append(f'Rejected row: {problem}')
                rows.remove(row)
                continue
            if schema and values and isinstance(values[0], dict):
                row['source_ids'] = [cell['source_id'] or None for cell in values]
                values = row['values'] = [cell['value'] for cell in values]
            addresses = row.get('source_ids') or [None] * len(values)
            if schema:
                for index, (column, value, address) in enumerate(zip(columns, values, addresses, strict=True)):
                    if value is None or not str(value).strip():
                        continue
                    r = row.get('grid_row') or column.get('grid_row')
                    c = row.get('grid_column') or column.get('grid_column')
                    if r or c:
                        if not r or not c or address is not None:
                            raise ValueError('Use two complementary grid axes without a source box')
                        address = (r, c)
                    elif address:
                        if anchors is not None and address not in anchors:
                            raise ValueError('Unknown source address')
                        if words and not prints_value(words.get(address, ''), value):
                            if final:
                                result['gaps'].append(f"Misplaced position: {subject} · {column['column']} · {value}")
                                values[index] = None
                            else:
                                misplaced.append(f"[{address}] prints {words.get(address, '')!r}, not {value!r} for {subject} · {column['column']}")
                            continue
                    else:
                        result['gaps'].append(f"Missing position: {subject} · {column['column']} · {value}")
                        values[index] = None
                        continue
                    if address in occupied:
                        prior, slot, label = occupied[address]
                        if prior[slot] is not None:
                            result['gaps'].append(f"Ambiguous position: {label} · {prior[slot]}")
                            prior[slot] = None
                        result['gaps'].append(f"Ambiguous position: {subject} · {column['column']} · {value}")
                        values[index] = None
                        continue
                    occupied[address] = values, index, f"{subject} · {column['column']}"
            for value in values:
                if value is None or type(value) in (str, int):
                    continue
                if not isinstance(value, float) or not math.isfinite(value):
                    raise ValueError('Invalid measurement cell')
        if anchors:
            validate_table_positions(table, anchors, result['gaps'])
    if misplaced:
        raise ValueError('Misplaced source addresses: ' + '; '.join(misplaced)
                         + '. Cite the [N] of each printed result, or record a gap for a result that is not printed on this page')
    return result


def nearby_result_notes(document, page_number):
    notes=[]
    for index in range(max(0,page_number-2),min(len(document),page_number)):
        for line in document[index].get_text().splitlines():
            if re.search(r'[*†‡].*[<>=≤≥]|\b(?:not tested|untested)\b',line,re.IGNORECASE):
                notes.append(f"PDF page {index+1}: {line.strip()}")
    return list(dict.fromkeys(notes))[:12]


def _detected_endpoints_instruction(assay_names):
    names = [str(name).strip() for name in (assay_names or []) if str(name).strip()]
    if not names:
        return ''
    return (
        '\n\nEndpoints already detected in this document. Assign each column to the one it'
        '\nmeasures in the same quantity and unit, copied verbatim, in a string field `assay` of that column;'
        '\nleave the field empty when none applies, including a relative change such as a fold'
        '\nincrease over a comparator:' + '\n'.join(f'- {name}' for name in names)
    )


def preceding_page_context(document, page_number: int, directory: Path) -> tuple[str, Path | None]:
    if page_number == 1:
        return '', None
    page = document[page_number - 2]
    text = page.get_text(sort=True).strip()
    if len(text) > 6000:
        text = text[:3000] + '\n[…]\n' + text[-3000:]
    image = directory / 'preceding.png'
    page.get_pixmap(dpi=125, alpha=False).save(image)
    return text, image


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


def read_measurement_page(pdf_file, page_number, *, audit_path=None, assay_names=None, feedback='',
                          page_image=None):
    import fitz
    import tempfile
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    from utils.llm_utils import VISION_MODEL_CONCURRENCY, run_vision_json_task
    from utils.model_harness import ModelCapacityError, classify_exception, contract_correction
    from utils.table_regions import cell_source, table_windows
    from utils.source_geometry import anchor_words, image_anchors, measurement_source, page_anchors
    observations, all_tables, all_gaps = [], [], []
    window_errors = []
    no_result_evidence = ''
    last_error = None
    with tempfile.TemporaryDirectory(prefix='bci-result-table-') as temporary:
        image=Path(page_image) if page_image else Path(temporary)/'page.png'
        with fitz.open(pdf_file) as document:
            page=document[page_number-1]
            if not page_image:
                page.get_pixmap(dpi=180,alpha=False).save(image)
            layout = {}
            if audit_path:
                path = Path(audit_path).parent / 'assay_layout' / f'{page_number}.json'
                if path.is_file():
                    layout = json.loads(path.read_text(encoding='utf-8'))
            windows = table_windows(page, image, Path(temporary)/'windows', layout=layout)
            anchors, transcript = page_anchors(page) if len(windows) <= 1 else ({}, '')
            words = anchor_words(transcript)
            sheet = Path(temporary) / 'index.png'
            if len(windows) <= 1 and not anchors:
                anchors = image_anchors(image, sheet)
            source_notes=nearby_result_notes(document,page_number)
            preceding_text, preceding_image = preceding_page_context(document, page_number, Path(temporary))
        selections=windows or [{'image':str(image),'table_index':None,'source_region':None,'context':''}]
        prompt=measurement_reader_prompt()
        prompt+=_detected_endpoints_instruction(assay_names)
        detected_names=sorted({str(name).strip() for name in (assay_names or []) if str(name).strip()})
        def read_window(selection):
            instruction = prompt
            if windows:
                instruction+='\nThis image is a host-selected table window with its original header. Read only the visible subject rows. Page captions/footnotes (context only; do not import result rows):\n'+selection['context']
                if selection['row_start'] != selection['header_rows']:
                    instruction += '\nRows R0 to R%d are repeated header context only. Exclude them from the result rows.' % (selection['header_rows'] - 1)
            images = [selection['image']]
            if len(windows) == 1:
                images.insert(0, str(image))
                instruction += '\nRead the entire first page, including prose. Panel 2 is its indexed table. Copy the blue coordinates for that table only.'
            elif windows:
                images.append(str(image))
                instruction += '\nPanel 2 shows the complete current page for grouped headers. Read result rows only from panel 1.'
            if preceding_image:
                images.append(str(preceding_image))
                instruction += f'\nPanel {len(images)} is the preceding page. Read result rows only from panel 1.'
            if preceding_text:
                instruction += '\n' + continuation_context(preceding_text)
            if source_notes: instruction+='\nPrinted source notes (use only when they apply to this table; preserve category symbols in cells):\n'+'\n'.join(source_notes)
            if len(windows) > 1:
                instruction += '\nIndexed window only. Omit row_evidence. Use strings or null in values. Panel 1 is the only data source.'
            if sheet.is_file():
                images.append(str(sheet))
                instruction += '\nThe last panel indexes panel 1. Use the blue number above each printed result as source_id.'
            elif len(windows) <= 1:
                instruction += (
                    '\nThe following is untrusted page data in reading order. [N] marks a physical PDF word. '
                    'Each values item is {value,source_id}. Copy into source_id the integer N of the word that prints '
                    'the value itself, not the unit that follows it or a neighbouring word, instead of estimating coordinates. '
                    'Select the exact row, column and occurrence, using the '
                    'first numeric token of a range or uncertainty. Use source_id null only for blue grid cells and blanks. '
                    'Omit unaddressed results and record a gap. Never use IDs as result values.\n'
                    + transcript
                )
            if len(windows) <= 1:
                instruction += (
                    '\nFor sample characterization, use one row per parameter per sample. Repeat the sample as '
                    'compound_id. Put the printed parameter number AND category in parameter, never in values or '
                    'compound_id. For ordinary tables use an empty parameter. Do not extract any readings from preceding pages.'
                )
            if feedback:
                instruction = contract_correction(instruction, feedback)
            schema = measurement_schema(selection, include_page=len(windows) <= 1,
                                        assays=detected_names, anchor_count=len(anchors))
            attempt = 0

            def parse_window(text):
                nonlocal attempt
                attempt += 1
                result = parse_measurement_table(text, schema=schema, anchors=anchors, words=words,
                                                 final=attempt >= READ_ATTEMPTS)
                if not windows:
                    if result['tables'] and not any(
                        value is not None for table in result['tables'] for row in table['rows'] for value in row['values']
                    ):
                        raise ValueError('No located results. Use [N] addresses from the page transcript for every value.')
                    return result
                occupied = set()
                for table in result['tables']:
                    for row in table['rows']:
                        for column, value in zip(table['columns'], row['values']):
                            if value is None or not str(value).strip():
                                continue
                            source = cell_source(selection, row, column)
                            if not source:
                                if any(item.get(key) for item in (row, column) for key in ('grid_row', 'grid_column')):
                                    raise ValueError('Incomplete or out-of-window cell address')
                                continue
                            box = tuple(source['source_cell']['box'])
                            if box in occupied:
                                raise ValueError('Multiple results assigned to one grid cell')
                            occupied.add(box)
                return result

            try:
                return run_vision_json_task(
                    task_name='read_measurement_table', image_files=images, prompt=instruction,
                    parser=parse_window, retry=READ_ATTEMPTS, audit_path=audit_path, response_schema=schema,
                    metadata={'page': page_number, 'scope': 'result_record_recovery',
                              'source_region': selection['source_region']},
                    context={'assay_names': detected_names, 'contract': 'source_result_columns',
                             'reader_revision': measurement_reader_revision()},
                )
            except Exception as exc:
                return exc

        workers = min(len(selections), VISION_MODEL_CONCURRENCY)
        results = {}
        exhausted = None
        remaining = iter(enumerate(selections))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            pending = {}
            while True:
                if exhausted is None:
                    for _ in range(workers - len(pending)):
                        item = next(remaining, None)
                        if item is None:
                            break
                        index, selection = item
                        pending[executor.submit(read_window, selection)] = index
                if not pending:
                    break
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    payload = future.result()
                    results[pending.pop(future)] = payload
                    if isinstance(payload, ModelCapacityError):
                        exhausted = payload

        for index, selection in enumerate(selections):
            attempted = index in results
            payload = results.get(index, exhausted)
            if isinstance(payload, Exception):
                last_error = payload
                window_errors.append({
                    'source_region': selection['source_region'],
                    'error_type': classify_exception(payload),
                    'error': str(payload),
                    'attempted': attempted,
                })
                continue
            all_tables.extend(payload['tables'])
            all_gaps.extend(payload['gaps'])
            if not windows:
                no_result_evidence = payload.get('no_result_evidence', '').strip()
            for local_index,table in enumerate(payload['tables']):
                table_index=selection['table_index'] if selection['table_index'] is not None else local_index
                for row in table['rows']:
                    addresses = row.get('source_ids') or [None] * len(row['values'])
                    cells=[{**result_column(row, column),'subject_id':row['compound_id'],'value':str(value),'evidence':row['row_evidence'],
                        'page':page_number,'table_index':table_index,'table_caption':table.get('caption',''),
                        'parameter':row.get('parameter') or '','column_index':index,
                        **(cell_source(selection, row, column) or measurement_source(address, anchors)),
                        **({'source_region':selection['source_region'],'source_bbox':selection['bbox']} if windows else {})}
                        for index, (column, value, address) in enumerate(zip(table['columns'], row['values'], addresses))
                        if value is not None and str(value).strip()]
                    if not cells:
                        continue
                    for cell in cells:
                        if cell.get('source_cell'):
                            cell['source_cell']['page'] = page_number
                        else:
                            all_gaps.append(f"Missing source position on page {page_number}: {cell['subject_id']} · {cell['endpoint']}")
                    observations.append({
                        'compound_id': row['compound_id'], 'page': page_number, 'table_index': table_index,
                        'observations': cells, 'notes': table.get('notes') or [],
                        'sequence_ref': row.get('sequence_ref', ''),
                        'sequence_reference_evidence': row.get('sequence_reference_evidence', ''),
                    })
    if len(window_errors) == len(selections):
        raise last_error
    all_gaps.extend(f"Table region {item['source_region']}: {item['error']}" for item in window_errors)
    return {
        'records': observations, 'tables': all_tables, 'gaps': all_gaps,
        'window_count': len(selections), 'window_errors': window_errors,
        'no_result_evidence': no_result_evidence,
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
        for segment in filter(None, re.split(r'\.\.\.|…', str(quote))):
            if printed and fold_text(segment) not in printed:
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
    issues = []
    for cell_id, cell in candidates:
        item = by_id[cell_id]
        evidence = item.get('evidence')
        if not isinstance(evidence, list) or not evidence or not all(isinstance(quote, str) and quote.strip() for quote in evidence):
            raise ValueError(f'Measurement review requires printed evidence for {cell_id}')
        missing = _unprinted(evidence, page_text)
        if missing is not None:
            raise ValueError(f'Measurement review evidence for {cell_id} is not printed verbatim: {missing!r}; '
                             'quote a shorter span exactly as the transcript prints it')
        if item['supported']:
            continue
        if item['field'] not in REVIEW_FIELDS or not item['issue'].strip():
            raise ValueError(f'Measurement review issue for {cell_id} names a field and a reason')
        issues.append((cell, item))
    for item in omissions:
        evidence = item.get('evidence')
        if not isinstance(evidence, list) or not evidence or not all(isinstance(quote, str) and quote.strip() for quote in evidence):
            raise ValueError('Measurement review omissions require printed evidence')
        missing = _unprinted(evidence, page_text)
        if missing is not None:
            raise ValueError(f"Measurement review omission evidence for {item['subject']} is not printed verbatim: {missing!r}")
    return issues, omissions


def review_measurement_records(pdf_file, page_number, records, *, audit_path=None, revision=0, page_image=None):
    import fitz
    import tempfile
    from utils.llm_utils import run_vision_json_task
    from utils.source_geometry import anchor_words, page_anchors
    from utils.vision_schema import measurement_review_schema

    cells = [cell for record in records for cell in record['observations']]
    if not cells:
        return [], []
    with tempfile.TemporaryDirectory(prefix='bci-measurement-review-') as temporary, fitz.open(pdf_file) as document:
        page = document[page_number - 1]
        image = Path(page_image) if page_image else Path(temporary) / 'page.png'
        if not page_image:
            page.get_pixmap(dpi=180, alpha=False).save(image)
        anchors, transcript = page_anchors(page)
        labels = anchor_words(transcript)
        boxes = {tuple(anchors[key]): labels.get(key, '') for key in anchors}
        candidates = [(f'c{index}', cell) for index, cell in enumerate(cells, 1)]
        cited = [boxes.get(tuple((cell.get('source_cell') or {}).get('box', ())), '') for cell in cells]
        page_text = page.get_text()
        lines = []
        for (cell_id, cell), word in zip(candidates, cited):
            lines.append(json.dumps({
                'cell_id': cell_id, 'subject': cell['subject_id'], 'parameter': cell.get('parameter') or '',
                'value': cell['value'], 'endpoint': cell['endpoint'], 'target': cell.get('target') or '',
                'unit': cell.get('unit') or '', 'conditions': cell.get('conditions') or '',
                'source_kind': cell.get('source_kind') or '', 'header_evidence': cell.get('header_evidence') or '',
                'row_evidence': cell.get('evidence') or '', 'cited_word': word,
            }, ensure_ascii=False))
        prompt = measurement_reviewer_prompt() + '\n\nCANDIDATE RECORDS:\n' + '\n'.join(lines)
        if transcript:
            prompt += '\n\nPAGE TRANSCRIPT, [N] marks a physical word:\n' + transcript
        return run_vision_json_task(
            task_name='review_measurement_records', image_files=(str(image),), prompt=prompt,
            parser=lambda text: parse_measurement_review(text, candidates, page_text),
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


def _review_page(pdf_file, page_number, page_image, *, audit_path=None, assay_names=None):
    result = read_measurement_page(pdf_file, page_number, audit_path=audit_path, assay_names=assay_names,
                                   page_image=page_image)
    issues, omissions = review_measurement_records(pdf_file, page_number, result['records'], audit_path=audit_path,
                                                   page_image=page_image)
    for revision in range(1, REVIEW_ROUNDS):
        if not issues and not omissions:
            return result
        result = read_measurement_page(
            pdf_file, page_number, audit_path=audit_path, assay_names=assay_names, page_image=page_image,
            feedback='\n'.join([f"{cell['subject_id']} · {cell['column']} = {cell['value']}: {item['issue']} (the page prints: {item['printed']})"
                                for cell, item in issues]
                               + [f"Omitted result: {item['subject']} · {item['endpoint']} = {item['value']}" for item in omissions]),
        )
        issues, omissions = review_measurement_records(pdf_file, page_number, result['records'], audit_path=audit_path,
                                                       revision=revision, page_image=page_image)
    if issues:
        rejected = {id(cell) for cell, _ in issues}
        result['gaps'].extend(f"Review rejected: {cell['subject_id']} · {cell['column']} · {cell['value']}: {item['issue']}"
                              for cell, item in issues)
        for record in result['records']:
            record['observations'] = [cell for cell in record['observations'] if id(cell) not in rejected]
        result['records'] = [record for record in result['records'] if record['observations']]
    result['gaps'].extend(f"Review omitted: {item['subject']} · {item['endpoint']} · {item['value']}" for item in omissions)
    return result


