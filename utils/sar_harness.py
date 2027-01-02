from __future__ import annotations
import asyncio
import hashlib
import json
import os
import tempfile
import unicodedata
from collections import Counter
from utils.compound_id_utils import resolve_compound_id_with_trace
from utils.measurement_evidence import measurement_reader_revision
from utils.sequence_evidence import compact_notation, sequence_evidence
from pathlib import Path

PEPTIDE_SOURCE_RECOGNITION_REVISION = 'high_resolution_source_graph'
PEPTIDE_VALIDATION_REVISION = 'protected_residue_library'
MARKUSH_ASSEMBLY_REVISION = 'reconcile_verified_table_assignments'
REGION_EVIDENCE_REVISION = 'page_view_with_skill_rules'
SOURCE_POSE_REVISION = 'printed_abbreviation_coordinates'

OPERATIONS = {
    'trace_source_pose': {'purpose': 'Trace the existing graph on the source crop and verify the resulting coordinates', 'cost': 'vision'},
    'verify_name_candidate': {'purpose': 'Check a graph parsed from a printed name against the source drawing and trace its coordinates', 'cost': 'vision'},
    'discover_measurements': {'purpose': 'Inspect unaccounted document pages for biological, ADME, safety and property result records', 'cost': 'vision'},
    'locate_boxes': {'purpose': 'Acquire missing geometry before image decoding', 'cost': 'detector'},
    'read_region_evidence': {'purpose': 'Resolve local subject and measurement ownership from the page and the page before it', 'cost': 'vision'},
    'recognize_smiles': {'purpose': 'Decode a grounded crop and independently verify the graph', 'cost': 'inference'},
    'verify_source_graph': {'purpose': 'Adjudicate a proposed name-derived graph against the source drawing and extracted graph', 'cost': 'vision'},
    'opsin_resolve': {'purpose': 'Parse a source-supported full name or attachment fragment locally', 'cost': 'local'},
    'pubchem_lookup': {'purpose': 'Resolve a failed local name or cross-check a documented identity conflict', 'cost': 'external'},
    'assemble_fragments': {'purpose': 'Bind row-owned substituents to explicit template sites, then verify the assembly', 'cost': 'chemistry+vision', 'revision': MARKUSH_ASSEMBLY_REVISION},
    'review_template_scope': {'purpose': 'Read template scope and explicitly enumerated members from the source page', 'cost': 'vision'},
    'read_result_table': {'purpose': 'Recover unaccounted compound/result rows and grouped headers from a discovered result region', 'cost': 'vision'},
    'check_assembly_names': {'purpose': 'Check printed synthesis headings against assemblies verified from the source', 'cost': 'text'},
    'check_assembly_captions': {'purpose': 'Check visually bound chemical captions when a synthesis heading cannot be parsed', 'cost': 'vision'},
    'peptide_graph_validate': {'purpose': 'Account for typed residues, noncanonical modifications, stereochemistry and ring connections without replacing the native model graph', 'cost': 'local_chemistry'},
    'human_review': {'purpose': 'Resolve missing or contradictory evidence after bounded attempts', 'cost': 'human'},
}


def _json(value, fallback):
    try: return json.loads(value) if isinstance(value, str) else fallback
    except (TypeError, ValueError): return fallback


def unit_id(record, index):
    anchor = str(record.get('RECORD_ID') or record.get('BOX_COORDS_FILE') or record.get('SEGMENT_FILE') or f'row:{index}')
    return 'sar_' + hashlib.sha256(anchor.encode()).hexdigest()[:16]


def _graph(smiles):
    from rdkit import Chem
    try: mol = Chem.MolFromSmiles(str(smiles or ''))
    except Exception: mol = None
    if mol is None or mol.GetNumAtoms() == 0: return None, False
    return Chem.MolToSmiles(mol), any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms())


def assess_sar(records, *, page_entities=None, result_pages=None, assay_records=None, table_gaps=None, previous=None, markush_groups=()):
    previous = previous or {}
    attempts = list(previous.get('attempts') or [])
    units, gaps, identities, assembled_by_page = [], [], {}, {}
    enumerated_templates = []
    verified_scaffold_members = {}
    for index, row in enumerate(records):
        identifier = str(row.get('COMPOUND_ID') or '').strip()
        key = unit_id(row, index)
        graph, variable = _graph(row.get('SMILES'))
        typ = str(row.get('STRUCTURE_TYPE') or '')
        is_template = typ in {'markush', 'fragment', 'text_substituent'} or (not typ and variable)
        user_owned = row.get('STRUCTURE_REVIEW_SOURCE') == 'user'
        locked_fields = _json(row.get('USER_LOCKED_FIELDS'), [])
        local_status = row.get('LOCAL_EVIDENCE_STATUS')
        observations = _json(row.get('BIOACTIVITY_OBSERVATIONS'), [])
        edits = _json(row.get('USER_MEASUREMENT_EDITS'), {})
        if not isinstance(observations, list): observations = []
        if not isinstance(edits, dict): edits = {}
        peptide_notation = str(row.get('PEPTIDE_NOTATION') or row.get('SEQUENCE_TEXT') or '')
        has_peptide = bool(peptide_notation or row.get('SEQUENCE_REF'))
        if graph and not has_peptide:
            from rdkit import Chem
            molecule = Chem.MolFromSmiles(graph)
            has_peptide = len(molecule.GetSubstructMatches(Chem.MolFromSmarts('[N]-[C;X4]-[C](=O)-[N]'))) >= 2
        page = row.get('PAGE_NUM') or row.get('page_num') or row.get('page')
        if identifier and graph and not variable and row.get('MARKUSH_ASSEMBLY_STATUS') == 'assembled':
            if row.get('MARKUSH_ASSEMBLY_VISUAL_REVIEW') == 'passed' and (scaffold_box := row.get('MARKUSH_SCAFFOLD_BOX_COORDS_FILE')):
                verified_scaffold_members.setdefault(scaffold_box, set()).add(identifier)
            source_pages = row.get('source_pages')
            if isinstance(source_pages, str):
                source_pages = _json(source_pages, [])
            if not isinstance(source_pages, (list, tuple)):
                source_pages = []
            for source_page in (page, *source_pages):
                assembled_by_page.setdefault(str(source_page), set()).add(identifier)
        unit = {'unit_id': key, 'row_index': index, 'page': page, 'compound_id': identifier,
            'result_only': str(row.get('RESULT_ONLY') or '').lower() == 'true' or typ == 'measurement_record',
            'kind': 'template' if is_template else 'peptide' if has_peptide else 'compound', 'peptide_notation': peptide_notation,
            'graph_valid': graph is not None and not variable,
            'source_graph_verified': row.get('STRUCTURE_RECOVERY_STATUS') == 'source_graph_verified',
            'direct_source_graph': _read_graph_from_source(row),
            'source_crop': str(row.get('SEGMENT_FILE') or ''), 'source_box': str(row.get('BOX_COORDS_FILE') or ''),
            'recognition_allowed': not row.get('EXPECTED_COMPOUND_ID') or (
                local_status == 'verified' and identifier == row['EXPECTED_COMPOUND_ID']
            ),
            'identifier_reviewed': local_status == 'verified',
            'name': str(row.get('COMPOUND_NAME') or ''), 'has_name_candidate': bool(row.get('NAME_STRUCTURE_CANDIDATE')), 'user_owned': user_owned, 'locked_fields': locked_fields,
            'observation_count': len(observations), 'manual_measurement_count': len(edits), 'gaps': []}
        def gap(field, reason):
            entry = {'gap_id': f'{key}:{field}', 'unit_id': key, 'row_index': index, 'page': page,
                     'field': field, 'reason': reason, 'status': 'open'}
            gaps.append(entry); unit['gaps'].append(entry['gap_id'])
        peptide_validation = _json(row.get('PEPTIDE_GRAPH_VALIDATION'), {})
        if has_peptide and graph and not variable and (
            peptide_validation.get('status') != 'resolved' and not peptide_validation.get('atomic_graph_verified')
        ):
            gap('peptide_structure', 'Typed residues, modifications and cyclization connections require complete graph accounting')
        if is_template:
            scope = _json(row.get('MARKUSH_SCOPE_EVIDENCE'), {})
            if row.get('MARKUSH_ASSEMBLY_STATUS') != 'assembled':
                reviewed_scope = typ == 'markush' and scope.get('evidence') and str(scope.get('page')) == str(page)
                if reviewed_scope and scope.get('scope') == 'enumerated_members':
                    enumerated_templates.append((unit, scope))
                elif reviewed_scope and scope.get('scope') == 'open_scope':
                    pass
                elif typ == 'markush' and unit['source_box']:
                    gap('template_scope', 'Source template needs a review of its variable scope and explicitly enumerated members')
                else:
                    gap('assembly', 'Template/fragment still needs explicit site and row-owned substituent evidence')
        elif typ != 'sequence_only' and not unit['result_only']:
            if not graph or variable: gap('smiles', 'No chemically parseable complete structure')
            if graph and not variable and not user_owned and typ not in {'markush_assembled', 'peptide'} and (
                unit.get('source_crop') and unit.get('source_box') and not (row.get('SOURCE_MOLBLOCK') or row.get('MOLBLOCK'))
                and row.get('STRUCTURE_CONFIDENCE_REVIEW') != 'source_graph_rejected'
            ):
                gap('source_pose', 'The extracted graph has no coordinates aligned to the source drawing')
            if row.get('STRUCTURE_RECOVERY_STATUS') == 'source_name_graph_conflict':
                recovery = _json(row.get('STRUCTURE_RECOVERY_EVIDENCE'), {})
                if recovery.get('pose_status') == 'source_coordinates_unavailable' and recovery.get('evidence'):
                    gap('identity_conflict', recovery['evidence'])
                else:
                    gap('identity_conflict', 'The source drawing and independently parsed name disagree')
            if not identifier: gap('compound_id', 'No source-supported compound identifier')
            reviewed_assembly = (
                typ == 'markush_assembled' and row.get('ID_SOURCE') == 'markush_table_evidence'
                and row.get('MARKUSH_ASSEMBLY_VISUAL_REVIEW') == 'passed'
            )
            if reviewed_assembly and not user_owned:
                name_evidence = _json(row.get('INDEPENDENT_NAME_REVIEW'), {})
                name_review = name_evidence.get('status')
                if name_review in {'conflict', 'source_conflict'}:
                    gap('independent_name', 'The name evidence conflicts with the assembly or another printed name')
                elif name_review == 'unresolved':
                    gap('independent_name', 'An independently printed name could not be reconciled with the assembly')
                    gaps[-1]['name_status'] = name_review
                elif name_review != 'exact_match' and not (
                    name_review == 'no_named_heading' and name_evidence.get('searched_pages')
                ) and local_status in {'failed', 'needs_review'}:
                    gap('independent_name', 'Assembly passed source review; the full name has no independent confirmation')
            elif local_status in {'failed', 'needs_review'} and not user_owned and row.get('ID_SOURCE') != 'manual':
                gap('ownership', 'Local identifier/value ownership is unresolved')
        for observation in observations:
            if not identifier or str(observation.get('subject_id') or '') != identifier:
                gap('measurement_ownership', 'Measurement subject conflicts with the current compound identifier'); break
        cells = {}
        for observation in observations:
            if not isinstance(observation, dict): continue
            source = (observation.get('page'), observation.get('table_index'), observation.get('column'), observation.get('source_region'))
            if source[0] is not None and source[1] is not None:
                cells.setdefault(source, set()).add(str(observation.get('value') or ''))
        if any(len(values) > 1 and source[2] not in edits for source, values in cells.items()):
            gap('measurement_conflict', 'Different reads disagree about the same source cell; review the source before choosing a value')
        review_pages = {item.get('page') for item in observations if item.get('association_status') == 'needs_review'}
        if review_pages:
            gap('measurement_ownership', 'Comparison prose needs individual subject/value verification; quarantined readings are retained')
            if len(review_pages) == 1 and str(review_page := next(iter(review_pages))).isdecimal():
                gaps[-1].update(page=int(review_page), source_reread=True)
        if row.get('PREVIOUS_ANNOTATION_TEXT') and not observations and local_status in {'failed', 'needs_review'}:
            gap('measurement', 'Previous annotation could not be bound to the local subject')
        if identifier and graph and not is_template:
            identities.setdefault(identifier, {}).setdefault(graph, []).append(key)
        units.append(unit)
    for unit, scope in enumerated_templates:
        missing = sorted(set(scope['member_ids']) - verified_scaffold_members.get(unit['source_box'], set()))
        if missing:
            gap_id = f"{unit['unit_id']}:assembly"
            gaps.append({
                'gap_id': gap_id, 'unit_id': unit['unit_id'], 'row_index': unit['row_index'], 'page': unit['page'],
                'field': 'assembly', 'reason': 'Explicitly enumerated members lack verified assemblies',
                'missing_members': missing, 'status': 'open',
            })
            unit['gaps'].append(gap_id)
    by_unit = {item['unit_id']: item for item in units}
    for identifier, graphs in identities.items():
        if len(graphs) > 1:
            for matching in graphs.values():
                for key in matching:
                    entry = {'gap_id': f'{key}:identity_conflict', 'unit_id': key, 'row_index': by_unit[key]['row_index'],
                        'page': by_unit[key]['page'], 'field': 'identity_conflict', 'reason': f'Identifier {identifier} has multiple distinct graphs; do not merge assay values by ID alone', 'status': 'open'}
                    gaps.append(entry); by_unit[key]['gaps'].append(entry['gap_id'])
    inventory = []
    if result_pages is None:
        gaps.append({'gap_id': 'document:measurement_discovery', 'unit_id': None, 'page': None, 'field': 'measurement_discovery', 'reason': 'Document-wide measurement coverage has not been inspected', 'status': 'open'})
    official_ids = [str(item['compound_id']) for item in units if item.get('compound_id')]

    def subject_key(value):
        trace = resolve_compound_id_with_trace(value, official_ids)
        return str(trace['canonical'] if trace['source'] != 'unresolved' else value).strip().casefold()

    for page in page_entities or []:
        number = page.get('page_num')
        observed = {
            subject_key(item['compound_id']) for item in units
            if str(item['page']) == str(number) and not item['result_only']
            and (item['graph_valid'] or item['source_crop'] or item['source_box'])
        }
        expected, template_members, printed = set(), set(), {}
        claim_subjects = 0
        for item in page.get('compounds', []):
            label = str(item.get('label_in_page') or '').strip()
            kind = item.get('evidence_kind')
            if kind == 'claim_subject':
                claim_subjects += 1
            elif label and kind not in {'result_row', 'text_name', 'sequence', 'definition'}:
                expected.add(subject_key(label))
                printed.setdefault(subject_key(label), label)
                if kind == 'template_member':
                    template_members.add(subject_key(label))
        assembled = {subject_key(member) for member in assembled_by_page.get(str(number), set())}
        observed = (observed - template_members) | (template_members & assembled)
        missing = sorted(printed[key] for key in expected - observed)
        inventory.append({'page': number, 'expected_subjects': len(expected), 'represented_subjects': len(expected & observed), 'missing_subjects': missing, 'claim_subjects': claim_subjects, 'page_read_ok': page.get('ok', True)})
        for label in missing:
            template_member = subject_key(label) in template_members
            gaps.append({'gap_id': f'page:{number}:subject:{label}', 'unit_id': None, 'page': number,
                'field': 'coverage', 'expected_subject': label, 'evidence_kind': 'template_member' if template_member else 'drawing',
                'reason': ('Source template member has no verified assembly' if template_member
                           else 'Page inventory subject is not represented by an extracted unit'), 'status': 'open'})
    known_gaps = {gap['gap_id'] for gap in gaps}
    for group in markush_groups:
        for candidate in group.get('structure_candidates') or ():
            review = candidate.get('fragment_visual_review') or {}
            subject = str(review.get('compound_id') or '').strip()
            page = candidate.get('page')
            if (
                not page or not subject or subject.lower() == 'none'
                or review.get('compound_id_source') != 'row_label'
                or review.get('visual_role') not in {'fragment', 'substituent'}
                or not review.get('has_attachment_evidence')
                or subject in assembled_by_page.get(str(page), set())
            ):
                continue
            gap_id = f'page:{page}:subject:{subject}'
            if gap_id not in known_gaps:
                known_gaps.add(gap_id)
                gaps.append({
                    'gap_id': gap_id, 'unit_id': None, 'page': page, 'field': 'coverage',
                    'expected_subject': subject, 'evidence_kind': 'template_member',
                    'reason': 'A row-owned source fragment has no verified assembly', 'status': 'open',
                })
    result_gaps = table_gaps if table_gaps is not None else previous.get('table_gaps', [])
    pages_with_result_gaps = {str(item['page']) for item in result_gaps}
    for index, item in enumerate(result_gaps):
        gaps.append({
            'gap_id': f"page:{item['page']}:table:{index}", 'unit_id': None, 'page': item['page'],
            'field': 'result_records', 'reason': item['reason'], 'status': 'open',
        })
    represented_result_pages = {str(row.get('PAGE_NUM') or row.get('page_num') or '') for row in records if _json(row.get('BIOACTIVITY_OBSERVATIONS'), [])}
    observed_result_subjects = {}
    for row in records:
        represented_result_pages.update(str(page) for page in _json(row.get('RESULT_SOURCE_PAGES'), []))
        for item in _json(row.get('BIOACTIVITY_OBSERVATIONS'), []):
            if item.get('page'):
                page = str(item['page'])
                represented_result_pages.add(page)
                subject = _result_subject(item.get('subject_id') or item.get('source_subject') or row.get('COMPOUND_ID'))
                if subject:
                    observed_result_subjects.setdefault(page, set()).add(subject)
    represented_result_pages.update(str(row.get('PAGE_NUM') or row.get('page_num') or '') for row in assay_records or [] if row.get('PAGE_NUM') or row.get('page_num'))
    for row in assay_records or ():
        represented_result_pages.update(
            str(page) for key, page in row.items()
            if key.endswith('__source_page') and page and row.get(key.removesuffix('__source_page')) is not None
            and str(row[key.removesuffix('__source_page')]).strip()
        )
    table_pages = inventory_result_pages(page_entities)
    table_source_pages = {
        str(page)
        for row in records for page in _json(row.get('RESULT_SOURCE_PAGES'), [])
    }
    reviewed_without_results = {
        str(attempt['page']) for attempt in attempts
        if attempt.get('operation') == 'read_result_table' and attempt.get('status') == 'no_results_verified'
        and attempt.get('no_result_evidence')
    }
    reviewed_result_gaps = {
        str(attempt['page']): attempt.get('gaps')
        for attempt in attempts
        if attempt.get('operation') == 'read_result_table' and attempt.get('page')
    }
    for page in sorted(set(result_pages or ()) | set(table_pages)):
        covered = table_source_pages if page in table_pages and result_pages is None else represented_result_pages
        if str(page) not in covered | reviewed_without_results | pages_with_result_gaps:
            reasons = reviewed_result_gaps.get(str(page))
            gaps.append({'gap_id': f'page:{page}:results', 'unit_id': None, 'page': page, 'field': 'result_records',
                'reason': ' '.join(reasons) if reasons else 'Result page discovered but compound-level cells have not been accounted for',
                'status': 'open'})
    for entity in page_entities or ():
        page = entity.get('page_num')
        if not page or str(page) not in represented_result_pages:
            continue
        observed_subjects = observed_result_subjects.get(str(page), set())
        missing = {
            label.strip() for item in entity.get('compounds', ())
            if item.get('result_value_evidence', '').strip()
            and (label := item.get('label_in_page'))
            and _result_subject(label) and _result_subject(label) not in observed_subjects
        }
        for label in sorted(missing):
            gaps.append({
                'gap_id': f'page:{page}:result-subject:{label}', 'unit_id': None, 'page': page,
                'field': 'result_records', 'expected_subject': label,
                'reason': f'No measured value was bound to the inventoried result subject {label}', 'status': 'open',
            })
    return {'goal': 'Recover traceable compound–structure–measurement relationships from the document',
        'units': units, 'gaps': gaps, 'result_pages': result_pages, 'measurement_discovery': previous.get('measurement_discovery'), 'page_inventory': inventory, 'attempts': attempts, 'table_gaps': table_gaps if table_gaps is not None else previous.get('table_gaps', []), 'recovery_actions_used': int(previous.get('recovery_actions_used') or 0),
        'coverage': {'units': len(units), 'open_gaps': len(gaps), 'gaps_by_field': dict(Counter(gap['field'] for gap in gaps)),
            'inventory_pages': len(inventory),
            'inventory_checked': bool(inventory), 'correctness_confirmed': bool(units) and all(row.get('STRUCTURE_IMAGE_VERIFIED') in {True, 'True', 'true'} or row.get('STRUCTURE_REVIEW_SOURCE') == 'user' for row in records) and not gaps, 'complete': bool(units) and bool(inventory) and not gaps},
        'operations': OPERATIONS, 'planning_failures': list(previous.get('planning_failures') or [])}


def plan_recovery(report, max_actions=8):
    by_id = {item['unit_id']: item for item in report['units']}
    attempts = report.get('attempts') or []
    actions, seen = [], set()
    priority = {'measurement_discovery': 0, 'coverage': 1, 'identity_conflict': 1, 'result_records': 2}
    for gap in sorted(report['gaps'], key=lambda item: priority.get(item['field'], 3)):
        unit = by_id.get(gap.get('unit_id'), {})
        if unit.get('user_owned') or (gap['field'] == 'compound_id' and 'COMPOUND_ID' in unit.get('locked_fields', [])):
            continue
        previous = [item for item in attempts if item.get('gap_id') == gap['gap_id']]
        field = gap['field']
        if field in {'smiles', 'peptide_structure'} and (unit.get('direct_source_graph') or unit.get('peptide_notation')):
            previous = [
                item for item in previous
                if item.get('operation') != 'recognize_smiles'
                or item.get('recognition_revision') == PEPTIDE_SOURCE_RECOGNITION_REVISION
            ]
        if field == 'peptide_structure':
            previous = [
                item for item in previous if item.get('operation') != 'peptide_graph_validate'
                or item.get('validation_revision') == PEPTIDE_VALIDATION_REVISION
            ]
        if field == 'identity_conflict' and unit.get('has_name_candidate') and not unit.get('graph_valid'):
            previous = [item for item in previous if item.get('pose_revision') == SOURCE_POSE_REVISION]
        if len(previous) >= 3:
            operation = 'human_review'
        elif field == 'measurement_discovery': operation = 'discover_measurements'
        elif field == 'coverage': operation = 'assemble_fragments' if gap.get('evidence_kind') == 'template_member' else 'locate_boxes'
        elif field == 'result_records': operation = 'read_result_table'
        elif field == 'template_scope': operation = 'review_template_scope'
        elif field == 'source_pose': operation = 'human_review' if previous else 'trace_source_pose'
        elif field == 'assembly': operation = 'assemble_fragments'
        elif field == 'peptide_structure':
            can_reread = (
                unit.get('peptide_notation') and unit.get('source_crop') and unit.get('recognition_allowed')
                and not unit.get('source_graph_verified')
                and not any(item.get('recognition_revision') == PEPTIDE_SOURCE_RECOGNITION_REVISION for item in previous)
            )
            operation = 'peptide_graph_validate' if not previous else 'recognize_smiles' if can_reread else 'human_review'
        elif field == 'identity_conflict' and unit.get('has_name_candidate') and unit.get('source_crop'):
            check = 'verify_source_graph' if unit.get('graph_valid') else 'verify_name_candidate'
            attempted = any(
                item['operation'] == check and (
                    check != 'verify_name_candidate' or item.get('pose_revision') == SOURCE_POSE_REVISION
                )
                for item in previous
            )
            operation = 'human_review' if attempted else check
        elif field == 'independent_name':
            check = 'check_assembly_captions' if gap.get('name_status') == 'unresolved' else 'check_assembly_names'
            operation = 'human_review' if any(item.get('operation') == check for item in attempts) else check
        elif field == 'measurement_ownership': operation = 'read_result_table' if gap.get('source_reread') else 'human_review'
        elif field in {'compound_id', 'ownership', 'measurement', 'identity_conflict'}:
            region_reviewed = any(
                item.get('operation') == 'read_region_evidence' and item.get('region_revision') == REGION_EVIDENCE_REVISION
                for item in previous
            ) or (field == 'compound_id' and unit.get('identifier_reviewed'))
            operation = 'human_review' if region_reviewed else ('read_region_evidence' if unit.get('source_crop') or unit.get('source_box') else 'locate_boxes')
        elif field == 'smiles':
            tried = {
                item['operation'] for item in previous
                if item['operation'] != 'recognize_smiles' or not (unit.get('direct_source_graph') or unit.get('peptide_notation'))
                or item.get('recognition_revision') == PEPTIDE_SOURCE_RECOGNITION_REVISION
            }
            if unit.get('has_name_candidate'):
                can_verify = unit.get('source_crop') and unit.get('recognition_allowed') and not any(
                    item.get('operation') == 'verify_name_candidate' and item.get('pose_revision') == SOURCE_POSE_REVISION
                    for item in previous
                )
                operation = 'verify_name_candidate' if can_verify else 'human_review'
            elif (
                unit.get('source_crop') and unit.get('recognition_allowed', True)
                and not unit.get('result_only') and 'recognize_smiles' not in tried
            ): operation = 'recognize_smiles'
            elif unit.get('name') and 'opsin_resolve' not in tried: operation = 'opsin_resolve'
            elif unit.get('name') and any(item['operation'] == 'opsin_resolve' and item.get('status') == 'unresolved' for item in previous): operation = 'pubchem_lookup'
            else: operation = 'human_review'
        else: operation = 'human_review'
        page_scoped = operation in {'locate_boxes', 'assemble_fragments', 'read_result_table', 'review_template_scope'}
        page_key = str(gap.get('page'))
        if page_scoped:
            scope_attempts = [
                item for item in attempts if item.get('operation') == operation
                and (str(item.get('page')) == page_key or str(item.get('gap_id', '')).startswith(f"page:{page_key}:"))
            ]
            if operation == 'read_result_table':
                revision = measurement_reader_revision()
                scope_attempts = [attempt for attempt in scope_attempts if attempt.get('reader_revision') == revision]
            if operation == 'assemble_fragments':
                scope_attempts = [
                    attempt for attempt in scope_attempts
                    if attempt.get('assembly_revision') == MARKUSH_ASSEMBLY_REVISION
                ]
            if scope_attempts:
                operation = 'human_review'
        fingerprint = (page_key if page_scoped and operation != 'human_review' else gap.get('unit_id') or page_key, operation)
        if operation in {'check_assembly_names', 'check_assembly_captions'}:
            fingerprint = ('document', operation)
        if fingerprint in seen: continue
        seen.add(fingerprint)
        actions.append({'operation': operation, 'gap_id': gap['gap_id'], 'unit_id': gap.get('unit_id'),
            'row_index': unit.get('row_index'), 'page': gap.get('page'), 'reason': gap['reason'],
            'evidence': {'source_crop': unit.get('source_crop'), 'source_box': unit.get('source_box'),
                         'name': unit.get('name'), 'compound_id': unit.get('compound_id'),
                         'peptide_notation': unit.get('peptide_notation')},
            'requires_review': operation == 'human_review'})
        if len(actions) >= max_actions: break
    return actions


def save_sar_report(output_dir, records, *, persist=True, **context):
    path = Path(output_dir) / 'sar_harness.json'
    try: previous = json.loads(path.read_text())
    except (OSError, ValueError): previous = {}
    report = assess_sar(records, previous=previous, **context)
    report['next_actions'] = plan_recovery(report)
    if not persist:
        return report
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix='.json.tmp')
    try:
        with os.fdopen(fd, 'w') as stream: json.dump(report, stream, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)
    return report


async def resolve_gap_name(report, action):
    from skills.registry import get, load_skills
    if action['operation'] not in {'opsin_resolve', 'pubchem_lookup'}:
        raise ValueError('Action is not a name-resolution operation')
    if action['operation'] == 'pubchem_lookup' and not any(item.get('gap_id') == action['gap_id'] and item.get('operation') == 'opsin_resolve' and item.get('status') == 'unresolved' for item in report.get('attempts', [])):
        raise ValueError('External lookup requires a recorded failed local name parse')
    name = action.get('evidence', {}).get('name')
    if not name: raise ValueError('No source-supported chemical name')
    load_skills()
    result = await get(action['operation']).handler({'name': name, 'intent': 'compound', 'evidence': action['reason'], 'purpose': 'sar_gap_recovery'})
    report.setdefault('attempts', []).append({'gap_id': action['gap_id'], 'operation': action['operation'], 'status': result.get('status'), 'result': result})
    return result


def select_recovery_actions(report, max_actions=8, audit_path=None):
    eligible = [action for action in plan_recovery(report, max_actions=64) if not action['requires_review']]
    if not eligible:
        return []
    by_id = {str(index): action for index, action in enumerate(eligible, 1)}
    from utils import perception_provider
    from utils.model_harness import run_json_task, extract_json_content
    from utils.skill_prompt_loader import render_skill_reference
    projection = {'goal': report['goal'], 'coverage': report['coverage'], 'eligible_actions': [{'action_id': action_id, **action} for action_id, action in by_id.items()],
        'operations': OPERATIONS, 'measurement_inventory': report.get('measurement_discovery'), 'recent_attempts': [{key: item.get(key) for key in ('gap_id', 'operation', 'status', 'error')} for item in report.get('attempts', [])[-12:]]}
    prompt = render_skill_reference(
        'biocheminsight-text-models', 'references/plan_sar_recovery_prompt.md',
        {'STATE_JSON': json.dumps(projection, ensure_ascii=False), 'MAX_ACTIONS': str(max_actions)},
    )
    def parse(text):
        payload = json.loads(extract_json_content(text))
        actions = payload.get('actions')
        if not isinstance(actions, list) or len(actions) > max_actions:
            raise ValueError('Invalid recovery action budget')
        selected, seen = [], set()
        for item in actions:
            action_id = item.get('action_id') if isinstance(item, dict) else None
            if not isinstance(action_id, str) or action_id not in by_id or action_id in seen:
                raise ValueError('Select each action using a distinct supplied action_id')
            seen.add(action_id)
            selected.append({**by_id[action_id], 'planning_reason': str(item.get('reason') or '')})
        return selected
    if perception_provider.provider() == 'agent':
        from utils.llm_utils import ask_agent
        from utils.perception_provider import reasking_parser, text_call
        about = {'scope': 'document_sar_recovery', 'eligible_actions': len(eligible)}
        return ask_agent(
            lambda: text_call(prompt, 'plan_sar_recovery', about=about),
            reasking_parser(parse, prompt=prompt, image_path=None, task_name='plan_sar_recovery'),
            parse)
    from utils.llm_utils import LLM_TEXT_MODEL_KEY, LLM_TEXT_MODEL_NAME, LLM_TEXT_MODEL_URL, require_openai
    client = require_openai()(api_key=LLM_TEXT_MODEL_KEY, base_url=LLM_TEXT_MODEL_URL, timeout=90, max_retries=0)
    def call():
        return client.chat.completions.create(model=LLM_TEXT_MODEL_NAME, messages=[{'role': 'user', 'content': prompt}], temperature=0).choices[0].message.content
    return run_json_task(task_name='plan_sar_recovery', channel='text', operation=call, parser=parse,
        retry=2, audit_path=audit_path, metadata={'scope': 'document_sar_recovery', 'eligible_actions': len(eligible)})


def _result_subject(label):
    return unicodedata.normalize('NFKC', str(label or '')).strip().casefold()


def _attach_result_sequence(target, result, page_entities):
    ref = str(result.get('sequence_ref') or '').strip()
    citation = str(result.get('sequence_reference_evidence') or '').strip()
    page = result['page']
    if not ref or not citation:
        return
    normalized_citation = ' '.join(unicodedata.normalize('NFKC', citation).split()).casefold()
    matching = any(
        str(annotation.get('seq_id') or '').strip() == ref
        and ' '.join(unicodedata.normalize('NFKC', annotation.get('evidence') or '').split()).casefold() == normalized_citation
        for entity in page_entities or () if str(entity.get('page_num')) == str(page)
        for annotation in entity.get('sequence_annotations', ())
    )
    if not matching or str(target.get('SEQUENCE_REF') or '').strip() not in {'', ref}:
        return
    target['SEQUENCE_REF'] = ref
    pages = {int(value) for value in [*_json(target.get('SEQUENCE_EVIDENCE_PAGES'), []), page]}
    if not (target.get('SEQUENCE_TEXT') or target.get('PEPTIDE_NOTATION')):
        listing = [
            entry for entry in sequence_evidence(page_entities)
            if entry['seq_id'].strip() == ref and entry.get('in_sequence_listing')
            and entry.get('status') != 'incomplete'
            and (entry['sequence_text'].strip() or entry['sequence_one_letter'])
        ]
        readings = [entry['sequence_text'].strip() or entry['sequence_one_letter'] for entry in listing]
        if len({compact_notation(value) for value in readings}) == 1:
            target['SEQUENCE_TEXT'] = readings[0]
            pages.update(int(source) for entry in listing for source in entry['source_pages'])
    target['SEQUENCE_EVIDENCE_PAGES'] = json.dumps(sorted(pages))
    readings = _json(target.get('SEQUENCE_REFERENCE_EVIDENCE'), [])
    entry = {'page': page, 'source_subject': result['compound_id'], 'sequence_ref': ref, 'evidence': citation}
    if entry not in readings:
        target['SEQUENCE_REFERENCE_EVIDENCE'] = json.dumps([*readings, entry], ensure_ascii=False)


def _append_observations(records, extracted, page_entities=None):
    for result in extracted['records']:
        subject = result['compound_id']
        matches = [row for row in records if str(row.get('COMPOUND_ID') or '') == subject and str(row.get('STRUCTURE_TYPE') or '') not in {'markush','fragment','text_substituent'}]
        valid = [row for row in matches if _graph(row.get('SMILES'))[0] and not _graph(row.get('SMILES'))[1]
                 and row.get('MEASUREMENT_LINK_STATUS') != 'identifier_unverified'
                 and row.get('STRUCTURE_CONFIDENCE_REVIEW') != 'source_graph_rejected']
        graphs = {_graph(row.get('SMILES'))[0] for row in valid}
        results = [row for row in matches if str(row.get('RESULT_ONLY') or '').lower() == 'true']
        target = valid[0] if valid and len(graphs) == 1 else results[0] if len(results) == 1 else matches[0] if len(matches) == 1 and not matches[0].get('SMILES') else None
        if target is None:
            target = {'RECORD_ID': f"result:{result['page']}:{result['table_index']}:{subject}",
                'COMPOUND_ID': subject, 'PAGE_NUM': result['page'], 'SMILES': '', 'RESULT_ONLY': 'true',
                'MEASUREMENT_LINK_STATUS': 'needs_structure_identity'}
            records.append(target)
        _attach_result_sequence(target, result, page_entities)
        existing = _json(target.get('BIOACTIVITY_OBSERVATIONS'), [])
        incoming = result['observations']
        by_source = {(item.get('page'), item.get('table_index'), item.get('column'), item.get('source_region'), item.get('value')): item for item in existing}
        for observation in incoming:
            by_source[(observation['page'], observation['table_index'], observation['column'], observation.get('source_region'), observation.get('value'))] = observation
        target['BIOACTIVITY_OBSERVATIONS'] = json.dumps(list(by_source.values()), ensure_ascii=False)
        notes=result.get('notes') or []
        if isinstance(notes,list) and notes: target['MEASUREMENT_NOTES'] = '\n'.join(str(note) for note in notes)
        from utils.measurement_evidence import observation_values, user_measurement_edits
        target.update(observation_values(target))
        target.update(user_measurement_edits(target))
        pages = _json(target.get('RESULT_SOURCE_PAGES'), [])
        target['RESULT_SOURCE_PAGES'] = json.dumps(sorted(set(pages + [result['page']])))


def reconcile_table_assembly(records, fresh):
    from utils.measurement_evidence import user_measurement_edits

    assignments = _json(fresh.get('MARKUSH_TEXT_ASSIGNMENTS'), [])
    identity = fresh.get('COMPOUND_ID')
    page = str(fresh.get('PAGE_NUM'))
    scaffold = fresh.get('MARKUSH_SCAFFOLD_REF')
    if (
        not identity or not scaffold or not assignments
        or fresh.get('MARKUSH_ASSEMBLY_STATUS') != 'assembled'
        or fresh.get('MARKUSH_ASSEMBLY_VISUAL_REVIEW') != 'passed'
    ):
        return None
    if any(
        item.get('source') != 'page_image_vision' or item.get('compound_id') != identity
        or str(item.get('page')) != page for item in assignments
    ):
        return None

    def scoped(row):
        return row.get('COMPOUND_ID') == identity and str(row.get('PAGE_NUM')) == page and (
            row.get('MARKUSH_SCAFFOLD_REF') == scaffold
            and row.get('MARKUSH_ASSEMBLY_METHOD') == 'name_parser_explicit_attachment'
        )

    candidates = [row for row in records if scoped(row)]
    if any(row.get('STRUCTURE_REVIEW_SOURCE') == 'user' or row.get('USER_LOCKED_FIELDS')
           or user_measurement_edits(row) for row in candidates):
        return None
    graph, variable = _graph(fresh.get('SMILES'))
    if not graph or variable:
        return None
    matches = [row for row in candidates if _graph(row.get('SMILES'))[0] == graph]
    conflicts = [row for row in candidates if _graph(row.get('SMILES'))[0] != graph]
    if len(matches) > 1 or len(conflicts) != 1:
        return None
    previous = conflicts[0]
    if _json(previous.get('INDEPENDENT_NAME_REVIEW'), {}).get('status') == 'exact_match':
        return None
    if _json(previous.get('MARKUSH_TEXT_ASSIGNMENTS'), []):
        return None
    if matches and _json(matches[0].get('BIOACTIVITY_OBSERVATIONS'), []):
        return None
    old_fragments = _json(previous.get('MARKUSH_FRAGMENT_SOURCES'), [])
    old_sites = {item.get('position') for item in old_fragments if item.get('source_text')}
    if old_sites != {item.get('variable') for item in assignments} or len(old_fragments) != len(old_sites):
        return None

    audit = {
        'compound_id': identity, 'page': page, 'previous_smiles': previous.get('SMILES'),
        'previous_fragments': old_fragments, 'replacement_smiles': fresh['SMILES'],
        'verified_assignments': assignments,
    }
    previous.update({key: value for key, value in fresh.items() if key != 'RECORD_ID'})
    if matches:
        records.remove(matches[0])
    return audit


def link_assembled_result_rows(records):
    from utils.measurement_evidence import observation_values, user_measurement_edits

    structures = {}
    for row in records:
        identifier = str(row.get('COMPOUND_ID') or '').strip()
        graph, variable = _graph(row.get('SMILES'))
        if identifier and graph and not variable:
            structures.setdefault(identifier, []).append((graph, row))

    retained = []
    for row in records:
        identifier = str(row.get('COMPOUND_ID') or '').strip()
        candidates = structures.get(identifier, [])
        if (
            str(row.get('RESULT_ONLY') or '').lower() != 'true'
            or len({graph for graph, _ in candidates}) != 1
            or user_measurement_edits(row)
        ):
            retained.append(row)
            continue

        by_page = {}
        for item in _json(row.get('BIOACTIVITY_OBSERVATIONS'), []):
            by_page.setdefault(str(item.get('page')), []).append(item)

        remaining = []
        linked = []
        sequence_ref = str(row.get('SEQUENCE_REF') or '').strip()
        for page, observations in by_page.items():
            matches = [
                candidate for _, candidate in candidates
                if str(candidate.get('PAGE_NUM')) == page
                and candidate.get('MARKUSH_ASSEMBLY_STATUS') == 'assembled'
                and candidate.get('MARKUSH_ASSEMBLY_VISUAL_REVIEW') == 'passed'
            ]
            if not matches and sequence_ref:
                matches = [
                    candidate for _, candidate in candidates
                    if str(candidate.get('STRUCTURE_IMAGE_VERIFIED') or '').lower() == 'true'
                    and candidate.get('STRUCTURE_CONFIDENCE_REVIEW') == 'verified'
                    and str(candidate.get('SEQUENCE_REF') or '').strip() == sequence_ref
                ]
            table_ids = {(item.get('table_index'), item.get('table_caption')) for item in observations}
            if not page.isdecimal() or len(matches) != 1 or (
                len(table_ids) != 1 and matches[0].get('MARKUSH_ASSEMBLY_STATUS') == 'assembled'
            ) or any(
                item.get('subject_id') != identifier or item.get('association_status') == 'needs_review'
                for item in observations
            ):
                remaining.extend(observations)
                continue
            target = matches[0]
            existing = _json(target.get('BIOACTIVITY_OBSERVATIONS'), [])
            known = {json.dumps(item, sort_keys=True) for item in existing}
            existing.extend(item for item in observations if json.dumps(item, sort_keys=True) not in known)
            target['BIOACTIVITY_OBSERVATIONS'] = json.dumps(existing, ensure_ascii=False)
            result_pages = _json(target.get('RESULT_SOURCE_PAGES'), [])
            target['RESULT_SOURCE_PAGES'] = json.dumps(sorted({int(value) for value in result_pages} | {int(page)}))
            for field in ('SEQUENCE_EVIDENCE_PAGES', 'SEQUENCE_REFERENCE_EVIDENCE'):
                source_items = _json(target.get(field), [])
                for item in _json(row.get(field), []):
                    if item not in source_items:
                        source_items.append(item)
                if source_items:
                    target[field] = json.dumps(source_items, ensure_ascii=False)
            target.update(observation_values(target))
            target.update(user_measurement_edits(target))
            linked.append(target)

        if not linked:
            retained.append(row)
        elif remaining:
            for column in observation_values(row):
                row.pop(column, None)
            row['BIOACTIVITY_OBSERVATIONS'] = json.dumps(remaining, ensure_ascii=False)
            row['RESULT_SOURCE_PAGES'] = json.dumps(sorted({int(item['page']) for item in remaining if str(item.get('page')).isdecimal()}))
            row.update(observation_values(row))
            retained.append(row)
        elif row.get('MEASUREMENT_NOTES'):
            for target in linked:
                notes = [target.get('MEASUREMENT_NOTES'), row['MEASUREMENT_NOTES']]
                target['MEASUREMENT_NOTES'] = '\n'.join(dict.fromkeys(note for note in notes if note))

    return retained


def inventory_result_pages(page_entities) -> list[int]:
    return sorted({
        int(page['page_num']) for page in page_entities or ()
        if page.get('page_num') and any(
            item.get('evidence_kind') == 'result_row' or item.get('result_value_evidence', '').strip()
            for item in page.get('compounds', ())
        )
    })


def attach_result_tables(records, pdf_file, page_entities, *, audit_path=None, check_cancel=None):
    from utils.measurement_evidence import read_reviewed_measurement_page

    result_pages = inventory_result_pages(page_entities)
    gaps = []
    for page in result_pages:
        if check_cancel:
            check_cancel()
        try:
            result = read_reviewed_measurement_page(pdf_file, page, audit_path=audit_path)
        except Exception as exc:
            gaps.append({'page': page, 'reason': str(exc)})
            continue
        _append_observations(records, result, page_entities)
        gaps.extend({'page': page, 'reason': gap} for gap in result['gaps'])
    return result_pages, gaps


def new_recovery_session(parent_report):
    return {**parent_report, 'attempts': list(parent_report.get('attempts') or []),
        'parent_actions_used': int(parent_report.get('recovery_actions_used') or 0),
        'recovery_actions_used': 0, 'planning_failures': []}


def _read_graph_from_source(row):
    return bool(row.get('PEPTIDE_NOTATION') or row.get('SEQUENCE_TEXT')) or (
        row.get('SOURCE') == 'inventory_review'
        and row.get('LOCAL_EVIDENCE_STATUS') == 'verified'
        and row.get('STRUCTURE_TYPE') == 'complete_compound'
        and bool(row.get('COMPOUND_ID'))
        and row.get('COMPOUND_ID') == row.get('EXPECTED_COMPOUND_ID')
    )


def _recognize_source_region(row, audit_path, *, graph_candidate=None, source_crop=None):
    from PIL import Image
    from rdkit import Chem
    from utils.api_harness import APIHarness
    from utils.llm_utils import parse_read_fragment_smiles_payload, run_vision_json_task
    from utils.model_harness import parse_validated_json_object
    from utils.pose_refinement import trace_source_pose
    from utils.skill_prompt_loader import render_skill_reference

    crop = source_crop or Path(row['SEGMENT_FILE'])
    if not row.get('SMILES'):
        row['STRUCTURE_RECOVERY_STATUS'] = 'needs_review'
    metadata = {'compound_id': row.get('COMPOUND_ID'), 'scope': 'structure_recovery'}
    sequence = row.get('PEPTIDE_NOTATION') or row.get('SEQUENCE_TEXT')
    if graph_candidate is None and _read_graph_from_source(row):
        prior_evidence = _json(row.get('STRUCTURE_RECOVERY_EVIDENCE'), {})
        prior_review = prior_evidence.get('source_graph_review') or {}
        review_issues = prior_review.get('issues') or []
        prompt = render_skill_reference(
            'biocheminsight-vision-models', 'references/read_peptide_source_graph_prompt.md',
            {'SEQUENCE_EVIDENCE': str(sequence or ''),
             'PRIOR_REVIEW_ISSUES': json.dumps(review_issues, ensure_ascii=False)},
        )
        reading = run_vision_json_task(
            task_name='read_peptide_source_graph', image_file=str(crop), prompt=prompt,
            parser=parse_read_fragment_smiles_payload, audit_path=audit_path, metadata=metadata,
            context={'sequence': sequence, 'sequence_ref': row.get('SEQUENCE_REF'),
                     'prior_review_issues': review_issues},
        )
        candidate = reading['smiles']
    else:
        if graph_candidate is not None:
            candidate = graph_candidate
        else:
            client = APIHarness(os.environ.get('STRUCTURE_API_BASE_URL', 'http://harness-api:8011'), timeout=180)
            client.session.trust_env = False
            candidate = client.image('recognize', crop, {}, {}).get('smiles')
        graph, variable = _graph(candidate)
        if not graph or variable:
            return {'status': 'invalid_graph'}

        task_name = 'read_structure_pose'
        prompt = render_skill_reference(
            'biocheminsight-vision-models', 'references/read_structure_pose_prompt.md', {'SMILES': candidate},
        )

        def parse(response):
            return parse_validated_json_object(
                response, {'required_keys': ['atom_positions', 'confidence', 'evidence']}, task_name,
            )

        reading = run_vision_json_task(
            task_name=task_name, image_file=str(crop), prompt=prompt,
            parser=parse, audit_path=audit_path, metadata=metadata,
            context={'smiles': candidate, 'pose_revision': SOURCE_POSE_REVISION},
        )
    with Image.open(crop) as image:
        size = image.size
    pose = trace_source_pose(candidate, reading['atom_positions'], size,
                             abbreviations=reading.get('abbreviations', ())) if reading['confidence'] == 'high' else None
    row['STRUCTURE_RECOVERY_CANDIDATE'] = candidate
    if pose is None:
        status = 'source_coordinates_unavailable'
        row['STRUCTURE_RECOVERY_EVIDENCE'] = json.dumps({**reading, 'pose_status': status}, ensure_ascii=False)
        return {'status': status, 'evidence': reading['evidence']}
    block = Chem.MolToMolBlock(pose, forceV3000=bool(Chem.GetMolSubstanceGroups(pose)))
    proposal = {**row, 'SMILES': candidate, 'MOLBLOCK': block, 'SOURCE_MOLBLOCK': block}
    review = _verify_source_graph(proposal, audit_path, source_crop=source_crop)
    evidence = json.dumps({**reading, 'source_graph_review': review}, ensure_ascii=False)
    row['STRUCTURE_RECOVERY_EVIDENCE'] = evidence
    proposal['STRUCTURE_RECOVERY_EVIDENCE'] = evidence
    if review['status'] != 'source_graph_verified':
        return review
    if graph_candidate and graph_candidate == row.get('NAME_STRUCTURE_CANDIDATE'):
        independent = _json(row.get('INDEPENDENT_NAME_REVIEW'), {})
        proposal['INDEPENDENT_NAME_REVIEW'] = json.dumps({**independent, 'status': 'exact_match'}, ensure_ascii=False)
    elif row.get('STRUCTURE_RECOVERY_STATUS') == 'source_name_graph_conflict':
        proposal['STRUCTURE_RECOVERY_STATUS'] = row['STRUCTURE_RECOVERY_STATUS']
    if sequence and graph_candidate is None:
        from skills.name_resolution.skill import peptide_graph_validate

        validation = asyncio.run(peptide_graph_validate({'smiles': candidate}))
        status = validation['status']
        proposal.update(PEPTIDE_GRAPH_VALIDATION=json.dumps(validation, ensure_ascii=False),
                        PEPTIDE_GRAPH_STATUS=status)
    row.update(proposal, STRUCTURE_POSE_SOURCE='source_image_coordinate_graph_mapping')
    return review


def _verify_source_graph(row, audit_path, *, source_crop=None):
    from rdkit import Chem
    from pipeline import _build_confidence_review_composite, _render_structure_for_confidence_review
    from utils.llm_utils import (
        build_review_structure_confidence_prompt,
        parse_structure_confidence_review_payload,
        run_vision_json_task,
    )
    from utils.pose_refinement import transfer_source_pose

    block = row.get('MOLBLOCK') or row.get('SOURCE_MOLBLOCK')
    source = Chem.MolFromMolBlock(block) if block else None
    target = Chem.MolFromSmiles(row['SMILES'])
    if source is None or target is None:
        return {'status': 'source_coordinates_unavailable'}
    if Chem.MolToSmiles(source) != Chem.MolToSmiles(target):
        if Chem.MolToSmiles(source, isomericSmiles=False) != Chem.MolToSmiles(target, isomericSmiles=False):
            return {'status': 'source_topology_conflict'}
        aligned = transfer_source_pose(row['SMILES'], source, minimum_coverage=1.0)
        if aligned is None:
            return {'status': 'source_coordinates_unavailable'}
        block = Chem.MolToMolBlock(aligned)
    rendered = _render_structure_for_confidence_review(block)
    composite = _build_confidence_review_composite(str(source_crop or row['SEGMENT_FILE']), rendered)
    if not composite:
        return {'status': 'source_image_unavailable'}
    structure = {key: row.get(key) for key in ('SMILES', 'COMPOUND_ID', 'STRUCTURE_TYPE', 'NAME_STRUCTURE_CANDIDATE')}
    try:
        result = run_vision_json_task(
            task_name='review_structure_confidence', image_file=composite,
            prompt=build_review_structure_confidence_prompt(structure),
            parser=parse_structure_confidence_review_payload, audit_path=audit_path,
            metadata={'scope': 'source_graph_adjudication', 'compound_id': row.get('COMPOUND_ID')},
        )
    finally:
        Path(composite).unlink(missing_ok=True)
    status = 'source_graph_verified' if result['consistent'] and result['confidence'] == 'high' else 'needs_review'
    if status == 'source_graph_verified':
        row.update(MOLBLOCK=block, STRUCTURE_RECOVERY_STATUS=status, STRUCTURE_IMAGE_VERIFIED=True,
                   STRUCTURE_CONFIDENCE_REVIEW='verified')
    elif result['confidence'] == 'high':
        row.update(STRUCTURE_IMAGE_VERIFIED=False, STRUCTURE_CONFIDENCE_REVIEW='source_graph_rejected')
    return {**result, 'status': status}


def reconcile_reviewed_template_regions(records):
    from utils.sar_regions import source_region_bounds, source_region_overlap

    templates = [
        (row, bounds) for row in records
        if row.get('STRUCTURE_TYPE') == 'markush' and row.get('SMILES')
        and not row.get('COMPOUND_ID') and (bounds := source_region_bounds(row))
    ]
    retained = []
    for row in records:
        evidence = _json(row.get('LOCAL_EVIDENCE_JSON'), {})
        reviewed_region = (
            row.get('STRUCTURE_RECOVERY_STATUS') == 'geometry_only'
            and row.get('SOURCE') == 'inventory_review'
            and not any(row.get(field) for field in ('COMPOUND_ID', 'SMILES', 'STRUCTURE_REVIEW_SOURCE', 'NAME_STRUCTURE_CANDIDATE'))
            and not any(_json(row.get(field), []) for field in ('BIOACTIVITY_OBSERVATIONS', 'USER_LOCKED_FIELDS', 'USER_MEASUREMENT_EDITS'))
            and evidence.get('confidence') == 'high' and not evidence.get('compound_id')
            and (evidence.get('gap') or evidence.get('identifier_source') == 'none')
            and not evidence.get('observations')
        )
        if reviewed_region and (bounds := source_region_bounds(row)):
            candidates = [
                template for template, region in templates
                if str(template.get('PAGE_NUM')) == str(row.get('PAGE_NUM'))
                and source_region_overlap(bounds, region) >= .8
            ]
            if len(candidates) == 1:
                target = candidates[0]
                sources = _json(target.get('REGION_RECOVERY_EVIDENCE'), [])
                target['REGION_RECOVERY_EVIDENCE'] = json.dumps([*sources, row], ensure_ascii=False)
                continue
        retained.append(row)
    return retained


def attach_reviewed_structure_types(records, page_entities):
    inventory = {}
    for entity in page_entities or ():
        for item in entity.get('compounds', ()):
            label = item.get('label_in_page')
            kind = item.get('structure_type')
            if item.get('evidence_kind') == 'drawn_structure' and label and item.get('evidence') and kind != 'unknown':
                inventory.setdefault((str(entity['page_num']), label), []).append(item)
    for row in records:
        if row.get('STRUCTURE_TYPE') or row.get('STRUCTURE_REVIEW_SOURCE') == 'user' or row.get('LOCAL_EVIDENCE_STATUS') != 'verified':
            continue
        page = str(row.get('PAGE_NUM'))
        label = row.get('COMPOUND_ID')
        evidence = inventory.get((page, label), [])
        kinds = {item['structure_type'] for item in evidence} & {'complete_compound', 'markush', 'fragment'}
        if len(kinds) == 1 and all(item['structure_type'] in kinds for item in evidence):
            row['STRUCTURE_TYPE'] = kinds.pop()
            row['SOURCE_STRUCTURE_TYPE_EVIDENCE'] = json.dumps({
                'page': page, 'source_label': label, 'evidence': [item['evidence'] for item in evidence],
            }, ensure_ascii=False)


def reconcile_inventoried_structure_regions(records, page_entities):
    from utils.sar_regions import source_region_bounds, source_region_overlap

    labels_by_page = {}
    for page in page_entities or ():
        labels_by_page[str(page['page_num'])] = {
            item['label_in_page'] for item in page.get('compounds', ())
            if item.get('evidence_kind') == 'drawn_structure' and item.get('label_in_page')
        }
    verified_by_page = {}
    for row in records:
        page = str(row.get('PAGE_NUM'))
        label = row.get('COMPOUND_ID')
        expected = row.get('EXPECTED_COMPOUND_ID')
        if (
            not label and expected in labels_by_page.get(page, set())
            and row.get('SOURCE') == 'inventory_review'
            and row.get('LOCAL_EVIDENCE_STATUS') == 'verified'
            and 'COMPOUND_ID' not in _json(row.get('USER_LOCKED_FIELDS'), [])
        ):
            reading = _json(row.get('LOCAL_EVIDENCE_JSON'), {})
            if (reading.get('compound_id') == expected and reading.get('confidence') == 'high'
                    and reading.get('identifier_source') in {'drawing', 'heading'}):
                row.update(COMPOUND_ID=expected, ID_SOURCE='local_region_evidence', ID_CONFIDENCE='high')
                label = expected
        if (
            label in labels_by_page.get(page, set()) and row.get('EXPECTED_COMPOUND_ID') == label
            and row.get('LOCAL_EVIDENCE_STATUS') == 'verified' and (box := source_region_bounds(row))
        ):
            verified_by_page.setdefault(page, []).append((row, box))
    retained = []
    for row in records:
        page = str(row.get('PAGE_NUM'))
        label = row.get('COMPOUND_ID')
        graph, variable = _graph(row.get('SMILES'))
        if (
            label and label not in labels_by_page.get(page, set()) and (not graph or variable)
            and row.get('ID_SOURCE') == 'local_region_evidence'
            and not any(row.get(field) for field in ('EXPECTED_COMPOUND_ID', 'SEQUENCE_REF', 'SEQUENCE_TEXT',
                                                     'STRUCTURE_REVIEW_SOURCE', 'STRUCTURE_IMAGE_VERIFIED', 'NAME_STRUCTURE_CANDIDATE'))
            and not any(_json(row.get(field), []) for field in ('BIOACTIVITY_OBSERVATIONS', 'USER_LOCKED_FIELDS', 'USER_MEASUREMENT_EDITS'))
            and (box := source_region_bounds(row))
        ):
            matches = [target for target, region in verified_by_page.get(page, ()) if source_region_overlap(box, region) >= .7]
            if len(matches) == 1:
                target = matches[0]
                evidence = _json(target.get('REGION_RECOVERY_EVIDENCE'), [])
                target['REGION_RECOVERY_EVIDENCE'] = json.dumps([*evidence, row], ensure_ascii=False)
                continue
        retained.append(row)
    return retained


def recover_sar_rows(records, pdf_file, output_dir, *, page_entities=None, result_pages=None, max_actions=8, audit_path=None, progress=None,
                     filtered_structures=(), markush_groups=None):
    from utils.measurement_evidence import read_reviewed_measurement_page, review_structure_regions
    import constants
    from copy import deepcopy
    from utils.measurement_evidence import structure_result_fields

    records = [structure_result_fields(row) for row in deepcopy(records)]
    records = reconcile_inventoried_structure_regions(records, page_entities)
    attach_reviewed_structure_types(records, page_entities)
    records = reconcile_reviewed_template_regions(records)
    records = link_assembled_result_rows(records)
    input_digest = hashlib.sha256(json.dumps(records, sort_keys=True, default=str).encode()).hexdigest()
    checkpoint_path = Path(output_dir) / 'recovery_checkpoint.json'
    report = save_sar_report(output_dir, records, page_entities=page_entities, result_pages=result_pages,
                             markush_groups=markush_groups or ())
    try:
        checkpoint = json.loads(checkpoint_path.read_text())
        if checkpoint.get('input_digest') == input_digest:
            records, report = checkpoint['records'], checkpoint['report']
            result_pages = report.get('result_pages')
    except (OSError, ValueError, KeyError): pass
    def checkpoint():
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=checkpoint_path.parent, suffix='.checkpoint.tmp')
        try:
            with os.fdopen(fd, 'w') as stream:
                json.dump({'input_digest': input_digest, 'records': records, 'report': report}, stream, ensure_ascii=False)
            os.replace(temporary, checkpoint_path)
        finally:
            if os.path.exists(temporary): os.unlink(temporary)

    used = int(report.get('recovery_actions_used') or 0)
    for round_index in range(3):
        report = assess_sar(records, page_entities=page_entities, result_pages=result_pages, previous=report,
                            markush_groups=markush_groups or ())
        if not report['gaps'] or used >= max_actions or report['planning_failures']: break
        try:
            actions = select_recovery_actions(report, max_actions=min(4, max_actions-used), audit_path=audit_path)
        except Exception as exc:
            report['planning_failures'].append(f'{type(exc).__name__}: {str(exc)[:180]}')
            checkpoint()
            break
        if not actions or all(action['operation'] == 'human_review' for action in actions): break
        for action in actions:
            if action['operation'] == 'human_review': continue
            used += 1
            if progress: progress(used, max_actions, action)
            operation, row_index = action['operation'], action.get('row_index')
            row = records[row_index] if row_index is not None and row_index < len(records) else None
            attempt = {'gap_id': action['gap_id'], 'operation': operation, 'page': action.get('page'), 'round': round_index, 'status': 'unresolved'}
            try:
                if operation == 'discover_measurements':
                    import fitz
                    from pipeline import assay_discovery_checkpoint_dir
                    from utils.measurement_evidence import discover_pdf_measurements
                    with fitz.open(pdf_file) as document: pages = list(range(1, document.page_count + 1))
                    result_pages, names, decisions, _ = discover_pdf_measurements(
                        pdf_file, pages, audit_path=audit_path, checkpoint_dir=assay_discovery_checkpoint_dir(pdf_file))
                    report['result_pages'] = result_pages
                    report['measurement_discovery'] = {'pages': result_pages, 'names': names, 'decisions': decisions}
                    attempt['status'] = 'reviewed'
                elif operation == 'read_region_evidence' and row is not None:
                    attempt['region_revision'] = REGION_EVIDENCE_REVISION
                    review_structure_regions([{
                        'row': row, 'page_num': action.get('page'), 'box_json_path': row.get('BOX_COORDS_FILE'),
                        'page_image_path': row.get('PAGE_IMAGE_FILE'),
                    }], audit_path=audit_path, require_answers=True)
                    attach_reviewed_structure_types([row], page_entities)
                    attempt['status'] = row.get('LOCAL_EVIDENCE_STATUS', 'unresolved')
                elif operation == 'check_assembly_names':
                    import fitz
                    from utils.text_fragment_assembly import crosscheck_assembly_names

                    targets = [
                        records[gap['row_index']] for gap in report['gaps']
                        if gap['field'] == 'independent_name' and gap.get('row_index') is not None
                    ]
                    assemblies = [{
                        'compound_id': target['COMPOUND_ID'], 'assembled_smiles': target['SMILES'],
                        'assembly_status': 'assembled',
                    } for target in targets]
                    with fitz.open(pdf_file) as document:
                        pages = [{'page': page.number + 1, 'markdown': page.get_text()} for page in document]
                    crosscheck_assembly_names(assemblies, pages, audit_path=audit_path)
                    for target, assembly in zip(targets, assemblies):
                        review = assembly['independent_name_review']
                        target['INDEPENDENT_NAME_REVIEW'] = json.dumps(review, ensure_ascii=False)
                        if review.get('status') in {'exact_match', 'no_named_heading'}:
                            target['LOCAL_EVIDENCE_STATUS'] = 'verified'
                    attempt.update(status='reviewed', name_review_counts=dict(Counter(
                        assembly['independent_name_review']['status'] for assembly in assemblies
                    )))
                elif operation == 'check_assembly_captions':
                    from utils.text_fragment_assembly import crosscheck_assembly_captions

                    targets = [
                        records[gap['row_index']] for gap in report['gaps']
                        if gap.get('name_status') == 'unresolved'
                    ]
                    crosscheck_assembly_captions(targets, page_entities or (), pdf_file, audit_path=audit_path)
                    attempt.update(status='reviewed', name_review_counts=dict(Counter(
                        _json(target['INDEPENDENT_NAME_REVIEW'], {})['status'] for target in targets
                    )))
                elif operation in {'opsin_resolve', 'pubchem_lookup'}:
                    result = asyncio.run(resolve_gap_name({**report, 'attempts': list(report.get('attempts', []))}, action))
                    attempt.update(status=result.get('status'), result=result)
                    candidate = result.get('smiles') or (result.get('record') or {}).get('isomeric_smiles')
                    if row is not None and candidate and _graph(candidate)[0]:
                        row['NAME_STRUCTURE_CANDIDATE'] = candidate
                        row['NAME_STRUCTURE_SOURCE'] = operation
                        row['STRUCTURE_RECOVERY_STATUS'] = 'needs_visual_identity_check'
                elif operation in {'recognize_smiles', 'trace_source_pose', 'verify_name_candidate'} and row is not None:
                    attempt['pose_revision'] = SOURCE_POSE_REVISION
                    if operation == 'recognize_smiles' and _read_graph_from_source(row):
                        attempt['recognition_revision'] = PEPTIDE_SOURCE_RECOGNITION_REVISION
                    graph_field = {'trace_source_pose': 'SMILES', 'verify_name_candidate': 'NAME_STRUCTURE_CANDIDATE'}.get(operation)
                    source_crop = None
                    if operation == 'recognize_smiles' and _read_graph_from_source(row):
                        from utils.sar_regions import render_source_region

                        target = Path(output_dir) / 'source_graph' / f"{action['unit_id']}.png"
                        source_crop = render_source_region(pdf_file, row, target)
                        if source_crop is None:
                            raise ValueError('Source region coordinates are required for graph recognition')
                    result = _recognize_source_region(row, audit_path,
                        graph_candidate=row[graph_field] if graph_field else None, source_crop=source_crop)
                    attempt.update(status=result['status'], result=result)
                elif operation == 'verify_source_graph' and row is not None:
                    result = _verify_source_graph(row, audit_path)
                    attempt.update(status=result['status'], result=result)
                elif operation == 'peptide_graph_validate' and row is not None:
                    from skills.name_resolution.skill import peptide_graph_validate
                    result = asyncio.run(peptide_graph_validate({'smiles': row.get('SMILES')}))
                    row['PEPTIDE_GRAPH_VALIDATION'] = json.dumps(result, ensure_ascii=False)
                    row['PEPTIDE_GRAPH_STATUS'] = str(result.get('status') or 'unresolved')
                    attempt.update(status=result.get('status'), result=result, validation_revision=PEPTIDE_VALIDATION_REVISION)
                elif operation == 'read_result_table':
                    attempt['reader_revision'] = measurement_reader_revision()
                    result = read_reviewed_measurement_page(pdf_file, int(action['page']), audit_path=audit_path)
                    _append_observations(records, result, page_entities)
                    from utils.text_fragment_assembly import attach_source_name_candidates
                    attach_source_name_candidates(records, page_entities)
                    page = int(action['page'])
                    absence = result.get('no_result_evidence')
                    if not result.get('window_errors') and (result['records'] or absence or result['gaps']):
                        report['table_gaps'] = [
                            gap for gap in report.get('table_gaps', ()) if int(gap['page']) != page
                        ]
                    table_gaps = report.setdefault('table_gaps', [])
                    for reason in result['gaps']:
                        entry = {'page': page, 'reason': reason}
                        if entry not in table_gaps:
                            table_gaps.append(entry)
                    if absence:
                        attempt.update(status='no_results_verified', no_result_evidence=absence)
                    else:
                        attempt.update(status='recovered' if result['records'] else 'no_extractable_records', gaps=result['gaps'])
                elif operation == 'locate_boxes':
                    from utils.sar_regions import locate_structure_regions
                    subjects = [
                        gap['expected_subject'] for gap in report['gaps']
                        if gap['field'] == 'coverage' and gap.get('evidence_kind') == 'drawing'
                        and str(gap['page']) == str(action['page'])
                    ]
                    additions = locate_structure_regions(pdf_file, int(action['page']),
                        str(Path(output_dir) / f"region_recovery_{action['page']}"), records,
                        subjects=subjects, audit_path=audit_path)
                    records.extend(additions)
                    located = [row for row in additions if row.get('EXPECTED_COMPOUND_ID')]
                    if located:
                        review_structure_regions([
                            {'row': row, 'page_num': action['page'], 'box_json_path': row['BOX_COORDS_FILE'],
                             'page_image_path': row['PAGE_IMAGE_FILE']}
                            for row in located
                        ], audit_path=audit_path)
                        attach_reviewed_structure_types(located, page_entities)
                    attempt.update(status='geometry_acquired' if additions else 'no_new_regions',
                                   verified_subjects=[
                                       row['COMPOUND_ID'] for row in located
                                       if row.get('LOCAL_EVIDENCE_STATUS') == 'verified'
                                       and row.get('COMPOUND_ID') == row['EXPECTED_COMPOUND_ID']
                                   ])
                elif operation == 'assemble_fragments':
                    attempt['assembly_revision'] = MARKUSH_ASSEMBLY_REVISION
                    from pipeline import plan_markush_relationships_for_group, _build_markush_assembled_structure_records
                    page = int(action['page'])
                    local = [item for item in filtered_structures if str(item.get('PAGE_NUM')) == str(page)]
                    prior = [
                        item for group in markush_groups or ()
                        for item in group.get('structure_candidates', ())
                        if str(item.get('page')).isdigit() and int(item['page']) < page
                    ]
                    payload = plan_markush_relationships_for_group(
                        pdf_file, [page], records, local, str(Path(output_dir) / f'assembly_recovery_{page}'),
                        audit_path=audit_path, prior_markush_candidates=prior, definition_pages=[page],
                    )
                    additions = _build_markush_assembled_structure_records(payload or {})
                    def member_key(item):
                        return (str(item.get('COMPOUND_ID') or ''), _graph(item.get('SMILES'))[0], str(item.get('PAGE_NUM') or ''))

                    known = {
                        member_key(item) for item in records
                        if item.get('MARKUSH_ASSEMBLY_STATUS') == 'assembled'
                        and item.get('MARKUSH_ASSEMBLY_VISUAL_REVIEW') == 'passed'
                    }
                    recovered = []
                    corrections = []
                    for addition in additions:
                        key = member_key(addition)
                        correction = reconcile_table_assembly(records, addition)
                        if correction:
                            corrections.append(correction)
                            recovered.append(key[0])
                        elif key not in known:
                            records.append(addition)
                            known.add(key)
                            recovered.append(key[0])
                    if recovered:
                        records = link_assembled_result_rows(records)
                    attempt.update(
                        status='verified_members' if recovered else 'no_new_members' if additions else 'assembly_needs_evidence',
                        recovered_compound_ids=recovered,
                        table_assembly_corrections=corrections,
                    )
                elif operation == 'review_template_scope':
                    from utils.sar_regions import review_template_scope

                    page = int(action['page'])
                    rows = [
                        records[gap['row_index']] for gap in report['gaps']
                        if gap['field'] == 'template_scope' and str(gap['page']) == str(page)
                    ]
                    attempt.update(status='reviewed', reviewed=review_template_scope(pdf_file, page, rows, audit_path=audit_path))
                else: attempt['status'] = 'not_executable'
            except Exception as exc:
                attempt.update(status='failed', error=f'{type(exc).__name__}: {str(exc)[:200]}')
            report.setdefault('attempts', []).append(attempt)
            report['recovery_actions_used'] = used
            checkpoint()
    records = link_assembled_result_rows(records)
    report = assess_sar(records, page_entities=page_entities, result_pages=result_pages, previous=report,
                        markush_groups=markush_groups or ())
    report['next_actions'] = plan_recovery(report)
    report['recovery_actions_used'] = used
    report['execution_status'] = 'blocked_provider' if report['planning_failures'] else 'partial' if report['gaps'] else 'finished'
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    (Path(output_dir) / 'sar_harness.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return records, report
