import os
from pathlib import Path as _FsPath  # used by box-gate short-circuit
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:64,garbage_collection_threshold:0.8')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '4')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
import shutil
import json
import re
import gc
import numpy as np
import pandas as pd
import cv2
import threading
from contextlib import contextmanager
import ctypes
import time
import tempfile

import torch
from utils.structure_recognition import StructureRecognizer, normalize_segment_array

from utils.structure_mode import markush_assembly_enabled
from utils import perception_provider
from utils.perception_provider import PerceptionPromptNeeded
from utils.structure_router import glyph_backend_available
import constants as project_constants
from utils.image_utils import save_box_image
from utils.pdf_utils import split_pdf_to_images
from utils.file_utils import create_directory
from utils.model_harness import ModelCapacityError
from utils.llm_utils import (
    VISION_MODEL_CONCURRENCY,
    build_label_only_structure_role_review_prompt,
    build_review_structure_primary_id_prompt,
    build_review_structure_id_prompt,
    build_structure_to_id_prompt,
    classify_structure_candidate,
    parse_visual_structure_id_payload,
    review_structure_box_completeness,
    run_vision_json_task,
    structure_to_id,
)

from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
import concurrent.futures

# 全局 GPU 锁，避免 MolNexTR 并发冲突和显存碎片化
predict_lock = threading.Lock()


@contextmanager
def predict_lock_guard():
    """Bounded acquire: a page thread killed mid-recognition can leave the
    lock held; later pages must fail fast instead of hanging for the full
    per-page timeout and cascading the stall."""
    acquired = predict_lock.acquire(timeout=PREDICT_LOCK_WAIT_SECONDS)
    if not acquired:
        raise TimeoutError(
            f'predict_lock held longer than {PREDICT_LOCK_WAIT_SECONDS}s by a stuck recognition'
        )
    try:
        yield
    finally:
        predict_lock.release()

# 超时设置（秒），可通过 constants 配置：避免慢速 visual model server
# 让每页都等待固定的硬超时。
MODEL_TIMEOUT = int(getattr(project_constants, 'STRUCTURE_MODEL_TIMEOUT_SECONDS', 180))
PAGE_PROCESSING_TIMEOUT = int(getattr(project_constants, 'STRUCTURE_PAGE_PROCESSING_TIMEOUT_SECONDS', 240))
PREDICT_LOCK_WAIT_SECONDS = int(
    getattr(project_constants, 'STRUCTURE_PREDICT_LOCK_WAIT_SECONDS', 0)
) or PAGE_PROCESSING_TIMEOUT
STRUCTURE_FILTER_ENABLED = bool(getattr(project_constants, 'STRUCTURE_FILTER_ENABLED', True))
SAVE_FILTERED_STRUCTURES = bool(getattr(project_constants, 'SAVE_FILTERED_STRUCTURES', True))
DEFAULT_STRUCTURE_FILTER_STRICTNESS = str(getattr(project_constants, 'STRUCTURE_FILTER_STRICTNESS', 'strict')).strip().lower()
DEFAULT_STRUCTURE_PAGE_WORKERS = int(getattr(project_constants, 'STRUCTURE_PAGE_WORKERS', 0) or 0)
DEFAULT_STRUCTURE_ID_BATCH_SIZE = int(getattr(project_constants, 'STRUCTURE_ID_BATCH_SIZE', 0) or 0)
DEFAULT_STRUCTURE_ID_MAX_INFLIGHT = int(getattr(project_constants, 'STRUCTURE_ID_MAX_INFLIGHT', 0) or 0)
DEFAULT_STRUCTURE_PAGE_MAX_INFLIGHT = int(getattr(project_constants, 'STRUCTURE_PAGE_MAX_INFLIGHT', 0) or 0)
# Questions a structure can ask in turn: its type, a border review, the box
# gate, a label, a ring probe. A page is asked in that many rounds at most.
_PAGE_ROUNDS = 8
# Stages of a structure's identification: page roles, label evidence, its ID.
_ID_STAGES = 3
STRUCTURE_ID_VERIFIER_ENABLED = bool(getattr(project_constants, 'STRUCTURE_ID_VERIFIER_ENABLED', True))
STRUCTURE_ID_VERIFIER_CONDITIONAL = bool(getattr(project_constants, 'STRUCTURE_ID_VERIFIER_CONDITIONAL', True))
STRUCTURE_ID_VERIFIER_SCHEME_SOURCES = set(getattr(
    project_constants, 'STRUCTURE_ID_VERIFIER_SCHEME_SOURCES',
    ('heading', 'cross_page_heading', 'row_label'),
) or ())
STRUCTURE_PRIMARY_ID_REVIEW_ENABLED = bool(getattr(project_constants, 'STRUCTURE_PRIMARY_ID_REVIEW_ENABLED', True))


_DUMMY_ATTACHMENT_PATTERN = re.compile(r'\[\d*\*\]')


def _smiles_has_attachment_dummy(smiles: str) -> bool:
    """True when a decoded SMILES carries a dummy attachment atom (R-group site).

    A dummy atom like [*], [1*], [4*] means MolNexTR decoded a variable
    attachment point, which is the chemical signature of a Markush scaffold.
    """
    return bool(smiles and _DUMMY_ATTACHMENT_PATTERN.search(smiles))


def _molnextr_issue_reason(prediction):
    issues = tuple(getattr(prediction, 'quality_issues', ()) or ())
    if not issues:
        return ''
    return 'MolNexTR output failed structure quality checks: ' + '; '.join(issues)


# Low-confidence attachment atoms ("*") are expected on markush/fragment
# and resolved by assembly; fatal treatment would starve assembly of the scaffold.
# 'superatom_label_kept:' marks a chemically-impossible bonded label (e.g. a
# noble-gas misread of 'Me') kept as a labeled attachment point: the molecule
# decodes, the label stays visible for review via MOLNEXTR_QUALITY_ISSUES and
# the molblock alias, so clearing it would only re-create the data loss the
# rescue exists to prevent.
_NON_FATAL_QUALITY_ISSUE_PREFIXES = (
    'low_confidence_molnextr_attachment_atom:',
    'superatom_label_kept:',
    # Decode vs attachment-set-head disagreement: informational for gates and
    # risk scoring; destroying the decode would discard the 15-pt recoverable
    # bucket the head already got right.
    'cardinality_head_mismatch:',
)


STRUCTURE_TTA_SECOND_PASS_ENABLED = bool(
    getattr(project_constants, 'STRUCTURE_TTA_SECOND_PASS_ENABLED', True))
STRUCTURE_TTA_VIEWS = ('identity', 'scale110', 'scale90', 'blur', 'rot2', 'pad10')
STRUCTURE_TTA_VOTE_MIN_WIN = 2  # canonical votes needed to accept a TTA winner


def _tta_augmented_views(image):
    """Six domain-alignment views of one segment crop (identity first)."""
    views = []
    height, width = image.shape[:2]

    def _white_border(img, m):
        return cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT,
                                  value=(255, 255, 255))

    for kind in STRUCTURE_TTA_VIEWS:
        try:
            if kind == 'identity':
                views.append((kind, image))
            elif kind == 'scale110':
                views.append((kind, cv2.resize(
                    image, (int(width * 1.1), int(height * 1.1)),
                    interpolation=cv2.INTER_CUBIC)))
            elif kind == 'scale90':
                views.append((kind, cv2.resize(
                    image, (max(32, int(width * 0.9)), max(32, int(height * 0.9))),
                    interpolation=cv2.INTER_CUBIC)))
            elif kind == 'blur':
                views.append((kind, cv2.GaussianBlur(image, (3, 3), 0)))
            elif kind == 'rot2':
                matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 2, 1.0)
                views.append((kind, cv2.warpAffine(
                    image, matrix, (width, height), flags=cv2.INTER_CUBIC,
                    borderValue=(255, 255, 255))))
            elif kind == 'pad10':
                views.append((kind, _white_border(image, 10)))
        except Exception:
            continue
    return views


def _tta_vote_smiles(candidate_smiles):
    """Canonical majority vote over candidate SMILES (fallback: first)."""
    try:
        from rdkit import Chem
        votes = {}
        for candidate in candidate_smiles:
            mol = Chem.MolFromSmiles(candidate)
            if mol is None:
                continue
            key = Chem.MolToSmiles(mol)
            votes[key] = votes.get(key, 0) + 1
        if not votes:
            return ''
        return max(votes.items(), key=lambda kv: kv[1])[0]
    except Exception:
        return ''


def _tta_second_pass_smiles(recognizer, page_image, segment_bbox,
                            structure_type, idx=None, page_num=None):
    """conditional TTA second pass: decode six augmented views of the
    segment crop and return the canonical majority SMILES ('' if no view
    decodes or the vote cannot reach STRUCTURE_TTA_VOTE_MIN_WIN)."""
    try:
        import os
        import tempfile
        x1, y1, x2, y2 = bbox_yxyx_to_xyxy(segment_bbox)
        height, width = page_image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        base_crop = page_image[y1:y2, x1:x2]
        if base_crop.size == 0:
            return ''
        candidate_smiles = []
        for view_index, (kind, view) in enumerate(_tta_augmented_views(base_crop)):
            if view.size == 0:
                continue
            temp_path = os.path.join(
                tempfile.gettempdir(), f'tta_{os.getpid()}_{idx}_{page_num}_{view_index}.png')
            if not cv2.imwrite(temp_path, view):
                continue
            try:
                prediction = recognizer.predict_segment_files(
                    [temp_path],
                    batch_size=1,
                    return_confidence=True,
                    expected_structure_types=[structure_type],
                )[0]
                candidate = str(getattr(prediction, 'smiles', '') or '').strip()
                if candidate:
                    candidate_smiles.append(candidate)
            except Exception:
                continue
            finally:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
        return _tta_vote_smiles(candidate_smiles)
    except Exception:
        return ''


def _molnextr_has_fatal_quality_issue(prediction) -> bool:
    """True if any quality issue is fatal (should clear smiles/molblock)."""
    issues = tuple(getattr(prediction, 'quality_issues', ()) or ())
    return any(
        not any(issue.startswith(p) for p in _NON_FATAL_QUALITY_ISSUE_PREFIXES)
        for issue in issues
    )


def _molnextr_has_fatal_quality_issue_from_dict(row_data: dict) -> bool:
    """Check fatal quality issues from a row dict (after structure processing)."""
    issues_str = str(row_data.get('MOLNEXTR_QUALITY_ISSUES', '') or '')
    if not issues_str:
        return False
    issues = [s.strip() for s in issues_str.split(';') if s.strip()]
    return any(
        not any(issue.startswith(p) for p in _NON_FATAL_QUALITY_ISSUE_PREFIXES)
        for issue in issues
    )


def _molnextr_metadata_fields(prediction):
    if prediction is None:
        return {}
    fields = {}
    quality_reason = _molnextr_issue_reason(prediction)
    if quality_reason:
        fields['MOLNEXTR_QUALITY_ISSUES'] = quality_reason
    routed_expert = str(getattr(prediction, 'routed_expert', '') or '').strip()
    if routed_expert:
        fields['MOLNEXTR_ROUTED_EXPERT'] = routed_expert
    expected_structure_type = str(getattr(prediction, 'expected_structure_type', '') or '').strip()
    if expected_structure_type:
        fields['MOLNEXTR_EXPECTED_STRUCTURE_TYPE'] = expected_structure_type
    expert_weights = tuple(getattr(prediction, 'expert_weights', ()) or ())
    if expert_weights:
        fields['MOLNEXTR_EXPERT_WEIGHTS'] = json.dumps(
            [float(value) for value in expert_weights],
            ensure_ascii=False,
        )
    routing_strategy = str(getattr(prediction, 'routing_strategy', '') or '').strip()
    if routing_strategy:
        fields['MOLNEXTR_ROUTING_STRATEGY'] = routing_strategy
    for attr, key in (
        ('routing_forced_default', 'MOLNEXTR_ROUTING_FORCED_DEFAULT'),
        ('routing_forced_complete', 'MOLNEXTR_ROUTING_FORCED_COMPLETE'),
    ):
        value = getattr(prediction, attr, None)
        if value is not None:
            fields[key] = bool(value)
    for attr, key in (
        ('routing_confidence', 'MOLNEXTR_ROUTING_CONFIDENCE'),
        ('routing_required_threshold', 'MOLNEXTR_ROUTING_REQUIRED_THRESHOLD'),
        ('confidence', 'MOLNEXTR_CONFIDENCE'),
    ):
        try:
            value = float(getattr(prediction, attr, -1.0))
        except (TypeError, ValueError):
            continue
        if value >= 0.0:
            fields[key] = value
    return fields

_SECONDARY_LOCAL_ID_PATTERN = re.compile(
    r'^\s*(?:'
    r'(?:enant|enantiomer|peak|isomer|stereoisomer|diastereomer|form|salt|fraction)\s*[- ]?\s*[\w().-]+'
    r'|[A-Z]\s*[- ]\s*\d+[A-Za-z]?'
    r')\s*$',
    flags=re.IGNORECASE,
)


def bbox_yxyx_to_xyxy(bbox):
    """Identity normalization for XYXY boxes (see utils.image_utils)."""
    if bbox is None or len(bbox) != 4:
        raise ValueError(f"Invalid bbox: {bbox}")
    x1, y1, x2, y2 = [int(v) for v in bbox]
    return x1, y1, x2, y2


def padded_segment_retry_crop(page, bbox, page_num, idx, segmented_dir, pad_frac=0.2):
    """Expanded re-crop of a segment for one recognition retry.

    Substituent crops sit at the end of a wavy bond; detector boxes varying
    by a few pixels truncate the substituent and MolNexTR decodes nothing.
    A 20%-padded crop restores the local drawing context. Returns the padded
    crop path, or None when the bbox is unusable.
    """
    try:
        x1, y1, x2, y2 = bbox_yxyx_to_xyxy(bbox)
    except (ValueError, TypeError):
        return None
    if page is None or page.size == 0:
        return None
    height, width = page.shape[:2]
    pad_x = max(4, int((x2 - x1) * pad_frac))
    pad_y = max(4, int((y2 - y1) * pad_frac))
    x1, x2 = max(0, x1 - pad_x), min(width, x2 + pad_x)
    y1, y2 = max(0, y1 - pad_y), min(height, y2 + pad_y)
    crop = page[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    path = os.path.join(segmented_dir, f'segment_{page_num}_{idx}_pad.png')
    try:
        cv2.imwrite(path, crop)
    except Exception:
        return None
    return path


def get_available_memory_gb():
    try:
        if os.path.exists('/proc/meminfo'):
            with open('/proc/meminfo', 'r', encoding='utf-8') as f:
                for line in f:
                    if line.startswith('MemAvailable:'):
                        parts = line.split()
                        if len(parts) >= 2:
                            kb_value = int(parts[1])
                            return kb_value / (1024 * 1024)
    except Exception:
        pass
    return None


def resolve_structure_runtime_settings(batch_size=4, page_workers=None, id_batch_size=None):
    requested_batch_size = max(1, int(batch_size or 1))
    requested_page_workers = int(page_workers or DEFAULT_STRUCTURE_PAGE_WORKERS or 0)
    requested_id_batch_size = int(id_batch_size or DEFAULT_STRUCTURE_ID_BATCH_SIZE or 0)

    available_memory_gb = get_available_memory_gb()
    if requested_page_workers > 0:
        resolved_page_workers = requested_page_workers
    else:
        if torch.cuda.is_available():
            memory_cap = 1
        elif available_memory_gb is None:
            memory_cap = 2
        elif available_memory_gb < 8:
            memory_cap = 1
        elif available_memory_gb < 16:
            memory_cap = 2
        elif available_memory_gb < 32:
            memory_cap = 3
        else:
            memory_cap = 4
        resolved_page_workers = min(requested_batch_size, memory_cap)

    if requested_id_batch_size > 0:
        resolved_id_batch_size = requested_id_batch_size
    else:
        resolved_id_batch_size = min(requested_batch_size, 4)

    resolved_page_workers = max(1, resolved_page_workers)
    resolved_id_batch_size = max(1, resolved_id_batch_size)

    print(
        "Structure runtime settings: "
        f"requested_batch_size={requested_batch_size}, "
        f"page_workers={resolved_page_workers}, "
        f"id_batch_size={resolved_id_batch_size}, "
        f"available_memory_gb={available_memory_gb:.2f}" if available_memory_gb is not None
        else "Structure runtime settings: "
             f"requested_batch_size={requested_batch_size}, "
             f"page_workers={resolved_page_workers}, "
             f"id_batch_size={resolved_id_batch_size}, "
             "available_memory_gb=unknown"
    )
    return resolved_page_workers, resolved_id_batch_size


def parse_compound_id_response(raw_value):
    if raw_value is None:
        return None
    if not isinstance(raw_value, str):
        value = str(raw_value).strip()
        return value or None

    value = raw_value.strip()
    if not value:
        return None

    if '```' in value:
        fence_parts = value.split('```')
        for part in fence_parts:
            stripped_part = part.strip()
            if stripped_part.startswith('{') and stripped_part.endswith('}'):
                value = stripped_part
                break
            if '\n' in stripped_part:
                maybe_json = stripped_part.split('\n', 1)[1].strip()
                if maybe_json.startswith('{') and maybe_json.endswith('}'):
                    value = maybe_json
                    break

    try:
        payload = json.loads(value)
        if isinstance(payload, dict):
            for key in ('COMPOUND_ID', 'compound_id', 'VALUE', 'value', 'ID', 'id', 'answer', 'Answer'):
                if key in payload:
                    candidate = payload[key]
                    if candidate is None:
                        continue
                    return parse_compound_id_response(str(candidate).strip())
    except Exception:
        pass

    compact_value = re.sub(r'\s+', ' ', value).strip()
    if not compact_value:
        return None
    if compact_value.lower() in {'none', 'null'} or compact_value.lower().startswith('error:'):
        return None
    return compact_value


def parse_structure_id_response(raw_value):
    """Parse legacy string or structured visual-ID model output."""
    metadata = {
        'compound_id': None,
        'visual_role': '',
        'id_source': '',
        'evidence': '',
        'confidence': '',
        'raw_response': raw_value if isinstance(raw_value, str) else '',
    }
    if raw_value is None:
        return metadata

    value = str(raw_value).strip() if not isinstance(raw_value, dict) else raw_value
    payload = value if isinstance(value, dict) else None
    if isinstance(value, str) and value:
        # normalize sequence-labeled identities in the string branch
        # too ('SEQ ID NO. 22' → 'SEQ22') — same contract as the dict branch.
        seq_match = re.match(
            r'^\s*SEQ\.?\s*(?:ID\.?\s*)?NO\.?\s*[:.]?\s*([0-9]{1,5})\s*$', value,
            flags=re.IGNORECASE)
        if seq_match:
            value = f"SEQ{seq_match.group(1)}"
        json_text = value
        if '```' in json_text:
            for part in json_text.split('```'):
                stripped_part = part.strip()
                if stripped_part.startswith('{') and stripped_part.endswith('}'):
                    json_text = stripped_part
                    break
                if '\n' in stripped_part:
                    maybe_json = stripped_part.split('\n', 1)[1].strip()
                    if maybe_json.startswith('{') and maybe_json.endswith('}'):
                        json_text = maybe_json
                        break
        try:
            maybe_payload = json.loads(json_text)
            if isinstance(maybe_payload, dict):
                payload = maybe_payload
        except Exception:
            payload = None

    if isinstance(payload, dict):
        for key in ('COMPOUND_ID', 'compound_id', 'VALUE', 'value', 'ID', 'id', 'answer', 'Answer'):
            if key in payload:
                metadata['compound_id'] = parse_compound_id_response(payload.get(key))
                break
        metadata['visual_role'] = str(payload.get('VISUAL_ROLE') or payload.get('visual_role') or '').strip()
        metadata['id_source'] = str(payload.get('ID_SOURCE') or payload.get('id_source') or '').strip()
        # capability boundary: cyclic-peptide patents label their target
        # structures with SEQUENCE ids ("SEQ ID NO: 53"). These are legitimate
        # compound identities in this document family — canonicalize every
        # surface variant ('SEQ ID NO. 53', 'SEQ NO 53', 'SEQ53') to 'SEQ53'
        # so cross-page rows unify, and register the sequence reference so the
        # structure↔sequence link survives into the document context.
        cpd = metadata.get('compound_id')
        if isinstance(cpd, str):
            seq_ref = re.match(
                r'^\s*SEQ\.?\s*(?:ID\.?\s*)?NO\.?\s*[:.]?\s*([0-9]{1,5})\s*$',
                cpd, flags=re.IGNORECASE)
            if seq_ref:
                metadata['compound_id'] = f"SEQ{seq_ref.group(1)}"
            else:
                seq_ref = re.match(r'^\s*SEQ([0-9]{1,5})\s*$', cpd, flags=re.IGNORECASE)
            if seq_ref:
                metadata['sequence_ref'] = seq_ref.group(1)
                metadata['id_source'] = metadata['id_source'] or 'sequence_label'
        metadata['evidence'] = str(payload.get('EVIDENCE') or payload.get('evidence') or '').strip()
        metadata['confidence'] = str(payload.get('CONFIDENCE') or payload.get('confidence') or 'medium').strip()
        contract_error = str(payload.get('OUTPUT_CONTRACT_ERROR') or payload.get('output_contract_error') or '').strip()
        if not metadata['raw_response']:
            metadata['raw_response'] = str(payload.get('RAW_RESPONSE') or payload.get('raw_response') or '').strip()
        if not metadata['raw_response']:
            metadata['raw_response'] = json.dumps(payload, ensure_ascii=False)
        if contract_error:
            metadata['output_contract_error'] = contract_error
        return metadata

    return metadata


def is_nonfinal_compound_id(value):
    """Return True when an extracted ID is not a target/final compound for downstream SAR."""
    compact_value = parse_compound_id_response(value)
    if not compact_value:
        return False
    return bool(re.match(r'^\s*(intermediate|int\.?|preparation|embodiment)\b', compact_value, flags=re.IGNORECASE))


def is_usable_final_compound_id(value):
    """Return True when an extracted ID is usable as a final target compound ID."""
    compact_value = parse_compound_id_response(value)
    if not compact_value:
        return False
    if compact_value.lower() in {'none', 'null', 'unknown', 'n/a', 'na'}:
        return False
    if is_nonfinal_compound_id(compact_value):
        return False
    return True


def is_nonfinal_visual_role(value):
    role = str(value or '').strip().lower()
    return role in {'reactant', 'intermediate', 'reagent_or_condition'}


def role_filter_should_drop(role, compound_id, strictness):
    """Final-result inclusion policy for recognized complete structures.

    Roles are metadata: every dropped row keeps VISUAL_ROLE/ID_EVIDENCE in
    filtered_structures.csv, so nothing is destroyed by this decision.

    permissive: keep every recognized complete structure regardless of role.
    balanced:   drop explicit reaction positions (reactant / intermediate /
                reagent_or_condition); keep final products, table entries,
                standalone depictions and unknowns.
    strict:     additionally require a usable target-compound ID (or a final-
                product role); drop unidentified or non-target rows.
    """
    mode = str(strictness or '').strip().lower()
    role = str(role or '').strip().lower()
    if mode == 'permissive':
        return False, ''
    nonfinal = is_nonfinal_visual_role(role)
    if mode == 'strict':
        if nonfinal:
            return True, (
                f'Visual model classified this structure role as {role}; strict mode keeps '
                f'target/final-product structures only')
        if not is_usable_final_compound_id(compound_id):
            return True, (
                'Strict mode keeps structures with usable target-compound IDs; '
                'unidentified structures and IDs explicitly labeled as intermediates, '
                'preparations, or embodiments are excluded')
        return False, ''
    # balanced (and any unknown mode): drop explicit reaction positions only
    if nonfinal:
        return True, (
            f'Visual model classified this structure role as {role}; only target, '
            f'final-product, table, and standalone depictions are kept')
    return False, ''


def is_label_only_product_role(id_result):
    """Return True for product decisions grounded only in a nearby label."""
    if not isinstance(id_result, dict):
        return False
    role = str(id_result.get('visual_role') or '').strip().lower()
    source = str(id_result.get('id_source') or '').strip().lower()
    evidence = str(id_result.get('evidence') or '').strip().lower()
    if role not in {'product', 'final_product'} or source != 'local_label':
        return False
    product_context_terms = (
        'title', 'obtained', 'afforded', 'final', 'last arrow', 'peak',
        'enantiomer', 'result', 'product text', 'heading governs',
    )
    return not any(term in evidence for term in product_context_terms)


def looks_like_secondary_local_compound_id(value):
    compact_value = parse_compound_id_response(value)
    if not compact_value:
        return False
    return bool(_SECONDARY_LOCAL_ID_PATTERN.match(compact_value))


def should_review_primary_structure_id(id_result):
    if not STRUCTURE_PRIMARY_ID_REVIEW_ENABLED or not isinstance(id_result, dict):
        return False
    compound_id = str(id_result.get('compound_id') or '').strip()
    if not compound_id or compound_id.lower() == 'none':
        return False
    id_source = str(id_result.get('id_source') or '').strip().lower()
    evidence = str(id_result.get('evidence') or '').strip().lower()
    if looks_like_secondary_local_compound_id(compound_id):
        return True
    if id_source in {'local_label', 'peak_or_enantiomer_label'} and any(
        term in evidence for term in ('peak', 'enant', 'enantiomer', 'isomer', 'stereoisomer')
    ):
        return True
    return False


def review_label_only_structure_role(image_file, initial_result, audit_path=None):
    """Second-pass role check for label-only product/final-product decisions."""
    compound_id = str(initial_result.get('compound_id') or '').strip()
    if not compound_id:
        return initial_result

    base_prompt = build_structure_to_id_prompt()
    review_prompt = build_label_only_structure_role_review_prompt(base_prompt, compound_id)
    try:
        def _parser(response_text):
            payload = parse_visual_structure_id_payload(response_text)
            payload['RAW_RESPONSE'] = response_text or ''
            return payload

        reviewed_payload = run_vision_json_task(
            task_name='structure_to_id',
            image_file=image_file,
            prompt=review_prompt,
            parser=_parser,
            audit_path=audit_path,
            metadata={'scope': 'label_only_role_review', 'compound_id': compound_id},
        )
        reviewed = parse_structure_id_response(reviewed_payload)
    except Exception as e:
        print(f"Warning: second-pass structure role review failed for {image_file}: {e}")
        return initial_result
    if reviewed.get('compound_id'):
        return reviewed
    return initial_result


def verify_structure_id_with_visual_review(image_file, initial_result, audit_path=None):
    """Second-pass visual verifier for Compound ID attachment and completeness."""
    if not STRUCTURE_ID_VERIFIER_ENABLED:
        return initial_result
    if not isinstance(initial_result, dict):
        return initial_result

    compound_id = str(initial_result.get('compound_id') or '').strip()
    if not compound_id or compound_id.lower() == 'none':
        return initial_result

    # ID-chain conditioning (harness roadmap): the verifier exists to catch
    # local-label misattachment — a scheme-anchored read (heading/
    # cross_page_heading/row_label) with high confidence has no local
    # ambiguity to misattach, so a second sampled opinion is a confirmation
    # of the obvious. Skip it and record why.
    id_source = str(initial_result.get('id_source') or '').strip().lower()
    confidence = str(initial_result.get('confidence') or '').strip().lower()
    if (STRUCTURE_ID_VERIFIER_CONDITIONAL
            and confidence == 'high'
            and id_source in STRUCTURE_ID_VERIFIER_SCHEME_SOURCES):
        initial_result['id_verifier_skipped'] = 'scheme_anchored_high_confidence'
        return initial_result

    base_prompt = build_structure_to_id_prompt()
    review_payload = {
        'COMPOUND_ID': compound_id,
        'VISUAL_ROLE': initial_result.get('visual_role', ''),
        'ID_SOURCE': initial_result.get('id_source', ''),
        'EVIDENCE': initial_result.get('evidence', ''),
        'CONFIDENCE': initial_result.get('confidence', ''),
    }
    review_prompt = build_review_structure_id_prompt(base_prompt, review_payload)
    def _parser(response_text):
        payload = parse_visual_structure_id_payload(response_text)
        payload['RAW_RESPONSE'] = response_text or ''
        return payload

    reviewed_payload = run_vision_json_task(
        task_name='structure_to_id',
        image_file=image_file,
        prompt=review_prompt,
        parser=_parser,
        audit_path=audit_path,
        metadata={'scope': 'structure_id_verifier', 'compound_id': compound_id},
    )
    reviewed = parse_structure_id_response(reviewed_payload)
    reviewed_id_text = str(reviewed_payload.get('COMPOUND_ID') or '').strip() if isinstance(reviewed_payload, dict) else ''

    if reviewed.get('compound_id') is not None or reviewed_id_text.lower() == 'none':
        previous_raw = initial_result.get('raw_response', '')
        reviewed['initial_compound_id'] = compound_id
        reviewed['initial_id_evidence'] = initial_result.get('evidence', '')
        reviewed['initial_id_confidence'] = initial_result.get('confidence', '')
        if previous_raw and reviewed.get('raw_response') != previous_raw:
            reviewed['initial_raw_response'] = previous_raw
        return reviewed
    return initial_result


def review_primary_structure_id(image_file, initial_result, audit_path=None):
    """Second-pass review that prefers the primary target ID over local attributes."""
    if not should_review_primary_structure_id(initial_result):
        return initial_result

    base_prompt = build_structure_to_id_prompt()
    review_payload = {
        'COMPOUND_ID': initial_result.get('compound_id', ''),
        'VISUAL_ROLE': initial_result.get('visual_role', ''),
        'ID_SOURCE': initial_result.get('id_source', ''),
        'EVIDENCE': initial_result.get('evidence', ''),
        'CONFIDENCE': initial_result.get('confidence', ''),
    }
    review_prompt = build_review_structure_primary_id_prompt(base_prompt, review_payload)

    def _parser(response_text):
        payload = parse_visual_structure_id_payload(response_text)
        payload['RAW_RESPONSE'] = response_text or ''
        return payload

    try:
        reviewed_payload = run_vision_json_task(
            task_name='structure_to_id',
            image_file=image_file,
            prompt=review_prompt,
            parser=_parser,
            audit_path=audit_path,
            metadata={'scope': 'structure_primary_id_review', 'compound_id': review_payload['COMPOUND_ID']},
        )
        reviewed = parse_structure_id_response(reviewed_payload)
    except Exception as e:
        print(f"Warning: primary structure ID review failed for {image_file}: {e}")
        return initial_result

    if reviewed.get('compound_id') is not None:
        previous_raw = initial_result.get('raw_response', '')
        reviewed['initial_compound_id'] = initial_result.get('initial_compound_id') or initial_result.get('compound_id', '')
        reviewed['initial_id_evidence'] = initial_result.get('initial_id_evidence') or initial_result.get('evidence', '')
        reviewed['initial_id_confidence'] = initial_result.get('initial_id_confidence') or initial_result.get('confidence', '')
        if previous_raw and reviewed.get('raw_response') != previous_raw:
            reviewed['initial_raw_response'] = previous_raw
        return reviewed
    return initial_result


def resolve_structure_id_candidate(
    image_file,
    id_extract_fn=structure_to_id,
    audit_path=None,
):
    try:
        raw_result = id_extract_fn(image_file, audit_path=audit_path, metadata={'scope': 'structure_id_initial'})
    except TypeError:
        raw_result = id_extract_fn(image_file)
    except perception_provider._Deferred:
        raise
    if isinstance(raw_result, str):
        try:
            strict_payload = parse_visual_structure_id_payload(raw_result)
            strict_payload['RAW_RESPONSE'] = raw_result or ''
            raw_result = strict_payload
        except Exception as e:
            raw_result = {
                'COMPOUND_ID': 'None',
                'VISUAL_ROLE': 'unknown',
                'ID_SOURCE': 'none',
                'EVIDENCE': f'invalid structure_to_id contract: {e}',
                'CONFIDENCE': 'low',
                'RAW_RESPONSE': raw_result or '',
                'OUTPUT_CONTRACT_ERROR': str(e),
            }
    id_result = parse_structure_id_response(raw_result)
    if not perception_provider.resampling_enabled():
        return id_result
    if is_label_only_product_role(id_result):
        id_result = review_label_only_structure_role(image_file, id_result, audit_path=audit_path)
    id_result = verify_structure_id_with_visual_review(image_file, id_result, audit_path=audit_path)
    id_result = review_primary_structure_id(image_file, id_result, audit_path=audit_path)
    return id_result


def batch_structure_to_id(image_jobs, batch_size=4, audit_path=None):
    if not image_jobs:
        return []
    workers = min(batch_size, VISION_MODEL_CONCURRENCY, len(image_jobs))
    results = [None] * len(image_jobs)
    resolve = perception_provider.propagate(resolve_structure_id_candidate)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        max_inflight = DEFAULT_STRUCTURE_ID_MAX_INFLIGHT if DEFAULT_STRUCTURE_ID_MAX_INFLIGHT > 0 else workers * 2
        future_to_index = {}
        submit_idx = 0

        while submit_idx < len(image_jobs) and len(future_to_index) < max_inflight:
            future = executor.submit(resolve, audit_path=audit_path, **image_jobs[submit_idx])
            future_to_index[future] = submit_idx
            submit_idx += 1

        while future_to_index:
            done_futures, _ = concurrent.futures.wait(
                future_to_index.keys(),
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done_futures:
                index = future_to_index.pop(future)
                try:
                    cpd_id = future.result(timeout=MODEL_TIMEOUT)
                    results[index] = cpd_id
                except (TimeoutError, perception_provider._Deferred):
                    # A deferred job is asked again by the stage's next pass.
                    results[index] = None
                except Exception as e:
                    print(f"Error processing image job {image_jobs[index]}: {e}")
                    results[index] = None

                if submit_idx < len(image_jobs):
                    next_future = executor.submit(resolve, audit_path=audit_path, **image_jobs[submit_idx])
                    future_to_index[next_future] = submit_idx
                    submit_idx += 1
    return results




# Reaction schemes hold a handful of structures per page; many more boxes
# means tables/markush arrays where a numbered overlay is unreadable.
PAGE_SCHEME_REVIEW_MAX_BOXES = 12

SCHEME_BOX_COLORS = [
    (255, 0, 0), (0, 140, 255), (0, 200, 0),
    (200, 0, 255), (0, 0, 0), (255, 140, 0),
]


def _apply_page_scheme_reviews(pending_jobs, audit_path=None):
    """Collectively assign roles and the record box per page with multiple segments.

    Draws all boxes numbered on the page image and asks the vision model for
    consistent roles plus the record box; rows with a usable ID stay untouched.
    """
    from collections import defaultdict

    by_page = defaultdict(list)
    for job in pending_jobs:
        page_image = job.get('page_image_path')
        box_json = job.get('box_json_path')
        if page_image and box_json and os.path.exists(page_image) and os.path.exists(box_json):
            by_page[(job.get('page_num'), page_image)].append(job)

    multi_pages = {
        k: v for k, v in by_page.items()
        if 2 <= len(v) <= PAGE_SCHEME_REVIEW_MAX_BOXES
    }
    if not multi_pages:
        return

    from utils.llm_utils import review_page_scheme_roles

    for (page_num, page_image), jobs in sorted(multi_pages.items(), key=lambda kv: kv[0][0]):
        try:
            page = cv2.imread(page_image)
            if page is None:
                continue
            numbered = {}
            for order, job in enumerate(sorted(jobs, key=lambda j: j.get('segment_idx') or 0)):
                try:
                    with open(job['box_json_path']) as fh:
                        box = json.load(fh).get('box')
                except (OSError, ValueError):
                    box = None
                if not box or len(box) != 4:
                    continue
                x1, y1, x2, y2 = box
                color = SCHEME_BOX_COLORS[order % len(SCHEME_BOX_COLORS)]
                cv2.rectangle(page, (x1, y1), (x2, y2), color, 4, cv2.LINE_AA)
                cv2.putText(page, str(order), (x1 - 6, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 4, cv2.LINE_AA)
                numbered[str(order)] = job
            if len(numbered) < 2:
                continue
            numbered_path = os.path.join(
                tempfile.gettempdir(), f'scheme_page_{page_num}_{int(time.time() * 1000) % 100000}.png')
            cv2.imwrite(numbered_path, page)
            try:
                review = review_page_scheme_roles(
                    numbered_path,
                    audit_path=audit_path,
                    metadata={'scope': 'page_scheme_roles', 'page': page_num,
                              'box_count': len(numbered)},
                )
            finally:
                try:
                    os.remove(numbered_path)
                except OSError:
                    pass
            boxes = review.get('boxes') or {}
            for order_str, job in numbered.items():
                row = job.get('row') or {}
                verdict = boxes.get(order_str) or {}
                role = str(verdict.get('role') or '').strip()
                if role:
                    row['VISUAL_ROLE'] = role
                    row['ID_EVIDENCE'] = (
                        f"Page scheme review: {str(verdict.get('evidence') or '')[:120]}")
                # Per-box verbatim transcription: an identifier printed with the
                # structure belongs to the row regardless of any page-level
                # record heading, and any other adjacent text is preserved as
                # uninterpreted annotation evidence.
                local_id = str(verdict.get('compound_id') or '').strip()
                if local_id and local_id.lower() != 'none':
                    if not str(row.get('COMPOUND_ID') or '').strip():
                        row['COMPOUND_ID'] = local_id
                        row['ID_SOURCE'] = 'local_label'
                        row['ID_CONFIDENCE'] = str(verdict.get('confidence')
                                                   or review.get('confidence') or 'low')
                        row['ID_EVIDENCE'] = (
                            'Page scheme review: local identifier transcribed next to the box')
                    print(f"Page {page_num} scheme review transcribed local id '{local_id}' for box {order_str}")
                annotation_text = str(verdict.get('annotation_text') or '').strip()
                if annotation_text:
                    existing = str(row.get('ANNOTATION_TEXT') or '').strip()
                    row['ANNOTATION_TEXT'] = (
                        f"{existing}; {annotation_text}" if existing else annotation_text)
            print(f"Page {page_num} scheme review: boxes={sorted(boxes)}")
        except perception_provider._Deferred:
            # This page waits for an answer the stage will collect; the
            # next page goes on asking.
            continue
        except Exception as exc:
            print(f"Warning: page scheme review failed for page {page_num}: {exc}")


def resolve_structure_id_jobs(id_jobs, batch_size=4, audit_path=None):
    """
    使用可变 row 引用流式回填化合物 ID，避免依赖全局 data_idx 累积。
    """
    if not id_jobs:
        return 0

    from utils.measurement_evidence import review_structure_regions

    def evidence():
        # Page roles describe context, not authoritative local ID/value
        # ownership. Each stage reads what the one before wrote into the rows.
        _apply_page_scheme_reviews(id_jobs, audit_path=audit_path)
        review_structure_regions(id_jobs, audit_path=audit_path)

    if perception_provider.resampling_enabled():
        evidence()
        return _resolve_remaining_ids(id_jobs, batch_size, audit_path)
    # Roles and label evidence are settled first, one ask per stage for the
    # whole batch of structures: a structure they name needs no question of
    # its own. What they leave unnamed is asked afterwards.
    count = 0
    with perception_provider.collect_requests() as batch:
        for _ in range(_ID_STAGES * 3):
            evidence()
            if batch.flush():
                continue
            count = _resolve_remaining_ids(id_jobs, batch_size, audit_path)
            if not batch.flush():
                break
    return count


def _resolve_remaining_ids(id_jobs, batch_size, audit_path):
    pending_jobs = []
    for job in id_jobs:
        row = job.get('row') or {}
        existing_id = parse_compound_id_response(row.get('COMPOUND_ID'))
        if existing_id and existing_id.lower() != 'none':
            row['COMPOUND_ID'] = existing_id
            continue
        image_file = job.get('image_file')
        if image_file:
            pending_jobs.append(job)

    if not pending_jobs:
        print("All compound IDs in streamed jobs were already resolved.")
        return 0

    print(f"Processing {len(pending_jobs)} streamed images for compound IDs...")
    chunk_size = max(batch_size, batch_size * 4)
    resolved_count = 0
    for start in range(0, len(pending_jobs), chunk_size):
        end = min(len(pending_jobs), start + chunk_size)
        chunk_jobs = pending_jobs[start:end]
        chunk_image_jobs = [
            {
                'image_file': job['image_file'],
            }
            for job in chunk_jobs
        ]
        id_results = batch_structure_to_id(chunk_image_jobs, batch_size, audit_path=audit_path)
        print(f"Received {len(id_results)} compound ID results from streamed batch chunk {start}:{end}")

        for i, job in enumerate(chunk_jobs):
            row = job.get('row') or {}
            page_num = job.get('page_num')
            segment_idx = job.get('segment_idx')
            image_file = job.get('image_file', 'unknown')
            if i < len(id_results) and id_results[i] is not None:
                id_result = id_results[i] if isinstance(id_results[i], dict) else parse_structure_id_response(id_results[i])
                cpd_id = id_result.get('compound_id')
                row['VISUAL_ROLE'] = id_result.get('visual_role', '')
                row['ID_SOURCE'] = id_result.get('id_source', '')
                row['ID_EVIDENCE'] = id_result.get('evidence', '')
                row['ID_CONFIDENCE'] = id_result.get('confidence', '')
                row['ID_RAW_RESPONSE'] = id_result.get('raw_response', '')
                row['INITIAL_COMPOUND_ID'] = id_result.get('initial_compound_id', '')
                row['INITIAL_ID_EVIDENCE'] = id_result.get('initial_id_evidence', '')
                row['INITIAL_ID_CONFIDENCE'] = id_result.get('initial_id_confidence', '')
                row['INITIAL_ID_RAW_RESPONSE'] = id_result.get('initial_raw_response', '')
                if id_result.get('sequence_ref'):
                    row['SEQUENCE_REF'] = id_result['sequence_ref']
                if cpd_id is not None:
                    row['COMPOUND_ID'] = cpd_id
                    print(f"Assigning compound ID '{cpd_id}' to streamed row (page {page_num}, segment {segment_idx}) from image {image_file}")
                    resolved_count += 1
                else:
                    print(f"Warning: No streamed compound ID for page {page_num}, segment {segment_idx}")
            else:
                print(f"Warning: No streamed compound ID for page {page_num}, segment {segment_idx}")
        gc.collect()
    return resolved_count


def classify_segment_image(
    segment_name,
    idx,
    page_num,
    structure_filter_strictness=DEFAULT_STRUCTURE_FILTER_STRICTNESS,
    audit_path=None,
):
    if not STRUCTURE_FILTER_ENABLED:
        return {
            'structure_type': 'complete_compound',
            'is_complete_compound': True,
            'reason': 'structure_filter_disabled',
            'raw_response': '',
            'border_contact': {'suspicious': False, 'sides': [], 'ratios': {}},
            'strictness': structure_filter_strictness,
        }

    try:
        result = classify_structure_candidate(segment_name, strictness=structure_filter_strictness, audit_path=audit_path)
        structure_type = result.get('structure_type', 'uncertain')
        is_complete_compound = bool(result.get('is_complete_compound'))

        print(
            f"Segment {idx} on page {page_num} classified as {structure_type} "
            f"(complete={is_complete_compound})"
        )
        return result
    except PerceptionPromptNeeded:
        raise
    except Exception as e:
        print(f"Error classifying segment {idx} on page {page_num}: {e}")
        return {
            'structure_type': 'uncertain',
            'is_complete_compound': False,
            'reason': f'classification_error: {e}',
            'raw_response': '',
            'border_contact': {'suspicious': False, 'sides': [], 'ratios': {}},
            'strictness': structure_filter_strictness,
        }


def _box_gate_short_circuit(segment_file, page_num, idx, structure_type='', audit_path=None):
    """Phase-0 efficiency: skip the VLM box gate for high-trust segments.

    The VLM gate exists to compensate for unreliable detector boxes (partial
    crops, aggregates, multi-structure boxes). When the segment is far from
    the crop borders (no clipping => complete by construction) and a detector
    score at/above the trust threshold is on record, the call is pure latency.
    Returns (short_circuited: bool, review: dict | None).
    """
    import json as _json
    try:
        import constants as _constants
    except ImportError:
        _constants = None

    if not bool(getattr(_constants, 'STRUCTURE_BOX_GATE_CONFIDENCE_SHORT_CIRCUIT', False)):
        return False, None
    # grayscale rollout: complete-compound domain only (constants.py)
    domains = getattr(_constants, 'STRUCTURE_BOX_GATE_SHORT_CIRCUIT_DOMAINS',
                      ("complete_compound", "complete"))
    if structure_type not in domains:
        return False, None
    # measured coverage of true structure masks on real patent pages is
    # 0.15-0.30 (m2s corpus); 0.12 keeps only well-covered boxes through
    # while border-ink check excludes clipped ones
    threshold = float(getattr(_constants, 'STRUCTURE_BOX_GATE_TRUST_SCORE', 0.12) or 0.12)
    margin = int(getattr(_constants, 'STRUCTURE_BOX_GATE_BORDER_MARGIN_PX', 4) or 4)
    try:
        import cv2 as _cv2
        image = _cv2.imread(str(segment_file))
        if image is None:
            return False, None
        height, width = image.shape[:2]
        # border contact check: non-white ink within the margin band means the
        # structure may be clipped by the crop -> keep the VLM gate
        gray = _cv2.cvtColor(image, _cv2.COLOR_BGR2GRAY)
        band = max(1, margin)
        band_pixels = max(1, 2 * band * (gray.shape[0] + gray.shape[1]))
        dark = int((gray[:band, :] < 235).sum() + (gray[-band:, :] < 235).sum()
                   + (gray[:, :band] < 235).sum() + (gray[:, -band:] < 235).sum())
        # crops are mask-bbox + 2px margin, so a few anti-aliased border
        # pixels are normal; >3% dark band pixels means real clipping
        if dark / band_pixels > 0.03:
            return False, None
        # detector proxy record: the existing highlight bbox json carries
        # detector_score (mask coverage) when the segment came from the detector
        box_path = _FsPath(segment_file).with_name(
            _FsPath(segment_file).stem.replace('segment_', 'highlight_', 1) + '.json')
        if not box_path.exists():
            return False, None
        score = float(_json.loads(box_path.read_text()).get('detector_score') or 0.0)
    except Exception:
        return False, None
    if score < threshold:
        return False, None
    review = {
        'box_status': 'complete_single_structure',
        'is_single_structure': True,
        'is_complete_box': True,
        'confidence': 'high',
        'evidence': f'short-circuit: detector score {score:.3f} >= {threshold}, no border ink',
        'short_circuited': True,
    }
    try:
        import time as _time
        entry = {
            'task_name': 'review_structure_box_completeness',
            'channel': 'vision',
            'ok': True,
            'attempts': 0,
            'elapsed_ms': 0,
            'short_circuited': True,
            'detector_score': score,
            'page': page_num,
            'segment_idx': idx,
            'ts': _time.strftime('%Y-%m-%dT%H:%M:%S'),
        }
        if audit_path:
            with open(audit_path, 'a', encoding='utf-8') as _fh:
                _fh.write(json.dumps(entry, ensure_ascii=False) + chr(10))
    except Exception as exc:
        print(f"Warning: box-gate audit entry write failed: {exc}")
    return True, review


def review_segment_box_before_molnextr(image_file, segment_file, idx, page_num, candidate_source='detector', audit_path=None, structure_type=''):
    short_circuited, review = _box_gate_short_circuit(segment_file, page_num, idx, structure_type, audit_path)
    if short_circuited:
        return True, review
    review = review_structure_box_completeness(
        image_file,
        {
            'page': page_num,
            'segment_idx': idx,
            'segment_file': segment_file,
            'image_file': image_file,
            'candidate_source': candidate_source,
        },
        audit_path=audit_path,
        metadata={'scope': 'molnextr_box_gate', 'page': page_num, 'segment_idx': idx},
    )
    if review.get('error_type') == ModelCapacityError.error_type:
        raise ModelCapacityError(review.get('output_contract_error') or 'Structure box review exceeded model capacity')
    allowed = (
        review.get('box_status') == 'complete_single_structure'
        and bool(review.get('is_single_structure'))
        and bool(review.get('is_complete_box'))
        and str(review.get('confidence') or '').strip().lower() in {'high', 'medium'}
    )
    return allowed, review


def process_segment(
    recognizer,
    idx,
    i,
    segmented_dir,
    output_name,
    segment_name=None,
    id_image_name=None,
    candidate_source='detector',
    structure_filter_strictness=DEFAULT_STRUCTURE_FILTER_STRICTNESS,
    audit_path=None,
    page_image=None,
    segment_bbox=None,
    ledger=None,
):
    try:
        segment_name = segment_name or os.path.join(segmented_dir, f'segment_{i}_{idx}.png')
        candidate_source = str(candidate_source or '').strip() or 'detector'
        unit_id = None
        if ledger is not None:
            unit_id = ledger.open_unit(i, idx, segment_bbox, segment_name)

        if id_image_name and os.path.exists(output_name):
            try:
                shutil.copyfile(output_name, id_image_name)
            except Exception as e:
                print(f"Warning: Failed to save ID highlight image {id_image_name}: {e}")

        if not os.path.exists(segment_name):
            return None

        classification = classify_segment_image(
            segment_name,
            idx,
            i,
            structure_filter_strictness=structure_filter_strictness,
            audit_path=audit_path,
        )
        if classification.get('ERROR_TYPE') == ModelCapacityError.error_type:
            raise ModelCapacityError(classification.get('reason') or 'Structure classification exceeded model capacity')
        structure_type = classification.get('structure_type') or 'uncertain'
        is_complete_compound = bool(classification.get('is_complete_compound'))
        structure_filter_reason = classification.get('reason', '')
        if unit_id and ledger is not None:
            ledger.transition(unit_id, 'classified',
                              detail=structure_type, visual_role='', strictness=structure_filter_strictness)
        structure_filter_raw_response = classification.get('raw_response', '')
        border_contact = classification.get('border_contact') or {}
        structure_filter_strictness = classification.get('strictness', structure_filter_strictness)
        border_contact_sides = ','.join(border_contact.get('sides', [])) if isinstance(border_contact, dict) else ''
        if not markush_assembly_enabled() and (not is_complete_compound or structure_type in {'markush', 'fragment', 'text_substituent'}):
            print(f'Skipping non-complete segment {idx} on page {i}: {structure_type}')
            # Every dropped segment must leave a row: noise/uncertain/'' used to
            # vanish here without a trace (not even the filtered CSV), which made
            # pages look empty instead of filtered.
            return {
                'PAGE_NUM': i,
                'SMILES': '',
                'IMAGE_FILE': output_name,
                'SEGMENT_FILE': segment_name,
                'STRUCTURE_TYPE': structure_type or 'uncertain',
                'IS_COMPLETE_COMPOUND': False,
                'STRUCTURE_FILTER_REASON': (
                    f"{structure_filter_reason}; segment classified as "
                    f"{structure_type or 'uncertain'} and markush/fragment assembly is disabled"
                    if structure_filter_reason else
                    f"segment classified as {structure_type or 'uncertain'} and "
                    f"markush/fragment assembly is disabled"
                ),
                'STRUCTURE_FILTER_RAW_RESPONSE': structure_filter_raw_response,
                'STRUCTURE_FILTER_BORDER_SIDES': border_contact_sides,
                'STRUCTURE_FILTER_STRICTNESS': structure_filter_strictness,
                'FILTERED_OUT': True,
                'CANDIDATE_SOURCE': candidate_source,
                'BOX_REVIEW_STATUS': '',
                'BOX_REVIEW_CONFIDENCE': '',
                'BOX_REVIEW_EVIDENCE': '',
                'BOX_REVIEW_RAW_RESPONSE': '',
            }
        if not is_complete_compound:
            fragment_smiles = ''
            fragment_molblock = ''
            fragment_molnextr_meta = {}
            if structure_type in {'markush', 'fragment'}:
                box_allowed, box_review = review_segment_box_before_molnextr(
                    output_name,
                    segment_name,
                    idx,
                    i,
                    structure_type=structure_type,
                    candidate_source=candidate_source,
                    audit_path=audit_path,
                )
                if not box_allowed:
                    reason = (
                        f"MolNexTR box gate rejected candidate: {box_review.get('box_status')}; "
                        f"{box_review.get('evidence')}"
                    )
                    print(f"Skipping segment {idx} on page {i} before MolNexTR because {reason}")
                    return {
                        'PAGE_NUM': i,
                        'SMILES': '',
                        'IMAGE_FILE': output_name,
                        'SEGMENT_FILE': segment_name,
                        'STRUCTURE_TYPE': structure_type,
                        'IS_COMPLETE_COMPOUND': False,
                        'STRUCTURE_FILTER_REASON': (
                            f"{structure_filter_reason}; {reason}" if structure_filter_reason else reason
                        ),
                        'STRUCTURE_FILTER_RAW_RESPONSE': structure_filter_raw_response,
                        'STRUCTURE_FILTER_BORDER_SIDES': border_contact_sides,
                        'STRUCTURE_FILTER_STRICTNESS': structure_filter_strictness,
                        'FILTERED_OUT': True,
                        'CANDIDATE_SOURCE': candidate_source,
                        'BOX_REVIEW_STATUS': box_review.get('box_status', ''),
                        'BOX_REVIEW_CONFIDENCE': box_review.get('confidence', ''),
                        'BOX_REVIEW_EVIDENCE': box_review.get('evidence', ''),
                        'BOX_REVIEW_RAW_RESPONSE': box_review.get('raw_response', ''),
                    }
                with predict_lock_guard():
                    try:
                        prediction = recognizer.predict_segment_files(
                            [segment_name],
                            batch_size=1,
                            return_confidence=True,
                            expected_structure_types=[structure_type],
                        )[0]
                        fragment_molnextr_meta = _molnextr_metadata_fields(prediction)
                    except Exception as e:
                        print(f"Warning: fragment recognition failed for segment {idx} on page {i}: {e}")
                        prediction = None
                    # Wavy-bond substituent crops truncate easily: a few
                    # pixels of detector variance leaves MolNexTR nothing
                    # to decode, and the assembly pool loses the fragment
                    # A rejected fragment cannot be re-decoded, so the
                    # padded re-crop from the page per empty decode; fully
                    # isolated so a retry problem can never break the
                    # primary recognition result.
                    if (prediction is not None
                            and structure_type in ('fragment', 'markush')
                            and not str(prediction.smiles or '').strip()):
                        try:
                            padded_path = padded_segment_retry_crop(
                                page_image, segment_bbox, i, idx, segmented_dir)
                            if padded_path:
                                # Runs inside the predict_lock scope already
                                # held above — the lock is a non-reentrant
                                # threading.Lock, re-acquiring would deadlock
                                # the worker and page out on the 240s timeout.
                                retry_prediction = recognizer.predict_segment_files(
                                    [padded_path],
                                    batch_size=1,
                                    return_confidence=True,
                                    expected_structure_types=[structure_type],
                                )[0]
                                if str(retry_prediction.smiles or '').strip():
                                    prediction = retry_prediction
                                    structure_filter_reason = (
                                        f"{structure_filter_reason}; padded_crop_retry_recovered"
                                        if structure_filter_reason else 'padded_crop_retry_recovered'
                                    )
                        except Exception as retry_error:
                            print(f"Warning: padded-crop retry failed for segment {idx} on page {i}: {retry_error}")
                    if prediction is not None:
                        quality_reason = _molnextr_issue_reason(prediction)
                        if quality_reason:
                            structure_filter_reason = (
                                f"{structure_filter_reason}; {quality_reason}"
                                if structure_filter_reason else quality_reason
                            )
                        if (not _molnextr_has_fatal_quality_issue(prediction)
                                and str(prediction.smiles or '').strip()):
                            fragment_smiles = prediction.smiles
                            fragment_molblock = prediction.molblock
                            # routing harness: image-level markush vs
                            _route_decision = None
                            if os.environ.get('STRUCTURE_ROUTE_HARNESS', '1') != '0':
                                try:
                                    from utils.structure_router import judge as _route_judge
                                    _route_decision = _route_judge(
                                        structure_type, str(prediction.smiles or ''),
                                        segment_name,
                                        drawn_largest_ring=classification.get('largest_ring'))
                                except Exception as _route_exc:
                                    print(f"Warning: structure router failed on segment {idx}/{i}: {_route_exc}")
                            if _route_decision is not None:
                                fragment_molnextr_meta = dict(fragment_molnextr_meta or {})
                                fragment_molnextr_meta['ROUTER_KIND'] = _route_decision.kind
                                fragment_molnextr_meta['ROUTER_BACKEND'] = _route_decision.backend
                                fragment_molnextr_meta['ROUTER_REASON'] = _route_decision.reason
                            if (structure_type == 'markush'
                                    and glyph_backend_available()
                                    and (_route_decision is None
                                         or _route_decision.backend == 'glyph')):
                                try:
                                    from utils.markush_glyph_service import (
                                        markush_glyph_service,
                                        numbered_mol_from_cxsmiles,
                                    )
                                    from rdkit import Chem as _Chem
                                    _glyph = markush_glyph_service().predict(segment_name)
                                    if _glyph.get('ok') and _glyph.get('cxsmiles'):
                                        _mol = numbered_mol_from_cxsmiles(_glyph['cxsmiles'])
                                        if _mol is not None:
                                            fragment_smiles = _Chem.MolToSmiles(_mol)
                                            from rdkit.Chem import rdDepictor as _rd
                                            _rd.SetPreferCoordGen(True)
                                            _rd.Compute2DCoords(_mol)
                                            fragment_molblock = _Chem.MolToMolBlock(_mol)
                                            fragment_molnextr_meta = dict(fragment_molnextr_meta or {})
                                            fragment_molnextr_meta['markushglyph_backend'] = True
                                except Exception as _glyph_exc:
                                    print(f"Warning: MarkushGlyph backend failed on segment {idx}/{i}: {_glyph_exc}")
                        elif (STRUCTURE_TTA_SECOND_PASS_ENABLED
                              and page_image is not None
                              and segment_bbox is not None
                              and structure_type in ('fragment', 'markush')):
                            # conditional TTA second pass (measured
                            # +7 exact / 0 losses on 835 failing rows).
                            try:
                                tta_smiles = _tta_second_pass_smiles(
                                    recognizer, page_image, segment_bbox,
                                    structure_type)
                                if tta_smiles:
                                    fragment_smiles = tta_smiles
                                    fragment_molblock = ''
                                    structure_filter_reason = (
                                        f"{structure_filter_reason}; tta_second_pass_recovered"
                                        if structure_filter_reason else 'tta_second_pass_recovered')
                            except Exception as tta_error:
                                print(f"Warning: TTA second pass failed for segment {idx} on page {i}: {tta_error}")
                        elif structure_type == 'markush' and prediction is not None and prediction.smiles:
                            fragment_smiles = prediction.smiles
                            fragment_molblock = prediction.molblock
                        elif (structure_type == 'fragment'
                              and 'missing_expected_fragment_attachment_evidence'
                              in str(quality_reason)
                              and prediction.smiles):
                            # This issue means the decode is chemically valid but carries no
                            # dummy atom. Keep the molblock; the attachment
                            # gates downstream (_enforce_molnextr_attachment_
                            # atom_evidence, fragment_attachment_atom_missing)
                            # remain fail-closed on the missing dummy.
                            fragment_smiles = prediction.smiles
                            fragment_molblock = prediction.molblock
                        print(
                            f"Structure fragment recognition finished segment {idx} on page {i} in "
                            f"{prediction.elapsed_seconds:.2f}s"
                        )
            print(f"Skipping segment {idx} on page {i} because it is classified as {structure_type}")
            row_data = {
                'PAGE_NUM': i,
                'SMILES': fragment_smiles,
                'IMAGE_FILE': output_name,
                'SEGMENT_FILE': segment_name,
                'STRUCTURE_TYPE': structure_type,
                'IS_COMPLETE_COMPOUND': False,
                'STRUCTURE_FILTER_REASON': structure_filter_reason,
                'STRUCTURE_FILTER_RAW_RESPONSE': structure_filter_raw_response,
                'STRUCTURE_FILTER_BORDER_SIDES': border_contact_sides,
                'STRUCTURE_FILTER_STRICTNESS': structure_filter_strictness,
                'FILTERED_OUT': True,
            }
            if structure_type in {'markush', 'fragment'}:
                row_data.update({
                    'BOX_REVIEW_STATUS': box_review.get('box_status', ''),
                    'BOX_REVIEW_CONFIDENCE': box_review.get('confidence', ''),
                    'BOX_REVIEW_EVIDENCE': box_review.get('evidence', ''),
                    'BOX_REVIEW_RAW_RESPONSE': box_review.get('raw_response', ''),
                })
            if fragment_molblock:
                row_data['MOLBLOCK'] = fragment_molblock
                row_data['MOLNEXTR_RAW_MOLBLOCK'] = fragment_molblock
            if fragment_smiles:
                row_data['FRAGMENT_SMILES'] = fragment_smiles
            if fragment_molnextr_meta:
                row_data.update(fragment_molnextr_meta)
            return row_data

        smiles = ''
        molblock = ''
        prediction = None
        molnextr_meta = {}
        box_allowed, box_review = review_segment_box_before_molnextr(
            output_name,
            segment_name,
            idx,
            i,
            structure_type=structure_type,
            candidate_source=candidate_source,
            audit_path=audit_path,
        )
        gate_status = str(box_review.get('box_status') or '')
        if (not box_allowed and gate_status == 'uncertain'
                and structure_filter_strictness in ('balanced', 'permissive')):
            # "Cannot judge" is not "not a structure": grossly wrong boxes are
            # already caught as non_structure. In non-strict modes let the
            # recognition run; role and quality filters still apply downstream.
            box_allowed = True
            structure_filter_reason = (
                f"{structure_filter_reason}; box gate uncertain - allowed in "
                f"{structure_filter_strictness} mode" if structure_filter_reason
                else f"box gate uncertain - allowed in {structure_filter_strictness} mode")
        padded_gate_retry_used = False
        if (not box_allowed
                and gate_status == 'partial_or_truncated'
                and page_image is not None and segment_bbox is not None):
            # The detector box itself may sit a few pixels too tight; the gate
            # sees the clipped bond that a padded re-crop would reveal. Retry
            # recognition once from the padded crop before dropping the row.
            try:
                padded_path = padded_segment_retry_crop(
                    page_image, segment_bbox, i, idx, segmented_dir)
                if padded_path:
                    with predict_lock_guard():
                        expected_type = structure_type if structure_type in {'complete_compound', 'markush', 'fragment'} else None
                        retry_prediction = recognizer.predict_segment_files(
                            [padded_path],
                            batch_size=1,
                            return_confidence=True,
                            expected_structure_types=[expected_type],
                        )[0]
                    if (retry_prediction is not None
                            and str(retry_prediction.smiles or '').strip()
                            and not _molnextr_has_fatal_quality_issue(retry_prediction)):
                        recognition_segment_name = padded_path
                        padded_gate_retry_used = True
                        if unit_id and ledger is not None:
                            ledger.note_correction(unit_id, 'padded_crop_retry', 'recovered',
                                                   detail='gate partial_or_truncated')
                        structure_filter_reason = (
                            f"{structure_filter_reason}; padded_crop_gate_retry_recovered"
                            if structure_filter_reason else 'padded_crop_gate_retry_recovered'
                        )
                        box_allowed = True
            except Exception as retry_error:
                print(f"Warning: padded gate retry failed for segment {idx} on page {i}: {retry_error}")
        if not box_allowed:
            reason = (
                f"MolNexTR box gate rejected candidate: {box_review.get('box_status')}; "
                f"{box_review.get('evidence')}"
            )
            print(f"Skipping complete segment {idx} on page {i} before MolNexTR because {reason}")
            return {
                'PAGE_NUM': i,
                'SMILES': '',
                'IMAGE_FILE': output_name,
                'SEGMENT_FILE': segment_name,
                'STRUCTURE_TYPE': structure_type,
                'IS_COMPLETE_COMPOUND': False,
                'STRUCTURE_FILTER_REASON': (
                    f"{structure_filter_reason}; {reason}" if structure_filter_reason else reason
                ),
                'STRUCTURE_FILTER_RAW_RESPONSE': structure_filter_raw_response,
                'STRUCTURE_FILTER_BORDER_SIDES': border_contact_sides,
                'STRUCTURE_FILTER_STRICTNESS': structure_filter_strictness,
                'FILTERED_OUT': True,
                'CANDIDATE_SOURCE': candidate_source,
                'BOX_REVIEW_STATUS': box_review.get('box_status', ''),
                'BOX_REVIEW_CONFIDENCE': box_review.get('confidence', ''),
                'BOX_REVIEW_EVIDENCE': box_review.get('evidence', ''),
                'BOX_REVIEW_RAW_RESPONSE': box_review.get('raw_response', ''),
            }
        with predict_lock_guard():
            try:
                expected_type = structure_type if structure_type in {'complete_compound', 'markush', 'fragment'} else None
                prediction = recognizer.predict_segment_files(
                    [recognition_segment_name if padded_gate_retry_used else segment_name],
                    batch_size=1,
                    return_confidence=True,
                    expected_structure_types=[expected_type],
                )[0]
                molnextr_meta = _molnextr_metadata_fields(prediction)
                quality_reason = _molnextr_issue_reason(prediction)
                if quality_reason:
                    structure_filter_reason = (
                        f"{structure_filter_reason}; {quality_reason}"
                        if structure_filter_reason else quality_reason
                    )
                if _molnextr_has_fatal_quality_issue(prediction):
                    # conditional TTA second pass on fatal decodes.
                    tta_smiles = ''
                    if (STRUCTURE_TTA_SECOND_PASS_ENABLED
                            and page_image is not None and segment_bbox is not None):
                        try:
                            tta_smiles = _tta_second_pass_smiles(
                                recognizer, page_image, segment_bbox,
                                structure_type)
                        except Exception as tta_error:
                            print(f"Warning: TTA second pass failed for segment {idx} on page {i}: {tta_error}")
                    if tta_smiles:
                        smiles = tta_smiles
                        molblock = ''
                        structure_filter_reason = (
                            f"{structure_filter_reason}; tta_second_pass_recovered"
                            if structure_filter_reason else 'tta_second_pass_recovered')
                    else:
                        smiles = ''
                        molblock = ''
                else:
                    smiles = prediction.smiles
                    molblock = prediction.molblock
                if unit_id and ledger is not None:
                    if smiles:
                        ledger.transition(unit_id, 'recognized', smiles=smiles)
                    else:
                        ledger.transition(unit_id, 'recognized',
                                          detail='fatal decode; recovery attempted')
                print(
                    f"Structure recognition finished segment {idx} on page {i} in "
                    f"{prediction.elapsed_seconds:.2f}s"
                )
            except Exception as e:
                print(f"Error processing segment {idx} on page {i}: {e}")
                smiles = ''
                molblock = ''

        # routing harness — MolSight escalation on the complete branch.
        # The router judges the keeper decode: empty decode (pure recovery
        # where today the row would be dropped) or an amide-heavy ring-broken
        # decode (broken macrocycle signature: gramicidin S / cyclosporine)
        # escalate to MolSight. A swap onto a healthy decode additionally
        # requires the arbitration guard (valid + big ring + composition
        # sanity). Everything is fail-open to the keeper row.
        if os.environ.get('STRUCTURE_ROUTE_HARNESS', '1') != '0':
            _route_decision = None
            try:
                from utils.structure_router import (
                    judge as _route_judge,
                    arbitrate as _arbitrate,
                    ROUTE_MOLSIGHT as _ROUTE_MOLSIGHT,
                )
                _route_decision = _route_judge(
                    structure_type, smiles, segment_name,
                    drawn_largest_ring=classification.get('largest_ring'))
                if molnextr_meta or _route_decision is not None:
                    molnextr_meta = dict(molnextr_meta or {})
                    molnextr_meta['ROUTER_KIND'] = _route_decision.kind
                    molnextr_meta['ROUTER_BACKEND'] = _route_decision.backend
                    molnextr_meta['ROUTER_REASON'] = _route_decision.reason
                if _route_decision.backend == _ROUTE_MOLSIGHT:
                    from utils.molsight_service import molsight_service as _molsight_service
                    _ms = _molsight_service().predict(segment_name)
                    _ms_smiles = str(_ms.get('smiles') or '').strip() if _ms.get('ok') else ''
                    if _ms_smiles:
                        # model-native arbitration: the candidate is
                        # accepted only on a judge 'yes' verdict — whether the
                        # keeper decode was empty or ring-broken.
                        _take = _arbitrate(smiles, _ms_smiles, segment_name)
                        if _take:
                            # SMILES correctness is the contract; no 2D
                            # re-depiction is generated for the swap.
                            # A graph correction must not discard a usable
                            # image-derived pose when an exact/common-core map exists.
                            from rdkit import Chem
                            from utils.pose_refinement import transfer_source_pose
                            from utils.pose_preserving_render import mol_from_molblock_tolerant
                            _source_pose = mol_from_molblock_tolerant(molblock or str(getattr(prediction, 'molblock', '') or ''))
                            _aligned = transfer_source_pose(_ms_smiles, _source_pose)
                            smiles = _ms_smiles
                            molblock = Chem.MolToMolBlock(_aligned) if _aligned is not None else ''
                            molnextr_meta['STRUCTURE_POSE_SOURCE'] = _aligned.GetProp('_BCIPoseSource') if _aligned is not None else 'source_coordinates_unavailable'
                            molnextr_meta.update({'STRUCTURE_MODEL': 'molsight', 'STRUCTURE_MODEL_BRANCH': str(_ms.get('branch') or ''),
                                'STRUCTURE_MODEL_POLICY': str(_ms.get('policy') or ''), 'STRUCTURE_MODEL_SHA256': str(_ms.get('model_sha256') or ''),
                                'STRUCTURE_MODEL_ARTIFACT': str(_ms.get('artifact') or ''), 'STRUCTURE_VISUAL_REVIEW': 'accepted',
                                'STRUCTURE_IMAGE_DECODED': True, 'STRUCTURE_IMAGE_VERIFIED': False})
                            structure_filter_reason = (
                                f"{structure_filter_reason}; molsight_route_{_route_decision.reason}"
                                if structure_filter_reason
                                else f"molsight_route_{_route_decision.reason}"
                            )
                            print(
                                f"MolSight route replaced decode for segment {idx} on page {i} "
                                f"({ _route_decision.reason })"
                            )
                        else:
                            print(
                                f"MolSight route arbitration kept keeper decode for segment {idx} "
                                f"on page {i} ({ _route_decision.reason })"
                            )
            except Exception as _route_exc:
                print(f"Warning: MolSight route failed on segment {idx}/{i}: {_route_exc}")

        if smiles and structure_type != 'markush' and _smiles_has_attachment_dummy(smiles):
            if not markush_assembly_enabled():
                return None
            structure_type = 'markush'
            is_complete_compound = False
            if structure_filter_reason:
                structure_filter_reason = f"{structure_filter_reason}; reclassified as markush (dummy attachment atom in decoded SMILES)"
            else:
                structure_filter_reason = 'reclassified as markush (dummy attachment atom in decoded SMILES)'

        row_data = {
            'PAGE_NUM': i,
            'SMILES': smiles,
            'IMAGE_FILE': output_name,
            'SEGMENT_FILE': segment_name,
            'STRUCTURE_TYPE': structure_type,
            'IS_COMPLETE_COMPOUND': is_complete_compound,
            'STRUCTURE_FILTER_REASON': structure_filter_reason,
            'STRUCTURE_FILTER_RAW_RESPONSE': structure_filter_raw_response,
            'STRUCTURE_FILTER_BORDER_SIDES': border_contact_sides,
            'STRUCTURE_FILTER_STRICTNESS': structure_filter_strictness,
            'FILTERED_OUT': not is_complete_compound,
            'BOX_REVIEW_STATUS': box_review.get('box_status', ''),
            'BOX_REVIEW_CONFIDENCE': box_review.get('confidence', ''),
            'BOX_REVIEW_EVIDENCE': box_review.get('evidence', ''),
            'BOX_REVIEW_RAW_RESPONSE': box_review.get('raw_response', ''),
        }
        if molnextr_meta:
            row_data.update(molnextr_meta)
        if molblock:
            row_data['MOLBLOCK'] = molblock
            row_data['MOLNEXTR_RAW_MOLBLOCK'] = molblock
        return row_data
    except (ModelCapacityError, PerceptionPromptNeeded, perception_provider._Deferred):
        raise
    except Exception as e:
        print(f"Error processing segment {idx} on page {i}: {e}")
        return None
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def process_page(
    recognizer,
    i,
    scanned_page_file_path,
    segmented_dir,
    images_dir,
    progress_callback=None,
    total_pages=None,
    page_idx=None,
    structure_filter_strictness=DEFAULT_STRUCTURE_FILTER_STRICTNESS,
    audit_path=None,
    timeout_page_log=None,
    ledger=None,
):
    result_container = [None]
    exception_container = [None]
    
    def run_process_page():
        page = None
        masks = None
        segments = None
        bboxes = None
        detected_structures = None
        try:
            perception_provider.reset_wait_clock()
            if progress_callback and page_idx is not None and total_pages is not None:
                progress_callback(page_idx + 1, total_pages, f"Processing page {i}")

            page = cv2.imread(scanned_page_file_path)
            if page is None:
                print(f"Warning: Could not read image for page {i}")
                if isinstance(timeout_page_log, dict):
                    timeout_page_log[page_idx if page_idx is not None else i] = {
                        'page': i, 'error_type': 'image_read_failed'}
                result_container[0] = ([], [], [], [])
                return

            detected_structures = recognizer.detect_segments(page)
            segments = [item.image for item in detected_structures.structures]
            bboxes = [item.bbox for item in detected_structures.structures]
            masks = detected_structures.masks
            segment_sources = ['detector'] * len(segments)

            segment_jobs = []

            for idx, segment in enumerate(segments):
                segment = normalize_segment_array(segment)
                if segment is None:
                    continue
                output_name = os.path.join(segmented_dir, f'highlight_{i}_{idx}.png')
                id_image_name = os.path.join(segmented_dir, f'id_highlight_{i}_{idx}.png')
                segment_name = os.path.join(segmented_dir, f'segment_{i}_{idx}.png')
                box_coords_path = os.path.join(segmented_dir, f'highlight_{i}_{idx}.json')
                try:
                    cv2.imwrite(segment_name, segment)
                    candidate_source = segment_sources[idx] if idx < len(segment_sources) else 'detector'
                    if masks is not None and candidate_source == 'detector':
                        save_box_image(bboxes, masks, idx, page, output_name)
                    else:
                        x1, y1, x2, y2 = bbox_yxyx_to_xyxy(bboxes[idx])
                        page_copy = page.copy()
                        cv2.rectangle(page_copy, (x1, y1), (x2, y2), (0, 0, 255), 3, cv2.LINE_AA)
                        cv2.imwrite(output_name, page_copy)

                    # built-in ints: numpy types are not JSON-serializable
                    with open(box_coords_path, 'w') as f_json:
                        import json
                        bbox_coords = np.asarray(bboxes[idx]).astype(int).tolist()
                        bbox_payload = {
                            "box": bbox_coords,
                            "page_width": int(page.shape[1]),
                            "page_height": int(page.shape[0]),
                        }
                        # Detector confidence for the box-gate short circuit:
                        # the real detector score when the fusion (YOLO) path
                        # carried it; mask coverage as the legacy proxy.
                        detected_items = getattr(detected_structures, 'structures', None)
                        if detected_items is not None and idx < len(detected_items):
                            real_score = float(getattr(
                                detected_items[idx], "score", 0.0) or 0.0)
                            if real_score > 0.0:
                                bbox_payload["detector_score"] = round(real_score, 4)
                        if "detector_score" not in bbox_payload and masks is not None \
                                and candidate_source == 'detector' and idx < masks.shape[2]:
                            m = masks[:, :, idx]
                            y0, x0, y1, x1 = [int(v) for v in bbox_coords]
                            area = max(1, (y1 - y0) * (x1 - x0))
                            bbox_payload["detector_score"] = round(
                                float(m[y0:y1, x0:x1].sum()) / area, 4)
                        json.dump(bbox_payload, f_json)

                except Exception as e:
                    print(f"Warning: Failed to save boxed image or coords for segment {idx} on page {i}: {e}")

                segment_jobs.append({
                    'idx': idx,
                    'segment_name': segment_name,
                    'output_name': output_name,
                    'id_image_name': id_image_name,
                    'box_coords_path': box_coords_path,
                    'candidate_source': segment_sources[idx] if idx < len(segment_sources) else 'detector',
                    'page_image': page,
                    'segment_bbox': bboxes[idx] if bboxes is not None and idx < len(bboxes) else None,
                })
                segments[idx] = None

            try:
                del page, masks, segments, bboxes, detected_structures
                page = None
                masks = None
                segments = None
                bboxes = None
                detected_structures = None
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            def _run_one_segment(job):
                return process_segment(
                    recognizer,
                    job['idx'],
                    i,
                    segmented_dir,
                    job['output_name'],
                    segment_name=job['segment_name'],
                    id_image_name=job.get('id_image_name'),
                    candidate_source=job.get('candidate_source') or 'detector',
                    structure_filter_strictness=structure_filter_strictness,
                    audit_path=audit_path,
                    page_image=job.get('page_image'),
                    segment_bbox=job.get('segment_bbox'),
                )

            def run_segment_jobs():
                page_data_list = []
                filtered_page_data_list = []
                image_files = []
                segment_info = []
                for job in segment_jobs:
                    try:
                        row_data = _run_one_segment(job)
                    except perception_provider._Deferred:
                        # This structure waits for an answer the page will
                        # collect; the next structure goes on asking.
                        continue
                    except PerceptionPromptNeeded:
                        # The run stops here and is redone once the answers
                        # land; this page is not a failure to record.
                        raise
                    except ModelCapacityError as error:
                        if not isinstance(timeout_page_log, dict):
                            raise
                        timeout_page_log[page_idx if page_idx is not None else i] = {
                            'page': i, 'error_type': error.error_type, 'error': str(error), 'segment': job['idx'],
                        }
                        break
                    if row_data:
                        row_data['BOX_COORDS_FILE'] = job['box_coords_path']
                        row_data['PAGE_IMAGE_FILE'] = scanned_page_file_path
                        row_data['CANDIDATE_SOURCE'] = job.get('candidate_source') or 'detector'
                        if row_data.get('FILTERED_OUT'):
                            if (
                                row_data.get('STRUCTURE_TYPE') in {'markush', 'fragment'}
                                and (
                                    row_data.get('SMILES')
                                    or row_data.get('STRUCTURE_TYPE') == 'markush'
                                )
                                and not _molnextr_has_fatal_quality_issue_from_dict(row_data)
                            ):
                                row_data['FILTERED_OUT'] = False
                                page_data_list.append(row_data)
                                id_image_file = job.get('id_image_name') or ''
                                image_files.append(id_image_file if os.path.exists(id_image_file) else job['output_name'])
                                segment_info.append((len(page_data_list) - 1, i, job['idx']))
                            else:
                                filtered_page_data_list.append(row_data)
                        else:
                            page_data_list.append(row_data)
                            id_image_file = job.get('id_image_name') or ''
                            image_files.append(id_image_file if os.path.exists(id_image_file) else job['output_name'])
                            segment_info.append((len(page_data_list) - 1, i, job['idx']))
                return page_data_list, filtered_page_data_list, image_files, segment_info

            if perception_provider.resampling_enabled():
                result_container[0] = run_segment_jobs()
            else:
                # One ask per round for the whole page: each round writes the
                # next question of every structure, then waits for all of
                # them. A structure with three questions costs three rounds
                # together with the others, not three round trips of its own.
                with perception_provider.collect_requests() as page_requests:
                    for _ in range(_PAGE_ROUNDS):
                        result_container[0] = run_segment_jobs()
                        if not page_requests.flush():
                            break

        except PerceptionPromptNeeded as e:
            # Hand the wait to the thread that owns the page, which re-raises it.
            exception_container[0] = e
            result_container[0] = ([], [], [], [])
        except Exception as e:
            print(f"Error processing page {i}: {e}")
            exception_container[0] = e
            result_container[0] = ([], [], [], [])
        finally:
            try:
                del page, masks, segments, bboxes, detected_structures
            except Exception:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    process_thread = threading.Thread(target=run_process_page)
    process_thread.daemon = True
    process_thread.start()
    # The budget bounds the page's own work. Time spent waiting for an
    # answering agent is not the page's, so it is left out before judging.
    started = time.monotonic()
    while process_thread.is_alive():
        waited = perception_provider.waited_seconds(process_thread.ident)
        remaining = PAGE_PROCESSING_TIMEOUT - (time.monotonic() - started - waited)
        if remaining <= 0:
            break
        process_thread.join(timeout=1.0 if waited else remaining)
    perception_provider.reset_wait_clock(process_thread.ident)

    if process_thread.is_alive():
        print(f"Timeout processing page {i}, terminating...")
        if isinstance(timeout_page_log, dict):
            timeout_page_log[page_idx if page_idx is not None else i] = {
                'page': i, 'error_type': 'page_processing_timeout',
            }
        # Force-raise so the stuck thread unwinds instead of holding predict_lock forever.
        try:
            ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(process_thread.ident),
                ctypes.py_object(TimeoutError),
            )
        except Exception:
            pass
        return [], [], [], []
    elif exception_container[0]:
        raise exception_container[0]
    else:
        return result_container[0]


def read_structure_page_warnings(output):
    path = _FsPath(output) / 'structure_extraction_warnings.json'
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    return [entry for entry in payload if isinstance(entry, dict) and type(entry.get('page')) is int] if isinstance(payload, list) else []


def _write_structure_page_warnings(output, page_start, page_end, failures):
    path = _FsPath(output) / 'structure_extraction_warnings.json'
    prior = read_structure_page_warnings(output)
    retained = {
        entry['page']: entry for entry in prior
        if not page_start <= entry['page'] <= page_end
    }
    retained.update((entry['page'], entry) for entry in failures)
    try:
        if retained:
            path.write_text(json.dumps(list(retained.values()), ensure_ascii=False, indent=1), encoding='utf-8')
        else:
            path.unlink(missing_ok=True)
    except OSError as exc:
        print(f"Warning: could not update structure extraction warnings: {exc}")


def extract_structures_from_pdf(
    pdf_file,
    page_start,
    page_end,
    output,
    progress_callback=None,
    batch_size=4,
    page_workers=None,
    id_batch_size=None,
    structure_filter_strictness=DEFAULT_STRUCTURE_FILTER_STRICTNESS,
    audit_path=None,
    detection_confidence=None,
):
    images_dir = os.path.join(output, 'structure_images')
    segmented_dir = os.path.join(output, 'segment')
    checkpoint_path = os.path.join(output, 'structure_pages_checkpoint.jsonl')

    # Page-level resume: each flushed page appends to the checkpoint; a rerun
    # replays them (also preserving segment images) after a crash.
    resumed_rows = {}
    resumed_filtered = {}
    if os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, 'r', encoding='utf-8') as fh:
                for line in fh:
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue
                    page_number = int(entry.get('page') or 0)
                    if page_number:
                        resumed_rows[page_number] = entry.get('rows') or []
                        resumed_filtered[page_number] = entry.get('filtered') or []
            print(f"Resuming structure extraction from checkpoint: {len(resumed_rows)} pages already done")
        except OSError:
            resumed_rows, resumed_filtered = {}, {}
    if resumed_rows:
        create_directory(segmented_dir)
    else:
        shutil.rmtree(segmented_dir, ignore_errors=True)
        create_directory(segmented_dir)
        try:
            os.remove(checkpoint_path)
        except OSError:
            pass

    extraction_start_page = max(1, page_start - 1)
    split_pdf_to_images(pdf_file, images_dir, page_start=extraction_start_page, page_end=page_end)

    recognizer = StructureRecognizer(detection_confidence=detection_confidence)

    data_list = []
    filtered_data_list = []
    pending_id_jobs = []
    total_pages = page_end - page_start + 1
    resolved_page_workers, resolved_id_batch_size = resolve_structure_runtime_settings(
        batch_size=batch_size,
        page_workers=page_workers,
        id_batch_size=id_batch_size,
    )

    with ThreadPoolExecutor(max_workers=resolved_page_workers) as executor:
        flush_job_threshold = max(8, resolved_id_batch_size * 4)

        def flush_pending_id_jobs(flush_all=False):
            nonlocal pending_id_jobs
            if not pending_id_jobs:
                return 0
            if not flush_all and len(pending_id_jobs) < flush_job_threshold:
                return 0
            if flush_all:
                jobs_to_process = pending_id_jobs
                pending_id_jobs = []
            else:
                jobs_to_process = pending_id_jobs[:flush_job_threshold]
                pending_id_jobs = pending_id_jobs[flush_job_threshold:]
            resolved = resolve_structure_id_jobs(jobs_to_process, resolved_id_batch_size, audit_path=audit_path)
            # id_highlight images are transient inputs to the ID vision calls;
            # drop the copy to bound disk usage (the highlight stays on disk).
            for job in jobs_to_process:
                id_image = job.get('image_file')
                if id_image and os.path.basename(id_image).startswith('id_highlight_'):
                    try:
                        os.remove(id_image)
                    except OSError:
                        pass
            return resolved

        def merge_page_result(page_result, current_offset):
            nonlocal pending_id_jobs
            page_data, filtered_page_data, image_files, segment_info = page_result
            adjusted_segment_info = []
            for local_data_idx, p_num, segment_idx in segment_info:
                global_data_idx = current_offset + local_data_idx
                adjusted_segment_info.append((global_data_idx, p_num, segment_idx))
            data_list.extend(page_data)
            filtered_data_list.extend(filtered_page_data)
            for local_idx, page_num, segment_idx in segment_info:
                if local_idx >= len(page_data):
                    continue
                image_file = image_files[local_idx] if local_idx < len(image_files) else ''
                page_image_path = os.path.join(images_dir, f'page_{page_num}.png')
                box_json_path = os.path.join(
                    segmented_dir, f'highlight_{page_num}_{segment_idx}.json')
                pending_id_jobs.append({
                    'row': page_data[local_idx],
                    'image_file': image_file,
                    'page_num': page_num,
                    'segment_idx': segment_idx,
                    'page_image_path': page_image_path,
                    'box_json_path': box_json_path,
                })
            flush_pending_id_jobs(flush_all=False)
            checkpoint_page = next((p for _, p, _ in adjusted_segment_info), None)
            if checkpoint_page is None:
                # empty page (no segments): still checkpoint so a resume skips it
                checkpoint_page = getattr(merge_page_result, '_last_page_hint', None)
            if checkpoint_page is None or any(entry['page'] == checkpoint_page for entry in failed_pages.values()):
                return current_offset + len(page_data)
            try:
                with open(checkpoint_path, 'a', encoding='utf-8') as ckpt:
                    ckpt.write(json.dumps({
                        'page': checkpoint_page,
                        'rows': page_data,
                        'filtered': filtered_page_data,
                    }, ensure_ascii=False, default=str) + '\n')
            except OSError as exc:
                print(f"Warning: checkpoint append failed for page {checkpoint_page}: {exc}")
            return current_offset + len(page_data)

        pages_to_process = []
        resumed_page_rows = []
        resumed_page_filtered = []
        failed_pages: dict[int, dict] = {}
        for page_idx, i in enumerate(range(page_start, page_end + 1)):
            if i in resumed_rows:
                resumed_page_rows.extend(resumed_rows[i])
                resumed_page_filtered.extend(resumed_filtered.get(i) or [])
                continue
            scanned_page_file_path = os.path.join(images_dir, f'page_{i}.png')
            if os.path.exists(scanned_page_file_path):
                pages_to_process.append((i, page_idx, scanned_page_file_path))
            else:
                failed_pages[page_idx] = {'page': i, 'error_type': 'page_image_missing'}
        data_list.extend(resumed_page_rows)
        filtered_data_list.extend(resumed_page_filtered)

        max_inflight = (
            DEFAULT_STRUCTURE_PAGE_MAX_INFLIGHT
            if DEFAULT_STRUCTURE_PAGE_MAX_INFLIGHT > 0
            else max(1, resolved_page_workers + 1)
        )
        pending_futures = {}
        page_results = {}
        next_flush_page_idx = 0
        from utils.extraction_ledger import ExtractionLedger
        ledger = ExtractionLedger(
            output,
            goal={'pages': list(range(page_start, page_end + 1)),
                  'strictness': structure_filter_strictness,
                  'mode': 'structure_extraction'})
        data_list_offset = 0
        submit_cursor = 0

        while submit_cursor < len(pages_to_process) and len(pending_futures) < max_inflight:
            page_num, page_idx, scanned_page_file_path = pages_to_process[submit_cursor]
            future = executor.submit(
                process_page,
                recognizer, page_num, scanned_page_file_path,
                segmented_dir, images_dir, progress_callback, total_pages, page_idx, structure_filter_strictness,
                audit_path, failed_pages, ledger
            )
            pending_futures[future] = (page_num, page_idx)
            submit_cursor += 1

        while pending_futures:
            done_futures, _ = concurrent.futures.wait(
                pending_futures.keys(),
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done_futures:
                page_num, page_idx = pending_futures.pop(future)
                try:
                    page_results[page_idx] = future.result(timeout=MODEL_TIMEOUT)
                except PerceptionPromptNeeded:
                    perception_provider.abort_waits()
                    for queued in pending_futures:
                        queued.cancel()
                    raise
                except TimeoutError:
                    print(f"Timeout collecting results for page {page_num}")
                    failed_pages[page_idx] = {'page': page_num, 'error_type': 'collect_timeout'}
                    page_results[page_idx] = ([], [], [], [])
                except Exception as e:
                    print(f"Error collecting results for page {page_num}: {e}")
                    failed_pages[page_idx] = {'page': page_num, 'error_type': type(e).__name__, 'error': str(e)[:200]}
                    page_results[page_idx] = ([], [], [], [])

                while next_flush_page_idx < len(pages_to_process):
                    flush_page, flush_index, _ = pages_to_process[next_flush_page_idx]
                    if flush_index not in page_results:
                        break
                    merge_page_result._last_page_hint = flush_page
                    data_list_offset = merge_page_result(page_results.pop(flush_index), data_list_offset)
                    next_flush_page_idx += 1

                if submit_cursor < len(pages_to_process):
                    next_page_num, next_page_idx, scanned_page_file_path = pages_to_process[submit_cursor]
                    next_future = executor.submit(
                        process_page,
                        recognizer, next_page_num, scanned_page_file_path,
                        segmented_dir, images_dir, progress_callback, total_pages, next_page_idx, structure_filter_strictness,
                        audit_path, failed_pages, ledger
                    )
                    pending_futures[next_future] = (next_page_num, next_page_idx)
                    submit_cursor += 1

    flush_pending_id_jobs(flush_all=True)

    _write_structure_page_warnings(output, page_start, page_end, failed_pages.values())
    if failed_pages:
        print(f"Warning: {len(failed_pages)} incomplete structure pages will be retried on resume")

    try:
        failed_page_numbers = {entry['page'] for entry in failed_pages.values()}
        checkpoint_pages = {
            page: {'rows': [], 'filtered': []}
            for page in range(page_start, page_end + 1) if page not in failed_page_numbers
        }
        for row in data_list:
            if isinstance(row, dict):
                try:
                    page_number = int(row.get('PAGE_NUM'))
                except (TypeError, ValueError):
                    continue
                checkpoint_pages.setdefault(page_number, {'rows': [], 'filtered': []})['rows'].append(row)
        for row in filtered_data_list:
            if isinstance(row, dict):
                try:
                    page_number = int(row.get('PAGE_NUM'))
                except (TypeError, ValueError):
                    continue
                checkpoint_pages.setdefault(page_number, {'rows': [], 'filtered': []})['filtered'].append(row)
        if checkpoint_pages:
            with open(checkpoint_path, 'w', encoding='utf-8') as ckpt:
                for page_number in sorted(checkpoint_pages):
                    if page_number in failed_page_numbers:
                        continue
                    ckpt.write(json.dumps({
                        'page': page_number,
                        'rows': checkpoint_pages[page_number]['rows'],
                        'filtered': checkpoint_pages[page_number]['filtered'],
                    }, ensure_ascii=False) + '\n')
    except OSError as exc:
        print(f"Warning: checkpoint rewrite failed: {exc}")

    final_data_list = []
    for row in data_list:
        if not isinstance(row, dict):
            final_data_list.append(row)
            continue
        if str(row.get('STRUCTURE_TYPE') or '').strip() == 'markush':
            final_data_list.append(row)
            continue
        if not str(row.get('SMILES') or '').strip():
            # A recognized-but-undecodable structure is not a usable result:
            # keep the evidence in the filtered CSV instead of the main table.
            filtered_row = dict(row)
            filtered_row['FILTERED_OUT'] = True
            filtered_row['IS_COMPLETE_COMPOUND'] = False
            filtered_row['STRUCTURE_TYPE'] = 'non_final_or_unidentified_compound'
            reason = str(filtered_row.get('STRUCTURE_FILTER_REASON') or '').strip()
            empty_reason = 'recognition produced no usable SMILES for this segment'
            filtered_row['STRUCTURE_FILTER_REASON'] = (
                f"{reason}; {empty_reason}" if reason else empty_reason
            )
            filtered_data_list.append(filtered_row)
            continue
        should_drop, policy_reason = role_filter_should_drop(
            row.get('VISUAL_ROLE'), row.get('COMPOUND_ID'),
            structure_filter_strictness)
        if should_drop:
            filtered_row = dict(row)
            filtered_row['FILTERED_OUT'] = True
            filtered_row['IS_COMPLETE_COMPOUND'] = False
            filtered_row['STRUCTURE_TYPE'] = 'non_final_or_unidentified_compound'
            reason = str(filtered_row.get('STRUCTURE_FILTER_REASON') or '').strip()
            filtered_row['STRUCTURE_FILTER_REASON'] = (
                f"{reason}; {policy_reason}" if reason else policy_reason
            )
            filtered_data_list.append(filtered_row)
            continue
        final_data_list.append(row)
    data_list = final_data_list
    if ledger is not None:
        try:
            ledger.finalize_from_rows(data_list, filtered_data_list)
            ledger.failed_pages = sorted(entry['page'] for entry in failed_pages.values())
            report = ledger.coverage()
            ledger.save()
            print(json.dumps({
                'event': 'extraction_coverage',
                'units': report['units_total'],
                'accepted': report['accepted'],
                'filtered': report['filtered'],
                'failed': report['failed'],
                'failed_pages': report['failed_pages'],
                'corrections': report['corrections_total'],
                'complete': report['complete'],
                'non_terminal': report['non_terminal'][:10],
            }, ensure_ascii=False))
        except Exception as ledger_error:
            print(f"Warning: ledger finalize failed: {ledger_error}")

    if SAVE_FILTERED_STRUCTURES and filtered_data_list:
        filtered_csv = os.path.join(output, 'filtered_structures.csv')
        filtered_frame = pd.DataFrame(filtered_data_list)
        filtered_frame = filtered_frame.map(
            lambda v: ("'" + v) if isinstance(v, str) and v.startswith(('=', '+', '-', '@', '\t', '\r')) else v)
        filtered_frame.to_csv(filtered_csv, index=False, encoding='utf-8-sig')
        print(f"Filtered structures saved to {filtered_csv} ({len(filtered_data_list)} items)")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return data_list, filtered_data_list
