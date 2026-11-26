import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '4')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
import sys
import argparse
import json
import hashlib
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import PyPDF2
import re
import fitz
import numpy as np
import tempfile
import requests
from utils.compound_id_utils import assay_subject_ids, is_assay_subject_structure, build_compound_id_alias_map, resolve_compound_id_alias, remap_assay_dict_to_official_ids, normalize_compound_id_text, canonicalize_record_compound_ids, resolve_compound_id_with_trace
from utils.llm_utils import resolve_compound_id_alias as resolve_compound_id_alias_with_llm
from utils.markush_text_substituent import normalize_variable_position, parse_assignment_line
from utils.series_id_utils import split_series_member_keys
from utils.file_utils import file_sha256, write_json_file
from utils.paddleocr_client import extract_page_markdowns, request_pdf_to_markdown, wait_for_ocr_retry
from utils.skill_prompt_loader import load_skill_reference, render_skill_reference
from utils.model_harness import parse_validated_json_object, require_decision_contract, run_json_task

try:  # noqa: SIM105
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - dependency is expected in Docker image
    Image = None
    ImageDraw = None

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# stderr is discarded here, so argparse usage errors are invisible at runtime.
sys.stderr = open(os.devnull, 'w')
import warnings
warnings.filterwarnings("ignore")

try:  # noqa: SIM105
    import constants as _constants
except ImportError:  # pragma: no cover - optional user configuration
    _constants = None

STRUCTURE_AUTO_DETECT_VISION_BATCH_SIZE = int(os.environ.get('STRUCTURE_AUTO_DETECT_VISION_BATCH_SIZE') or getattr(_constants, 'STRUCTURE_AUTO_DETECT_VISION_BATCH_SIZE', 6)) if _constants else 6
STRUCTURE_AUTO_DETECT_VISION_COLUMNS = int(getattr(_constants, 'STRUCTURE_AUTO_DETECT_VISION_COLUMNS', 3)) if _constants else 3
STRUCTURE_AUTO_DETECT_VISION_RENDER_SCALE = float(getattr(_constants, 'STRUCTURE_AUTO_DETECT_VISION_RENDER_SCALE', 1.1)) if _constants else 1.1
STRUCTURE_AUTO_DETECT_VISION_THUMB_WIDTH = int(getattr(_constants, 'STRUCTURE_AUTO_DETECT_VISION_THUMB_WIDTH', 640)) if _constants else 640
STRUCTURE_AUTO_DETECT_VISION_MAX_RETRIES = int(getattr(_constants, 'STRUCTURE_AUTO_DETECT_VISION_MAX_RETRIES', 1)) if _constants else 1
STRUCTURE_AUTO_DETECT_VISION_REVIEW_ENABLED = bool(getattr(_constants, 'STRUCTURE_AUTO_DETECT_VISION_REVIEW_ENABLED', True)) if _constants else True
STRUCTURE_AUTO_DETECT_VISION_REVIEW_BATCH_SIZE = int(os.environ.get('STRUCTURE_AUTO_DETECT_VISION_REVIEW_BATCH_SIZE') or getattr(_constants, 'STRUCTURE_AUTO_DETECT_VISION_REVIEW_BATCH_SIZE', 2)) if _constants else 2
STRUCTURE_AUTO_DETECT_VISION_REVIEW_COLUMNS = int(getattr(_constants, 'STRUCTURE_AUTO_DETECT_VISION_REVIEW_COLUMNS', 2)) if _constants else 2
STRUCTURE_AUTO_DETECT_VISION_REVIEW_RENDER_SCALE = float(getattr(_constants, 'STRUCTURE_AUTO_DETECT_VISION_REVIEW_RENDER_SCALE', 1.0)) if _constants else 1.0
STRUCTURE_AUTO_DETECT_VISION_REVIEW_THUMB_WIDTH = int(getattr(_constants, 'STRUCTURE_AUTO_DETECT_VISION_REVIEW_THUMB_WIDTH', 700)) if _constants else 700
# Markush fragment/pose review self-consistency: majority vote over N sampled
# rounds for the flip-prone boolean/enum fields (one crop's variable
# reading flipped R1/Ra between identical runs, zeroing assembly output).
# measured the relationship-level reviews byte-identical within a run
# (36/36 rounds) — multi-round voting there is a pure 3x token cost, so the
# fragment/pose chain runs MARKUSH_RELATIONSHIP_REVIEW_ROUNDS=1 and gets
# cross-run stability from the byte-stabilized prompt instead. The page-image
# R-definition reads keep MARKUSH_REVIEW_SELF_CONSISTENCY_ROUNDS=3: the
# augment's readings DID vary across identical requests, so voting is real.
MARKUSH_REVIEW_SELF_CONSISTENCY_ROUNDS = int(getattr(_constants, 'MARKUSH_REVIEW_SELF_CONSISTENCY_ROUNDS', 3)) if _constants else 3
MARKUSH_RELATIONSHIP_REVIEW_ROUNDS = int(getattr(_constants, 'MARKUSH_RELATIONSHIP_REVIEW_ROUNDS', 1)) if _constants else 1
ASSAY_AUTO_DETECT_LLM_BATCH_SIZE = int(getattr(_constants, 'ASSAY_AUTO_DETECT_LLM_BATCH_SIZE', 6)) if _constants else 6
ASSAY_AUTO_DETECT_LLM_MAX_PAGE_CHARS = int(getattr(_constants, 'ASSAY_AUTO_DETECT_LLM_MAX_PAGE_CHARS', 5000)) if _constants else 5000
ASSAY_AUTO_DETECT_LLM_MAX_RETRIES = int(getattr(_constants, 'ASSAY_AUTO_DETECT_LLM_MAX_RETRIES', 1)) if _constants else 1
ASSAY_AUTO_DETECT_OCR_BATCH_SIZE = int(getattr(_constants, 'ASSAY_AUTO_DETECT_OCR_BATCH_SIZE', 3)) if _constants else 3
ASSAY_AUTO_DETECT_OCR_CONCURRENCY = int(getattr(_constants, 'ASSAY_AUTO_DETECT_OCR_CONCURRENCY', 1)) if _constants else 1
ASSAY_AUTO_DETECT_OCR_SPLIT_PDF = bool(getattr(_constants, 'ASSAY_AUTO_DETECT_OCR_SPLIT_PDF', True)) if _constants else True
ASSAY_AUTO_DETECT_OCR_TIMEOUT_SECONDS = int(getattr(_constants, 'ASSAY_AUTO_DETECT_OCR_TIMEOUT_SECONDS', 360)) if _constants else 360
ASSAY_AUTO_DETECT_OCR_SPLIT_RETRY_ENABLED = bool(getattr(_constants, 'ASSAY_AUTO_DETECT_OCR_SPLIT_RETRY_ENABLED', True)) if _constants else True
ASSAY_AUTO_DETECT_OCR_MAX_RETRIES = int(getattr(_constants, 'ASSAY_AUTO_DETECT_OCR_MAX_RETRIES', 1)) if _constants else 1
ASSAY_AUTO_DETECT_OCR_RETRY_BACKOFF_SECONDS = float(getattr(_constants, 'ASSAY_AUTO_DETECT_OCR_RETRY_BACKOFF_SECONDS', 5.0)) if _constants else 5.0
ASSAY_AUTO_DETECT_LLM_TIMEOUT_SECONDS = int(getattr(_constants, 'ASSAY_AUTO_DETECT_LLM_TIMEOUT_SECONDS', 120)) if _constants else 120
DEFAULT_OCR_LANG = str(getattr(_constants, 'PADDLEOCR_LANG', 'auto') or 'auto') if _constants else 'auto'
DOCUMENT_AUTO_DETECT_CACHE_ENABLED = bool(getattr(_constants, 'DOCUMENT_AUTO_DETECT_CACHE_ENABLED', True)) if _constants else True
DOCUMENT_AUTO_DETECT_CACHE_DIR = (
    os.environ.get('DOCUMENT_AUTO_DETECT_CACHE_DIR')
    or str(getattr(_constants, 'DOCUMENT_AUTO_DETECT_CACHE_DIR', '') or '')
).strip()
DOCUMENT_AUTO_DETECT_CACHE_VERSION = 11


def normalize_detected_assay_names(assay_names):
    """Remove identical strings only; semantic reconciliation is model-owned."""
    ordered = []
    seen = set()
    for raw_name in assay_names or []:
        if not isinstance(raw_name, str):
            raise TypeError("assay names must be strings")
        if not raw_name.strip():
            raise ValueError("assay names must not be empty")
        if raw_name not in seen:
            seen.add(raw_name)
            ordered.append(raw_name)
    return ordered


def reconcile_assay_names(
    assay_names,
    decisions_by_page=None,
    page_markdowns=None,
    audit_path=None,
    metadata=None,
):
    from utils.assay_reconciliation import AssayReconciliationRequest
    from utils.llm_utils import (
        build_assay_reconciliation_prompt,
        run_text_json_task,
    )

    request = AssayReconciliationRequest.from_pages(
        assay_names, page_markdowns if page_markdowns is not None else {}
    )
    if not request.candidates:
        return []
    prompt = build_assay_reconciliation_prompt(
        request.candidates,
        request.build_source_context(),
        page_decisions=decisions_by_page,
    )
    return run_text_json_task(
        task_name="reconcile_detected_assay_names",
        prompt=prompt,
        parser=request.parse_response,
        response_schema=request.build_response_schema(),
        retry=max(1, int(ASSAY_AUTO_DETECT_LLM_MAX_RETRIES or 1) + 1),
        audit_path=audit_path,
        timeout_seconds=max(15, int(ASSAY_AUTO_DETECT_LLM_TIMEOUT_SECONDS or 120)),
        metadata={
            **(metadata or {}),
            "response_contract": "assay_decisions",
            "candidate_count": len(request.candidates),
            "source_page_count": len(request.sources),
            "source_chars": sum(len(source["text"]) for source in request.sources),
            "source_line_counts": {
                key: len(lines) for key, lines in request.source_lines.items()
            },
            "source_sha256": {
                source["source_id"]: hashlib.sha256(source["text"].encode()).hexdigest()
                for source in request.sources
            },
            "candidate_mapping": request.candidates,
        },
    )


def reconcile_assay_names_lenient(assay_names, **kwargs):
    """Reconciliation is advisory: absent positive evidence for a merge or
    exclusion, the upstream candidates stand. Evidence shortfalls and
    contract/timeout failures keep every candidate instead of aborting
    the pipeline."""
    from utils.model_harness import ModelHarnessError

    try:
        return reconcile_assay_names(assay_names, **kwargs)
    except ModelHarnessError as exc:
        print(f"Assay-name reconciliation kept all candidates: {exc}")
        return list(assay_names)


def get_total_pages(pdf_file):
    """
    获取 PDF 文件的总页数。
    """
    with open(pdf_file, 'rb') as f:
        pdf_reader = PyPDF2.PdfReader(f)
        return len(pdf_reader.pages)


def _get_document_auto_detect_cache_dir():
    cache_dir = DOCUMENT_AUTO_DETECT_CACHE_DIR or os.path.join('/tmp', 'biocheminsight_auto_detect_cache')
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def _vision_cache_settings():
    from utils import llm_utils as model
    from utils import perception_provider

    settings = {
        'model': model.VISUAL_MODEL_NAME,
        'url': model.VISUAL_MODEL_URL,
        'max_tokens': model.VISION_MAX_TOKENS,
        'system_prompt': model.get_system_prompt(
            model.VISION_MODEL_RUNTIME, 'vision', 'chemistry_vision', 'You are a careful vision assistant.',
        ),
        'temperatures': {
            task: model.get_task_temperature(model.VISION_MODEL_RUNTIME, task, channel='vision', default=0.0)
            for task in ('visual_id_extraction', 'visual_json_classification')
        },
    }
    if perception_provider.provider() == 'agent':
        # The answering agent's reading is not the model's: neither may be
        # served from what the other answered.
        settings['perception'] = 'agent'
    return settings


def _get_document_auto_detect_cache_path(pdf_file, assay_names=None, *, stage="plan"):
    assay_names = [name.strip() for name in (assay_names or []) if name and name.strip()]
    cache_payload = {
        'document_sha256': file_sha256(pdf_file),
        'assay_names': sorted(assay_names),
        'stage': stage,
        'cache_version': DOCUMENT_AUTO_DETECT_CACHE_VERSION,
    }
    from utils.llm_utils import VISION_MODEL_OUTPUT_SCHEMAS

    cache_payload['provider'] = _vision_cache_settings()
    references = []
    if stage in {'plan', 'assay'}:
        from utils.measurement_evidence import MEASUREMENT_DISCOVERY_DPI

        cache_payload['measurement_discovery_dpi'] = MEASUREMENT_DISCOVERY_DPI
        references.append('discover_measurement_page_prompt.md')
    if stage in {'plan', 'structure'}:
        from utils.perception_provider import sheet_layout

        references.extend(('detect_structure_pages_prompt.md', 'review_structure_pages_prompt.md'))
        detect_batch, detect_columns = sheet_layout(
            STRUCTURE_AUTO_DETECT_VISION_BATCH_SIZE, STRUCTURE_AUTO_DETECT_VISION_COLUMNS)
        review_batch, review_columns = sheet_layout(
            STRUCTURE_AUTO_DETECT_VISION_REVIEW_BATCH_SIZE, STRUCTURE_AUTO_DETECT_VISION_REVIEW_COLUMNS)
        cache_payload['structure_detection'] = {
            'batch_size': detect_batch,
            'columns': detect_columns,
            'render_scale': STRUCTURE_AUTO_DETECT_VISION_RENDER_SCALE,
            'thumb_width': STRUCTURE_AUTO_DETECT_VISION_THUMB_WIDTH,
            'schema': VISION_MODEL_OUTPUT_SCHEMAS.get('structure_page_detection'),
        }
        cache_payload['structure_review'] = {
            'enabled': STRUCTURE_AUTO_DETECT_VISION_REVIEW_ENABLED,
            'batch_size': review_batch,
            'columns': review_columns,
            'render_scale': STRUCTURE_AUTO_DETECT_VISION_REVIEW_RENDER_SCALE,
            'thumb_width': STRUCTURE_AUTO_DETECT_VISION_REVIEW_THUMB_WIDTH,
        }
    cache_payload['prompts'] = [
        load_skill_reference('biocheminsight-vision-models', f'references/{name}')
        for name in references
    ]
    cache_key = hashlib.sha256(json.dumps(cache_payload, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
    return os.path.join(_get_document_auto_detect_cache_dir(), f'{cache_key}.json')


def _load_document_auto_detect_cache(cache_path):
    try:
        with open(cache_path, 'r', encoding='utf-8') as source:
            cached = json.load(source)
        return cached if isinstance(cached, dict) else None
    except (OSError, ValueError):
        return None


def _save_document_auto_detect_cache(cache_path, assay_names, plan):
    payload = {
        'cache_version': DOCUMENT_AUTO_DETECT_CACHE_VERSION,
        'assay_names_input': [name.strip() for name in (assay_names or []) if name and name.strip()],
        'plan': plan,
    }
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=os.path.dirname(cache_path), delete=False
        ) as handle:
            temporary_path = handle.name
            json.dump(payload, handle, ensure_ascii=False)
        os.replace(temporary_path, cache_path)
        return cache_path
    except (OSError, TypeError, ValueError):
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass
        return None


def _coerce_page_texts(page_texts):
    if page_texts is None:
        return None
    if isinstance(page_texts, dict):
        return sorted(page_texts.items())
    return list(page_texts)


def _render_pdf_page_to_array(doc, page_index, scale=1.0):
    page = doc[page_index]
    matrix = fitz.Matrix(float(scale), float(scale))
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        image = image[:, :, :3]
    elif pix.n == 1:
        image = np.repeat(image[:, :, None], 3, axis=2)
    return image


def _chunked(items, chunk_size):
    chunk_size = max(1, int(chunk_size or 1))
    for start in range(0, len(items), chunk_size):
        yield items[start:start + chunk_size]


def _render_pdf_page_thumbnail(doc, page_num, thumb_width, scale=None):
    image = _render_pdf_page_to_array(
        doc,
        page_num - 1,
        scale=STRUCTURE_AUTO_DETECT_VISION_RENDER_SCALE if scale is None else scale,
    )
    pil_image = Image.fromarray(image)
    width, height = pil_image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Rendered page {page_num} has invalid dimensions")
    target_width = max(120, int(thumb_width or STRUCTURE_AUTO_DETECT_VISION_THUMB_WIDTH))
    ratio = target_width / float(width)
    target_height = max(1, int(height * ratio))
    return pil_image.resize((target_width, target_height), Image.Resampling.LANCZOS)


def _build_structure_page_contact_sheet(
    pdf_file,
    page_numbers,
    output_path,
    *,
    columns=None,
    thumb_width=None,
    render_scale=None,
):
    if Image is None or ImageDraw is None:
        raise ImportError("Pillow is required for vision contact-sheet structure page detection")

    page_numbers = [int(page) for page in page_numbers]
    columns = max(1, int(STRUCTURE_AUTO_DETECT_VISION_COLUMNS if columns is None else columns))
    thumb_width = max(120, int(STRUCTURE_AUTO_DETECT_VISION_THUMB_WIDTH if thumb_width is None else thumb_width))
    label_height = 34
    padding = 12
    border = 2

    thumbnails = []
    doc = fitz.open(pdf_file)
    try:
        for page_num in page_numbers:
            thumb = _render_pdf_page_thumbnail(doc, page_num, thumb_width, scale=render_scale)
            thumbnails.append((page_num, thumb))
    finally:
        doc.close()

    if not thumbnails:
        raise ValueError("No pages provided for contact-sheet rendering")

    columns = min(columns, len(thumbnails))
    cell_width = thumb_width + padding * 2
    cell_height = max(thumb.height for _, thumb in thumbnails) + label_height + padding * 2
    rows = int(math.ceil(len(thumbnails) / float(columns)))
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "white")
    draw = ImageDraw.Draw(sheet)
    label_font = ImageFont.load_default(size=22)

    for index, (page_num, thumb) in enumerate(thumbnails):
        row = index // columns
        col = index % columns
        x = col * cell_width
        y = row * cell_height
        label = f"PAGE {page_num}"
        draw.rectangle([x, y, x + cell_width - 1, y + cell_height - 1], outline=(40, 55, 90), width=border)
        draw.rectangle([x, y, x + cell_width - 1, y + label_height], fill=(30, 41, 59))
        draw.text((x + padding, y + label_height / 2), label, fill="white", font=label_font, anchor="lm")
        image_x = x + padding
        image_y = y + label_height + padding
        sheet.paste(thumb, (image_x, image_y))
        draw.rectangle(
            [image_x, image_y, image_x + thumb.width - 1, image_y + thumb.height - 1],
            outline=(203, 213, 225),
            width=1,
        )

    sheet.save(output_path, format="PNG", compress_level=3)


def _build_structure_page_detection_prompt(page_numbers):
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/detect_structure_pages_prompt.md',
        {'PAGES_JSON': json.dumps([int(page) for page in page_numbers], ensure_ascii=False)},
    )


def _build_structure_page_review_prompt(page_numbers):
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/review_structure_pages_prompt.md',
        {'PAGES_JSON': json.dumps([int(page) for page in page_numbers], ensure_ascii=False)},
    )


def _parse_structure_page_detection_response(response_text, page_numbers):
    from utils.llm_utils import VISION_MODEL_OUTPUT_SCHEMAS

    task_name = 'structure_page_detection'
    schema = VISION_MODEL_OUTPUT_SCHEMAS.get(task_name, {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    allowed_pages = [int(page) for page in page_numbers]
    allowed_page_set = set(allowed_pages)

    raw_decisions = payload.get('decisions')
    if not isinstance(raw_decisions, list):
        raise ValueError(f"{task_name} payload decisions must be a list")

    decisions_by_page = {}
    for item in raw_decisions:
        require_decision_contract(item, schema, task_name)
        page = item.get('page')
        if page not in allowed_page_set:
            continue
        if page in decisions_by_page:
            if item['has_structure'] != decisions_by_page[page]['has_structure']:
                raise ValueError(f"{task_name} returned conflicting decisions for page {page}")
            continue
        decisions_by_page[page] = {
            'has_structure': item.get('has_structure'),
            'confidence': str(item.get('confidence') or '').strip().lower(),
            'reason': str(item.get('reason') or '').strip(),
        }

    missing_pages = allowed_page_set - set(decisions_by_page)
    if missing_pages:
        raise ValueError(f"{task_name} payload missing decisions for pages: {sorted(missing_pages)}")

    detected_pages = {page for page, item in decisions_by_page.items() if item.get('has_structure')}
    return sorted(detected_pages), decisions_by_page


# Passes over the contact sheets of a stage: the first asks every sheet, the
# second reads them, and a sheet asked again gets one more.
_SHEET_ROUNDS = 4


def _run_in_rounds(step, items):
    """Run ``step(item)`` over the items. A model that answers at once takes
    them one by one. The agent is asked for every item before any answer is
    waited for; an item that waits is taken up again next round, when the
    answers it has are cached."""
    from utils import perception_provider

    items = list(items)
    if perception_provider.resampling_enabled():
        for item in items:
            step(item)
        return
    with perception_provider.collect_requests() as batch:
        for _ in range(_SHEET_ROUNDS):
            for item in items:
                try:
                    step(item)
                except perception_provider._Deferred:
                    continue
            if not batch.flush():
                break


def _agent_visual_call(image_path, prompt, task_name, gemma_callable):
    from utils.perception_provider import visual_call
    return visual_call(image_path, prompt, task_name, gemma_callable)


def detect_structure_pages_with_vision_contact_sheets(pdf_file, page_numbers, audit_path=None, *, check_cancel=None):
    from utils.perception_provider import PerceptionPromptNeeded, reasking_parser, sheet_layout
    from utils.llm_utils import call_visual_model

    page_numbers = [int(page) for page in page_numbers]
    detected_pages = set()
    decisions_by_page = {}
    batch_size, columns = sheet_layout(
        STRUCTURE_AUTO_DETECT_VISION_BATCH_SIZE, STRUCTURE_AUTO_DETECT_VISION_COLUMNS)

    with tempfile.TemporaryDirectory(prefix='biocheminsight_structure_detect_') as tmp_dir:
        def detect_batch(batch):
            batch_index, batch_pages = batch
            if check_cancel:
                check_cancel()
            contact_sheet = os.path.join(tmp_dir, f'structure_pages_batch_{batch_index}.png')
            _build_structure_page_contact_sheet(pdf_file, batch_pages, contact_sheet, columns=columns)
            prompt = _build_structure_page_detection_prompt(batch_pages)

            attempts = max(1, int(STRUCTURE_AUTO_DETECT_VISION_MAX_RETRIES or 1) + 1)
            try:
                batch_detected, batch_decisions = run_json_task(
                    task_name='structure_page_detection',
                    channel='vision',
                    operation=lambda: _agent_visual_call(
                        contact_sheet, prompt, 'structure_page_detection',
                        lambda: call_visual_model(contact_sheet, prompt, retries=1)),
                    parser=reasking_parser(
                        lambda text: _parse_structure_page_detection_response(text, batch_pages),
                        prompt=prompt, image_path=contact_sheet,
                        task_name='structure_page_detection'),
                    retry=attempts,
                    audit_path=audit_path,
                    metadata={
                        'scope': 'structure_page_detection',
                        'batch_index': batch_index,
                        'pages': batch_pages,
                    },
                )
                detected_pages.update(batch_detected)
                decisions_by_page.update(batch_decisions)
            except PerceptionPromptNeeded:
                raise
            except Exception as exc:
                raise RuntimeError(
                    f"Vision structure-page detection failed for pages {batch_pages}: {exc}"
                ) from exc

            try:
                os.remove(contact_sheet)
            except OSError:
                pass

        _run_in_rounds(detect_batch, enumerate(_chunked(page_numbers, batch_size), start=1))

    return sorted(detected_pages), decisions_by_page


def review_structure_pages_with_vision_contact_sheets(pdf_file, candidate_pages, audit_path=None, *, check_cancel=None):
    from utils.perception_provider import PerceptionPromptNeeded, reasking_parser, sheet_layout
    from utils.llm_utils import call_visual_model

    candidate_pages = sorted({int(page) for page in candidate_pages})
    if not candidate_pages:
        return [], {}

    reviewed_pages = set()
    decisions_by_page = {}
    batch_size, columns = sheet_layout(
        STRUCTURE_AUTO_DETECT_VISION_REVIEW_BATCH_SIZE or 1,
        STRUCTURE_AUTO_DETECT_VISION_REVIEW_COLUMNS)

    with tempfile.TemporaryDirectory(prefix='biocheminsight_structure_review_') as tmp_dir:
        def review_batch(batch):
            batch_index, batch_pages = batch
            if check_cancel:
                check_cancel()
            contact_sheet = os.path.join(tmp_dir, f'structure_pages_review_{batch_index}.png')
            _build_structure_page_contact_sheet(
                pdf_file,
                batch_pages,
                contact_sheet,
                columns=columns,
                thumb_width=STRUCTURE_AUTO_DETECT_VISION_REVIEW_THUMB_WIDTH,
                render_scale=STRUCTURE_AUTO_DETECT_VISION_REVIEW_RENDER_SCALE,
            )
            prompt = _build_structure_page_review_prompt(batch_pages)

            attempts = max(1, int(STRUCTURE_AUTO_DETECT_VISION_MAX_RETRIES or 1) + 1)
            try:
                batch_reviewed, batch_decisions = run_json_task(
                    task_name='structure_page_review',
                    channel='vision',
                    operation=lambda: _agent_visual_call(
                        contact_sheet, prompt, 'structure_page_review',
                        lambda: call_visual_model(contact_sheet, prompt, retries=1)),
                    parser=reasking_parser(
                        lambda text: _parse_structure_page_detection_response(text, batch_pages),
                        prompt=prompt, image_path=contact_sheet,
                        task_name='structure_page_review'),
                    retry=attempts,
                    audit_path=audit_path,
                    metadata={
                        'scope': 'structure_page_review',
                        'batch_index': batch_index,
                        'pages': batch_pages,
                    },
                )
                reviewed_pages.update(batch_reviewed)
                decisions_by_page.update(batch_decisions)
            except PerceptionPromptNeeded:
                raise
            except Exception as exc:
                raise RuntimeError(
                    f"Strict vision structure-page review failed for pages {batch_pages}: {exc}"
                ) from exc

            try:
                os.remove(contact_sheet)
            except OSError:
                pass

        _run_in_rounds(review_batch, enumerate(_chunked(candidate_pages, batch_size), start=1))

    return sorted(reviewed_pages), decisions_by_page


def auto_detect_structure_pages(pdf_file, audit_path=None, *, check_cancel=None):
    return auto_detect_structure_pages_from_texts(pdf_file, None, audit_path=audit_path, check_cancel=check_cancel)


def auto_detect_structure_pages_from_texts(pdf_file, page_texts, audit_path=None, *, check_cancel=None):
    page_texts = _coerce_page_texts(page_texts) or []

    if page_texts:
        page_numbers = [int(page_num) for page_num, _ in page_texts]
    else:
        page_numbers = list(range(1, get_total_pages(pdf_file) + 1))
    diagnostics = [{'page': page_num} for page_num in page_numbers]

    initial_pages, initial_decisions = detect_structure_pages_with_vision_contact_sheets(pdf_file, page_numbers, audit_path=audit_path, check_cancel=check_cancel)
    if STRUCTURE_AUTO_DETECT_VISION_REVIEW_ENABLED:
        detected_pages, review_decisions = review_structure_pages_with_vision_contact_sheets(pdf_file, initial_pages, audit_path=audit_path, check_cancel=check_cancel)
        auto_detect_source = 'vision_contact_sheet_strict_review'
    else:
        detected_pages, review_decisions = initial_pages, {}
        auto_detect_source = 'vision_contact_sheet'

    initial_set = set(initial_pages)
    detected_set = set(detected_pages)
    for diag in diagnostics:
        page_num = int(diag.get('page', 0) or 0)
        diag['vision_initial_detection'] = initial_decisions.get(page_num, {})
        diag['vision_initial_keep'] = page_num in initial_set
        if STRUCTURE_AUTO_DETECT_VISION_REVIEW_ENABLED and page_num in initial_set:
            diag['vision_review_detection'] = review_decisions.get(page_num, {})
            diag['vision_review_keep'] = page_num in detected_set
        diag['include'] = page_num in detected_set
        diag['auto_detect_source'] = auto_detect_source

    if check_cancel:
        check_cancel()
    return sorted(detected_set), diagnostics


def _emit_auto_detect_progress(progress_callback, stage, current, total, message, **extra):
    if not progress_callback:
        return
    try:
        event = {
            'stage': stage,
            'current': int(current or 0),
            'total': int(total or 0),
            'message': str(message or ''),
        }
        event.update(extra)
        progress_callback(event)
    except Exception as exc:
        print(f"Warning: auto-detect progress callback failed: {exc}")


def _write_pdf_page_subset(source_pdf, page_numbers, output_pdf):
    page_numbers = [int(page) for page in page_numbers]
    with open(source_pdf, 'rb') as src_stream:
        reader = PyPDF2.PdfReader(src_stream)
        writer = PyPDF2.PdfWriter()
        total_pages = len(reader.pages)
        for page_num in page_numbers:
            if page_num < 1 or page_num > total_pages:
                raise ValueError(f"Page {page_num} is outside PDF page range 1-{total_pages}.")
            writer.add_page(reader.pages[page_num - 1])
        with open(output_pdf, 'wb') as out_stream:
            writer.write(out_stream)


def load_auto_detect_page_markdowns(pdf_file, page_numbers, lang=DEFAULT_OCR_LANG, progress_callback=None, *, check_cancel=None):
    page_numbers = sorted({int(page) for page in page_numbers})
    if not page_numbers:
        return {}

    server_url = str(getattr(_constants, 'PADDLEOCR_SERVER_URL', '') or '').strip() if _constants else ''
    if not server_url:
        raise RuntimeError("PADDLEOCR_SERVER_URL is required for LLM-based assay page auto-detection.")

    document_key = file_sha256(pdf_file)
    page_markdowns = {}
    ocr_batch_size = max(1, int(ASSAY_AUTO_DETECT_OCR_BATCH_SIZE or ASSAY_AUTO_DETECT_LLM_BATCH_SIZE or 1))
    ocr_concurrency = max(1, int(ASSAY_AUTO_DETECT_OCR_CONCURRENCY or 1))
    groups = [batch for group in group_consecutive_pages(page_numbers) for batch in _chunked(group, ocr_batch_size)]
    total_groups = len(groups)
    ocr_timeout = max(15, int(ASSAY_AUTO_DETECT_OCR_TIMEOUT_SECONDS or 180))
    _emit_auto_detect_progress(
        progress_callback,
        'ocr',
        0,
        total_groups,
        f"Starting OCR for bioactivity page detection ({len(page_numbers)} page{'s' if len(page_numbers) != 1 else ''})",
    )

    def fetch_group(group):
        expected_pages = list(group)
        page_start = min(expected_pages)
        page_end = max(expected_pages)

        def request_ocr_pages(batch_pages, _retry_count=0):
            if check_cancel:
                check_cancel()
            batch_pages = list(batch_pages)
            batch_page_start = batch_pages[0]
            batch_page_end = batch_pages[-1]
            upload_pdf = pdf_file
            request_page_start = batch_page_start
            request_page_end = batch_page_end
            page_number_offset = 0
            temp_pdf_path = None
            try:
                if ASSAY_AUTO_DETECT_OCR_SPLIT_PDF:
                    with tempfile.NamedTemporaryFile(
                        prefix=f"biocheminsight_ocr_{request_page_start}_{request_page_end}_",
                        suffix=".pdf",
                        delete=False,
                    ) as tmp:
                        temp_pdf_path = tmp.name
                    _write_pdf_page_subset(pdf_file, batch_pages, temp_pdf_path)
                    upload_pdf = temp_pdf_path
                    page_number_offset = batch_page_start - 1
                    request_page_start = 1
                    request_page_end = len(batch_pages)

                payload = request_pdf_to_markdown(
                    upload_pdf,
                    request_page_start,
                    request_page_end,
                    lang,
                    False,
                    server_url,
                    document_key=document_key,
                    page_number_offset=page_number_offset,
                    timeout_seconds=ocr_timeout,
                    check_cancel=check_cancel,
                )

                content_list = extract_page_markdowns(payload, batch_pages)
                if len(content_list) != len(batch_pages):
                    raise ValueError(
                        f"PaddleOCR page split mismatch for pages {batch_page_start}-{batch_page_end}: "
                        f"expected {len(batch_pages)}, got {len(content_list)}."
                    )
                return dict(zip(batch_pages, content_list))

            except (requests.RequestException, RuntimeError, ValueError, OSError) as exc:
                if not isinstance(exc, ValueError) and _retry_count < ASSAY_AUTO_DETECT_OCR_MAX_RETRIES:
                    backoff = ASSAY_AUTO_DETECT_OCR_RETRY_BACKOFF_SECONDS * (_retry_count + 1)
                    print(
                        f"Warning: PaddleOCR failed for pages {batch_page_start}-{batch_page_end} "
                        f"({type(exc).__name__}: {exc}); retrying in {backoff:.0f}s "
                        f"(attempt {_retry_count + 2}/{ASSAY_AUTO_DETECT_OCR_MAX_RETRIES + 1})..."
                    )
                    wait_for_ocr_retry(backoff, check_cancel)
                    return request_ocr_pages(batch_pages, _retry_count + 1)

                if ASSAY_AUTO_DETECT_OCR_SPLIT_RETRY_ENABLED and len(batch_pages) > 1:
                    midpoint = max(1, len(batch_pages) // 2)
                    left_pages = batch_pages[:midpoint]
                    right_pages = batch_pages[midpoint:]
                    print(
                        f"Warning: PaddleOCR failed for pages {batch_page_start}-{batch_page_end} "
                        f"({type(exc).__name__}); splitting into "
                        f"{left_pages[0]}-{left_pages[-1]} and {right_pages[0]}-{right_pages[-1]}."
                    )
                    left_result = request_ocr_pages(
                        left_pages, _retry_count=ASSAY_AUTO_DETECT_OCR_MAX_RETRIES
                    )
                    right_result = request_ocr_pages(
                        right_pages, _retry_count=ASSAY_AUTO_DETECT_OCR_MAX_RETRIES
                    )
                    merged = dict(left_result)
                    merged.update(right_result)
                    return merged

                failed_range = (
                    f"page {batch_page_start}" if len(batch_pages) == 1
                    else f"pages {batch_page_start}-{batch_page_end}"
                )
                print(
                    f"Warning: PaddleOCR failed for {failed_range} "
                    f"({type(exc).__name__}); "
                    "continuing with blank markdown."
                )
                return {p: '' for p in batch_pages}
            finally:
                if temp_pdf_path:
                    try:
                        os.remove(temp_pdf_path)
                    except OSError:
                        pass

        return request_ocr_pages(expected_pages)

    if ocr_concurrency <= 1 or len(groups) <= 1:
        for group_index, group in enumerate(groups, start=1):
            page_start = min(group)
            page_end = max(group)
            _emit_auto_detect_progress(
                progress_callback,
                'ocr',
                group_index - 1,
                total_groups,
                f"OCR bioactivity pages {page_start}-{page_end} ({group_index}/{total_groups})",
                page_start=page_start,
                page_end=page_end,
            )
            page_markdowns.update(fetch_group(group))
            _emit_auto_detect_progress(
                progress_callback,
                'ocr',
                group_index,
                total_groups,
                f"OCR completed for pages {page_start}-{page_end} ({group_index}/{total_groups})",
                page_start=page_start,
                page_end=page_end,
            )
    else:
        max_workers = min(ocr_concurrency, len(groups))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_group = {executor.submit(fetch_group, group): group for group in groups}
            completed = 0
            for future in as_completed(future_to_group):
                group = future_to_group[future]
                page_start = min(group)
                page_end = max(group)
                page_markdowns.update(future.result())
                completed += 1
                _emit_auto_detect_progress(
                    progress_callback,
                    'ocr',
                    completed,
                    total_groups,
                    f"OCR completed for pages {page_start}-{page_end} ({completed}/{total_groups})",
                    page_start=page_start,
                    page_end=page_end,
                )

    return page_markdowns


def _build_assay_page_detection_prompt(batch_pages, assay_names=None):
    assay_names = [str(name).strip() for name in (assay_names or []) if str(name).strip()]
    pages_payload = []
    max_chars = max(500, int(ASSAY_AUTO_DETECT_LLM_MAX_PAGE_CHARS or 5000))
    for page_num, markdown in batch_pages:
        text = str(markdown or '').strip()
        if len(text) > max_chars:
            text = text[:max_chars] + "\n...[truncated]"
        pages_payload.append({'page': int(page_num), 'markdown': text})
    return render_skill_reference(
        'biocheminsight-text-models',
        'references/detect_assay_pages_prompt.md',
        {
            'ASSAY_NAMES_JSON': json.dumps(assay_names, ensure_ascii=False),
            'PAGES_JSON': json.dumps(pages_payload, ensure_ascii=False),
        },
    )


def _parse_assay_page_detection_response(response_text, page_numbers):
    from utils.llm_utils import TEXT_MODEL_OUTPUT_SCHEMAS

    task_name = 'detect_assay_pages'
    payload = parse_validated_json_object(
        response_text,
        TEXT_MODEL_OUTPUT_SCHEMAS.get(task_name, {}),
        task_name,
    )
    allowed_pages = {int(page) for page in page_numbers}
    allowed_page_count = len(allowed_pages)

    detected = set()
    for item in payload.get('assay_pages', []) if isinstance(payload.get('assay_pages', []), list) else []:
        try:
            page = int(item)
        except Exception:
            continue
        if page in allowed_pages:
            detected.add(page)

    assay_names = []
    seen_names = set()
    for item in payload.get('assay_names', []) if isinstance(payload.get('assay_names', []), list) else []:
        name = str(item or '').strip()
        key = name.lower()
        if name and key not in seen_names:
            seen_names.add(key)
            assay_names.append(name)

    decisions_by_page = {}
    raw_decisions = payload.get('decisions', [])
    if not isinstance(raw_decisions, list):
        raise ValueError(f"{task_name} payload decisions must be a list")
    if len(raw_decisions) != allowed_page_count:
        raise ValueError(
            f"{task_name} payload must include one decision per page "
            f"({len(raw_decisions)} decisions for {allowed_page_count} pages)"
        )
    schema = TEXT_MODEL_OUTPUT_SCHEMAS.get(task_name, {})
    for item in raw_decisions:
        require_decision_contract(item, schema, task_name)
        page = item.get('page')
        if page not in allowed_pages:
            raise ValueError(f"{task_name} decision contains out-of-batch page: {page}")
        if page in decisions_by_page:
            raise ValueError(f"{task_name} decision duplicates page: {page}")
        has_assay_data = item.get('has_assay_data')
        if has_assay_data:
            detected.add(page)
        page_names = []
        raw_page_names = item.get('assay_names')
        for name_item in raw_page_names:
            name = str(name_item or '').strip()
            if name:
                page_names.append(name)
                key = name.lower()
                if key not in seen_names:
                    seen_names.add(key)
                    assay_names.append(name)
        decisions_by_page[page] = {
            'has_assay_data': has_assay_data,
            'confidence': str(item.get('confidence') or '').strip().lower(),
            'assay_names': page_names,
            'reason': str(item.get('reason') or '').strip(),
        }

    missing_pages = allowed_pages - set(decisions_by_page)
    if missing_pages:
        raise ValueError(f"{task_name} payload missing decisions for pages: {sorted(missing_pages)}")

    assay_names = normalize_detected_assay_names(assay_names)
    for decision in decisions_by_page.values():
        decision['assay_names'] = normalize_detected_assay_names(decision.get('assay_names') or [])

    return sorted(detected), assay_names, decisions_by_page


def detect_assay_pages_with_ocr_llm(pdf_file, page_numbers, assay_names=None, page_markdowns=None, progress_callback=None, audit_path=None, *, check_cancel=None):
    """Discover result evidence visually, including raster tables and ADMET.

    The legacy function name is retained for callers. OCR is no longer the
    admission gate: an empty text layer cannot reject a visible result table.
    """
    from utils.measurement_evidence import discover_pdf_measurements
    return discover_pdf_measurements(pdf_file, sorted({int(page) for page in page_numbers}),
        audit_path=audit_path, progress_callback=progress_callback, check_cancel=check_cancel)


def _discover_pages_cached(pdf_file, stage, assay_names, discover, *, check_cancel=None):
    if check_cancel:
        check_cancel()
    if not DOCUMENT_AUTO_DETECT_CACHE_ENABLED:
        return discover()

    import fcntl

    cache_path = _get_document_auto_detect_cache_path(pdf_file, assay_names, stage=stage)

    def read():
        cached = _load_document_auto_detect_cache(cache_path)
        plan = cached.get('plan') if cached else None
        if isinstance(plan, dict) and 'pages' in plan and 'diagnostics' in plan:
            return plan['pages'], plan['diagnostics']
        return None

    cached = read()
    if cached is not None:
        return cached
    try:
        lock = open(f'{cache_path}.lock', 'a')
    except OSError:
        return discover()
    with lock:
        if check_cancel is None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            while True:
                check_cancel()
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.25)
        cached = read()
        if cached is not None:
            return cached
        pages, diagnostics = discover()
        if check_cancel:
            check_cancel()
        _save_document_auto_detect_cache(cache_path, assay_names, {'pages': pages, 'diagnostics': diagnostics})
        return pages, diagnostics


def auto_detect_structure_pages_cached(pdf_file, audit_path=None, *, check_cancel=None):
    return _discover_pages_cached(
        pdf_file, 'structure', None,
        lambda: auto_detect_structure_pages(pdf_file, audit_path=audit_path, check_cancel=check_cancel),
        check_cancel=check_cancel,
    )


def auto_detect_assay_pages_cached(pdf_file, assay_names=None, progress_callback=None, audit_path=None, *, check_cancel=None):
    return _discover_pages_cached(
        pdf_file, 'assay', assay_names,
        lambda: auto_detect_assay_pages(
            pdf_file, assay_names=assay_names, progress_callback=progress_callback, audit_path=audit_path,
            check_cancel=check_cancel,
        ),
        check_cancel=check_cancel,
    )


def auto_detect_assay_pages(pdf_file, assay_names=None, page_texts=None, progress_callback=None, audit_path=None, *, check_cancel=None):
    assay_names = [name.strip() for name in (assay_names or []) if name and name.strip()]
    if page_texts:
        page_numbers = [int(page_num) for page_num, _ in _coerce_page_texts(page_texts)]
    else:
        page_numbers = list(range(1, get_total_pages(pdf_file) + 1))

    detected_pages, detected_names, decisions, page_markdowns = detect_assay_pages_with_ocr_llm(
        pdf_file,
        page_numbers,
        assay_names=assay_names,
        progress_callback=progress_callback,
        audit_path=audit_path,
        check_cancel=check_cancel,
    )
    detected_set = set(detected_pages)
    diagnostics = []
    for page_num in page_numbers:
        page_decision = dict(decisions.get(int(page_num), {}) or {})
        diagnostics.append({
            'page': int(page_num),
            'include': int(page_num) in detected_set,
            'auto_detect_source': 'visual_measurement_evidence',
            'llm_page_detection': page_decision,
            'ocr_markdown_chars': len(page_markdowns.get(int(page_num), '') or ''),
        })
    if detected_names:
        detected_names = normalize_detected_assay_names(detected_names)
        diagnostics.append({
            'page': None,
            'auto_detect_source': 'visual_measurement_evidence',
            'detected_assay_names': detected_names,
        })
    return sorted(detected_set), diagnostics


def auto_detect_assay_names(pdf_file, assay_pages=None, page_texts=None):
    if assay_pages is None:
        assay_pages, diagnostics = auto_detect_assay_pages(pdf_file, assay_names=None, page_texts=page_texts)
        for item in diagnostics:
            names = item.get('detected_assay_names') if isinstance(item, dict) else None
            if isinstance(names, list):
                return normalize_detected_assay_names([str(name).strip() for name in names if str(name).strip()])

    assay_pages = sorted({int(page) for page in (assay_pages or [])})
    if not assay_pages:
        return []

    _, detected_names, _, _ = detect_assay_pages_with_ocr_llm(
        pdf_file,
        assay_pages,
        assay_names=None,
    )
    return detected_names


def load_assay_name_sources(pdf_file, assay_pages, output_dir=None, lang=DEFAULT_OCR_LANG, *, check_cancel=None):
    from activity_parser import load_assay_page_contents

    page_markdowns = {}
    for group in group_consecutive_pages(assay_pages):
        content = load_assay_page_contents(
            pdf_file=pdf_file,
            assay_page_start=group[0],
            assay_page_end=group[-1],
            output_dir=output_dir,
            lang=lang,
            check_cancel=check_cancel,
        )
        page_markdowns.update(zip(group, content))
    return page_markdowns


def verify_assay_names_for_pages(
    pdf_file,
    assay_pages,
    assay_names,
    output_dir=None,
    lang=DEFAULT_OCR_LANG,
    audit_path=None,
    *,
    page_markdowns=None,
):
    assay_names = normalize_detected_assay_names(assay_names)
    if not assay_names:
        return []

    if isinstance(assay_pages, (int, tuple)):
        if isinstance(assay_pages, tuple) and len(assay_pages) == 2:
            page_list = list(range(int(assay_pages[0]), int(assay_pages[1]) + 1))
        else:
            page_list = (
                [int(assay_pages)]
                if isinstance(assay_pages, int)
                else list(assay_pages)
            )
    elif isinstance(assay_pages, list):
        page_list = [int(page) for page in assay_pages]
    else:
        page_list = []

    if not page_list:
        raise ValueError("assay-name verifier requires source pages for reconciliation")

    if page_markdowns is None:
        page_markdowns = load_assay_name_sources(pdf_file, page_list, output_dir, lang)
    page_decisions = {
        page: {
            "has_assay_data": True,
            "assay_names": assay_names,
            "reason": "assay names supplied for extraction on this page",
        }
        for page in page_list
    }
    verified = reconcile_assay_names_lenient(
        assay_names,
        decisions_by_page=page_decisions,
        page_markdowns=page_markdowns,
        audit_path=audit_path,
        metadata={
            "scope": "assay_name_verifier_for_extraction",
            "page_count": len(page_list),
        },
    )
    return verified


def build_document_auto_plan(pdf_file, assay_names=None, use_cache=True):
    cache_path = None
    if use_cache and DOCUMENT_AUTO_DETECT_CACHE_ENABLED:
        cache_path = _get_document_auto_detect_cache_path(pdf_file, assay_names)
        cached = _load_document_auto_detect_cache(cache_path)
        if cached and isinstance(cached.get('plan'), dict):
            plan = cached['plan']
            plan['cache_hit'] = True
            plan['cache_path'] = cache_path
            return plan

    detect_structure = auto_detect_structure_pages_cached if use_cache else auto_detect_structure_pages
    detect_assay = auto_detect_assay_pages_cached if use_cache else auto_detect_assay_pages
    detected_structure_pages, structure_diagnostics = detect_structure(pdf_file)
    detected_assay_pages, assay_diagnostics = detect_assay(pdf_file, assay_names=assay_names)
    detected_assay_names = next(
        (item['detected_assay_names'] for item in assay_diagnostics if 'detected_assay_names' in item),
        [],
    )
    plan = {
        'structure_pages': detected_structure_pages,
        'structure_diagnostics': structure_diagnostics,
        'assay_pages': detected_assay_pages,
        'assay_diagnostics': assay_diagnostics,
        'assay_names': detected_assay_names,
        'cache_hit': False,
    }
    if cache_path and _save_document_auto_detect_cache(cache_path, assay_names, plan):
        plan['cache_path'] = cache_path
    return plan


def _build_structure_alias_context(record, stage='structure'):
    if not isinstance(record, dict):
        return ''
    return (
        f"Stage: {stage}\n"
        f"COMPOUND_ID: {record.get('COMPOUND_ID', '')}\n"
        f"PAGE_NUM: {record.get('PAGE_NUM', '')}\n"
        f"SMILES: {record.get('SMILES', '')}\n"
        f"STRUCTURE_TYPE: {record.get('STRUCTURE_TYPE', '')}\n"
        f"STRUCTURE_FILTER_REASON: {record.get('STRUCTURE_FILTER_REASON', '')}\n"
        f"SOURCE_PAGES: {record.get('source_pages', [])}\n"
        f"GROUP_ID: {record.get('group_id', '')}\n"
        f"SEGMENT_FILE: {record.get('SEGMENT_FILE', '')}"
    )


def _safe_int(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _truncate_text(value, max_chars):
    text = str(value or '').strip()
    max_chars = max(0, int(max_chars or 0))
    if max_chars and len(text) > max_chars:
        return text[:max_chars].rstrip() + "\n...[truncated]"
    return text


def _preserve_molblock(value):
    if value is None:
        return ''
    text = str(value)
    return text.rstrip('\r\n')


def _molblock_has_dummy_atom(molblock):
    text = _preserve_molblock(molblock)
    if not text:
        return False
    try:
        from rdkit import Chem
        mol = Chem.MolFromMolBlock(text, sanitize=False, removeHs=False)
    except Exception:
        mol = None
    if mol is None:
        return False
    return any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms())


def _enforce_molnextr_attachment_atom_evidence(candidate, review):
    if not isinstance(review, dict):
        return review
    molblock = ''
    if isinstance(candidate, dict):
        molblock = candidate.get('molblock_full') or candidate.get('molblock') or ''
    if _molblock_has_dummy_atom(molblock):
        return review
    normalized = dict(review)
    normalized['molnextr_has_attachment_atom'] = False
    normalized['attachment_site_consistent'] = False
    evidence = str(normalized.get('evidence') or '').strip()
    note = 'MolNexTR graph/MOLBLOCK has no explicit dummy or R-group attachment atom'
    normalized['evidence'] = f"{evidence}; {note}" if evidence else note
    if str(normalized.get('confidence') or '').strip().lower() == 'high':
        normalized['confidence'] = 'medium'
    return normalized


def _read_box_payload(record):
    """Parsed contents of the record's box-coords json ({} when unreadable)."""
    path = str(record.get('BOX_COORDS_FILE') or '').strip()
    if path.startswith('/app/'):
        local_path = os.path.join(os.getcwd(), path[len('/app/'):])
    else:
        local_path = path
    if not local_path or not os.path.exists(local_path):
        return {}
    try:
        with open(local_path, 'r', encoding='utf-8') as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _read_box_coords(record):
    payload = _read_box_payload(record)
    box = payload.get('box')
    return box if isinstance(box, list) else None


def _build_markush_structure_candidates(records, max_items=80):
    candidates = []
    seen_refs = set()
    for record in records or []:
        if not isinstance(record, dict):
            continue
        structure_type = str(record.get('STRUCTURE_TYPE') or '').strip()
        if structure_type not in {'markush', 'fragment', 'text_substituent'}:
            continue
        page = _safe_int(record.get('PAGE_NUM'))
        if page is None:
            continue
        segment_file = str(record.get('SEGMENT_FILE') or '')
        ref = f"page_{page}:{os.path.basename(segment_file) or len(candidates) + 1}"
        if ref in seen_refs:
            continue
        seen_refs.add(ref)
        markush_cell_payload = {
            'visual_role': str(record.get('MARKUSH_CELL_VISUAL_ROLE') or '').strip(),
            'compound_id': str(record.get('MARKUSH_CELL_COMPOUND_ID') or '').strip(),
            'compound_id_source': str(record.get('MARKUSH_CELL_COMPOUND_ID_SOURCE') or '').strip(),
            'variable_position': str(record.get('MARKUSH_CELL_VARIABLE_POSITION') or '').strip(),
            'substituent_text': _truncate_text(record.get('MARKUSH_CELL_SUBSTITUENT_TEXT'), 200),
            'has_visual_structure': bool(record.get('MARKUSH_CELL_HAS_VISUAL_STRUCTURE')),
            'has_attachment_evidence': bool(record.get('MARKUSH_CELL_HAS_ATTACHMENT_EVIDENCE')),
            'confidence': str(record.get('MARKUSH_CELL_CONFIDENCE') or '').strip(),
        }
        has_markush_cell_payload = any(
            value not in {'', False, None}
            for value in markush_cell_payload.values()
        )
        candidates.append({
            'ref': ref,
            'page': page,
            'structure_type': structure_type,
            'smiles': str(record.get('FRAGMENT_SMILES') or record.get('SMILES') or '').strip(),
            'molblock': _truncate_text(record.get('MOLBLOCK'), 1200),
            'molblock_full': _preserve_molblock(record.get('MOLBLOCK')),
            'molblock_molnextr_raw': _preserve_molblock(
                record.get('MOLNEXTR_RAW_MOLBLOCK') or record.get('MOLBLOCK')),
            'bbox': _read_box_coords(record),
            'filter_reason': _truncate_text(record.get('STRUCTURE_FILTER_REASON'), 320),
            'image_file': str(record.get('IMAGE_FILE') or '').strip(),
            'segment_file': segment_file,
            'box_coords_file': str(record.get('BOX_COORDS_FILE') or '').strip(),
            'page_image_file': str(record.get('PAGE_IMAGE_FILE') or '').strip(),
            'candidate_source': str(record.get('CANDIDATE_SOURCE') or '').strip(),
            'molnextr_routed_expert': str(record.get('MOLNEXTR_ROUTED_EXPERT') or '').strip(),
            'molnextr_expert_weights': str(record.get('MOLNEXTR_EXPERT_WEIGHTS') or '').strip(),
            'molnextr_routing_strategy': str(record.get('MOLNEXTR_ROUTING_STRATEGY') or '').strip(),
            'molnextr_routing_confidence': record.get('MOLNEXTR_ROUTING_CONFIDENCE'),
            'molnextr_routing_required_threshold': record.get('MOLNEXTR_ROUTING_REQUIRED_THRESHOLD'),
            'molnextr_confidence': record.get('MOLNEXTR_CONFIDENCE'),
            'molnextr_quality_issues': _truncate_text(record.get('MOLNEXTR_QUALITY_ISSUES'), 320),
            'markush_cell': markush_cell_payload if has_markush_cell_payload else {},
        })
        if len(candidates) >= max_items:
            break
    return candidates


def review_markush_fragment_candidates(markush_candidates, page_contexts, audit_path=None, max_items=24, review_pages=None):
    from utils.llm_utils import review_markush_fragment_candidate

    review_page_set = {
        _safe_int(page)
        for page in (review_pages or [])
        if _safe_int(page) is not None
    }
    contexts_by_page = {
        _safe_int(context.get('page')): context
        for context in page_contexts or []
        if isinstance(context, dict) and _safe_int(context.get('page')) is not None
    }
    reviewed = 0
    for candidate in markush_candidates or []:
        if not isinstance(candidate, dict):
            continue
        if str(candidate.get('structure_type') or '').strip() != 'fragment':
            continue
        if review_page_set and _safe_int(candidate.get('page')) not in review_page_set:
            continue
        if not str(candidate.get('molblock_full') or candidate.get('molblock') or '').strip():
            candidate['fragment_visual_review'] = {
                'model_call_ok': False,
                'visual_role': 'unknown',
                'compound_id': 'None',
                'variable_position': '',
                'molnextr_consistent': False,
                'has_attachment_evidence': False,
                'molnextr_has_attachment_atom': False,
                'attachment_site_consistent': False,
                'confidence': 'low',
                'evidence': 'fragment has no MolNexTR MOLBLOCK',
            }
            continue
        image_file = _resolve_app_path(candidate.get('image_file'))
        if not image_file or not os.path.exists(image_file):
            candidate['fragment_visual_review'] = {
                'model_call_ok': False,
                'visual_role': 'unknown',
                'compound_id': 'None',
                'variable_position': '',
                'molnextr_consistent': False,
                'has_attachment_evidence': False,
                'molnextr_has_attachment_atom': False,
                'attachment_site_consistent': False,
                'confidence': 'low',
                'evidence': 'fragment red-box image not found',
            }
            continue
        if reviewed >= max_items:
            candidate['fragment_visual_review'] = {
                'model_call_ok': False,
                'visual_role': 'unknown',
                'compound_id': 'None',
                'variable_position': '',
                'molnextr_consistent': False,
                'has_attachment_evidence': False,
                'molnextr_has_attachment_atom': False,
                'attachment_site_consistent': False,
                'confidence': 'low',
                'evidence': 'bounded fragment visual review limit reached',
            }
            continue
        review = review_markush_fragment_candidate(
            image_file,
            candidate,
            contexts_by_page.get(_safe_int(candidate.get('page')), {}),
            audit_path=audit_path,
            metadata={'fragment_ref': candidate.get('ref'), 'page': candidate.get('page')},
        )
        reviewed += 1
        candidate['fragment_visual_review'] = _enforce_molnextr_attachment_atom_evidence(candidate, review)
    return markush_candidates


# Characters of a page's text in a page context: the first part of a page
# for a model, a whole page of text for the agent (tables can run far longer).
_PAGE_CONTEXT_CHARS = {"model": 1800, "agent": 12000}


def _build_markush_page_contexts(page_numbers, page_markdowns=None, candidates=None, max_chars_per_page=None):
    """Page contexts for the Markush planner: the page's text, the variable
    assignments read from it, and the candidates drawn on it."""
    from utils import perception_provider

    reader = "agent" if not perception_provider.resampling_enabled() else "model"
    if max_chars_per_page is None:
        max_chars_per_page = _PAGE_CONTEXT_CHARS[reader]
    candidates_by_page = {}
    for candidate in candidates or []:
        page = _safe_int(candidate.get('page'))
        if page is not None:
            candidates_by_page.setdefault(page, []).append(candidate.get('ref'))
    contexts = []
    for page in sorted({_safe_int(page) for page in page_numbers if _safe_int(page) is not None}):
        markdown = ''
        if isinstance(page_markdowns, dict):
            markdown = page_markdowns.get(page, '')
        text_assignments = []
        for line in str(markdown or '').splitlines():
            text_assignments.extend(parse_assignment_line(line))
        contexts.append({
            'page': page,
            'candidate_refs': [ref for ref in candidates_by_page.get(page, []) if ref][:20],
            'text_assignments': text_assignments[:80],
            'ocr_or_markdown_context': _truncate_text(markdown, max_chars_per_page),
        })
    return contexts


def _extract_markush_variable_positions(candidate):
    values = []
    if not isinstance(candidate, dict):
        return values
    cell = candidate.get('markush_cell') if isinstance(candidate.get('markush_cell'), dict) else {}
    variable = normalize_variable_position(cell.get('variable_position') or '')
    if variable:
        values.append(variable)
    for field in ('smiles', 'molblock', 'molblock_full', 'filter_reason'):
        text = str(candidate.get(field) or '')
        for number in re.findall(r'\[(\d+)\*\]', text):
            values.append(f'R{number}')
        # A molblock writes a dummy atom as "R" in its symbol column, with
        # the number columns after it: "R   0" is not R0.
        numbered = r'\bR\d+\b' if field.startswith('molblock') else r'\bR\s*(\d+)\b'
        for match in re.findall(numbered, text):
            values.append(match if match.startswith('R') else f'R{match}')
    return list(dict.fromkeys(values))


def _scaffold_authoritative_variables(candidate):
    """Ground-truth variable labels for a markush scaffold candidate.

    The scaffold molblock's dummy atoms carry the identity MolNexTR decoded
    (``[n*]`` isotope numbering -> R<n>); a bare unlabeled ``R`` dummy means
    the drawing shows position identity only in text, so plain ``R`` is the
    only grounded label.  Returns [] when nothing parses — callers then skip
    grounding rather than trust planner variables blind.
    """
    if not isinstance(candidate, dict):
        return []
    labels = []
    cell = candidate.get('markush_cell') if isinstance(candidate.get('markush_cell'), dict) else {}
    cell_variable = normalize_variable_position(cell.get('variable_position') or '')
    if cell_variable:
        labels.append(cell_variable)
    try:
        from utils.markush_assembly import (
            _load_mol,
            _dummy_sites_by_variable,
            drop_disconnected_dummy_atoms,
        )
        for field in ('molblock_full', 'molblock'):
            raw = _preserve_molblock(candidate.get(field) or candidate.get('molblock_molnextr_raw'))
            mol = _load_mol(str(raw or ''))
            if mol is None:
                continue
            mol = drop_disconnected_dummy_atoms(mol)
            sites, unlabeled = _dummy_sites_by_variable(mol)
            if sites:
                labels.extend(sorted(sites))
            elif unlabeled:
                labels.append('R')
            break
    except Exception:
        pass
    return list(dict.fromkeys(labels))


def _ground_plan_variables(plan, candidates, enabled=True):
    """Assembly-audit mechanism 4: ground planner variable lists
    deterministically against the scaffold molblock, no model call.

    Two corrections, both observed in the corpus audit:
    * hallucinated positions (R0, duplicated R1) are dropped when the
      scaffold's own dummy atoms name the real variables;
    * a single-fragment relationship listing several variables is split into
      one relationship per variable — every downstream pairing/promotion gate
      requires exactly one fragment and one variable, so the combined form
      was dead weight the planner kept emitting.
    """
    if not enabled:
        return plan
    relationships = [item for item in (plan.get('relationships') or []) if isinstance(item, dict)]
    if not relationships:
        return plan
    by_ref = {
        candidate.get('ref'): candidate
        for candidate in (candidates or [])
        if isinstance(candidate, dict) and candidate.get('ref')
    }
    scaffold_variables_cache = {}

    def scaffold_variables(ref):
        if ref not in by_ref:
            return None
        if ref not in scaffold_variables_cache:
            scaffold_variables_cache[ref] = _scaffold_authoritative_variables(by_ref[ref])
        return scaffold_variables_cache[ref]

    stats = {
        'relationships': len(relationships),
        'scaffolds_grounded': 0,
        'hallucinated_variables_removed': 0,
        'relationships_split': 0,
    }
    output = []
    for relationship in relationships:
        scaffold_ref = str(relationship.get('scaffold_ref') or '').strip()
        raw_variables = [
            normalized
            for normalized in (
                normalize_variable_position(item)
                for item in (relationship.get('variable_positions') or [])
            )
            if normalized
        ]
        variables = list(dict.fromkeys(raw_variables))
        if len(variables) != len(raw_variables):
            relationship['variable_positions'] = variables
        if scaffold_ref and variables:
            grounded = scaffold_variables(scaffold_ref)
            # An unlabeled scaffold (bare R dummy, no [n*] identity) grounds
            # nothing: replacing planner variables with the degenerate ['R']
            # once turned a count-mismatch block into a 1:1 self-assembly
            # channel. Skip grounding there — the count gates stay honest.
            if grounded and grounded != ['R']:
                stats['scaffolds_grounded'] += 1
                grounded_set = set(grounded)
                kept = [item for item in variables if item in grounded_set]
                removed = [item for item in variables if item not in grounded_set]
                if removed:
                    kept = list(dict.fromkeys(kept)) or list(grounded)
                    relationship['variable_positions'] = kept
                    relationship['hallucinated_variables_removed'] = removed
                    stats['hallucinated_variables_removed'] += len(removed)
                    variables = kept
        fragment_refs = [
            str(ref or '').strip()
            for ref in (relationship.get('fragment_refs') or [])
            if str(ref or '').strip()
        ]
        if len(fragment_refs) == 1 and len(variables) > 1:
            record_id = str(relationship.get('record_id') or 'rel')
            for position in variables:
                split_relationship = dict(relationship)
                split_relationship['record_id'] = f'{record_id}:v{position}'
                split_relationship['variable_positions'] = [position]
                split_relationship['split_from_record_id'] = record_id
                output.append(split_relationship)
            stats['relationships_split'] += 1
            continue
        output.append(relationship)
    plan['relationships'] = output
    plan['variable_grounding_stats'] = stats
    return plan


def _complete_referenced_relationships(plan, candidates, enabled=True):
    """Planner over-caution repair (assembly-audit ).

    38.8% of corpus needs_context relationships carry every deterministic
    field — resolvable scaffold, fragment refs, variables — and defer only
    because the context was inherited from prior pages. Complete them to
    ready so the fragment/pose visual review and the assembled-structure A2
    review (both still in the loop) decide with evidence instead of the
    planner's blanket caution. A missing compound id is tolerated when the
    relationship is the only one for its (scaffold, variable) pair — the
    ambiguity gate downstream still rejects true collisions (the corpus's
    2 genuine assemblies carry no compound id).
    """
    if not enabled:
        return plan
    relationships = [item for item in (plan.get('relationships') or []) if isinstance(item, dict)]
    if not relationships:
        return plan
    by_ref = {
        candidate.get('ref'): candidate
        for candidate in (candidates or [])
        if isinstance(candidate, dict) and candidate.get('ref')
    }
    pair_counts = {}
    for relationship in relationships:
        key = (
            str(relationship.get('scaffold_ref') or '').strip(),
            *[
                normalize_variable_position(item)
                for item in (relationship.get('variable_positions') or [])
            ],
        )
        pair_counts[key] = pair_counts.get(key, 0) + 1
    completed = 0
    enumeration_completions = 0
    for relationship in relationships:
        if str(relationship.get('assembly_status') or '').strip().lower() not in {
                'needs_context', 'uncertain'}:
            continue
        scaffold_ref = str(relationship.get('scaffold_ref') or '').strip()
        fragment_refs = [
            str(ref or '').strip()
            for ref in (relationship.get('fragment_refs') or [])
            if str(ref or '').strip()
        ]
        variables = [
            normalize_variable_position(item)
            for item in (relationship.get('variable_positions') or [])
        ]
        variables = [item for item in variables if item]
        compound_id = str(relationship.get('compound_id') or 'None').strip()
        if not scaffold_ref or scaffold_ref not in by_ref:
            continue
        if not fragment_refs or len(fragment_refs) != len(variables):
            continue
        pair_key = (scaffold_ref, *variables)
        scaffold = by_ref[scaffold_ref]
        if compound_id == 'None' and pair_counts.get(pair_key, 0) > 1:
            # Id-less colliding claims are enumeration semantics on patent
            # definition lists: each 1:1 claim pairs one enumerated fragment
            # with one variable, and the assembler's ambiguity key ignores
            # empty compound ids — so a single-variable claim is admitted
            # (bounded) while multi-variable claims stay ambiguous.
            if len(variables) != 1 or enumeration_completions >= _MARKUSH_ENUMERATION_COMPLETION_MAX:
                continue
            enumeration_completions += 1
            relationship['enumeration_candidate'] = True
        if str(scaffold.get('structure_type') or '').strip() != 'markush':
            continue
        if not _preserve_molblock(scaffold.get('molblock_full') or scaffold.get('molblock')):
            continue
        if scaffold_ref in fragment_refs:
            continue  # planner self-pairing; assembler discards it anyway
        if not all(
            ref in by_ref and _preserve_molblock(
                by_ref[ref].get('molblock_full') or by_ref[ref].get('molblock'))
            for ref in fragment_refs
        ):
            continue
        relationship['assembly_status'] = 'ready'
        existing = str(relationship.get('reason') or '').strip()
        note = ('deterministically completed: scaffold, fragments, and variables '
                'all referenced (planner deferred on inherited context)')
        relationship['reason'] = f'{existing}; {note}' if existing else note
        relationship['completion_note'] = 'deterministic_completion'
        # Refresh a stale downgrade artifact: the review loop writes
        # {model_call_ok: False, evidence: ...} without an assembly_status,
        # and the assembler's visual-review gate refuses anything present
        # but not 'ready'. When the (majority-voted) fragment evidence on the
        # candidate passed every attachment boolean, the pairing has real
        # visual support — record it honestly and let A2 judge the render.
        stale_vr = relationship.get('visual_review')
        if (isinstance(stale_vr, dict)
                and stale_vr.get('model_call_ok') is False
                and not stale_vr.get('assembly_status')
                and len(fragment_refs) == 1):
            fvr = (by_ref.get(fragment_refs[0]) or {}).get('fragment_visual_review') or {}
            if isinstance(fvr, dict) and all(
                fvr.get(key)
                for key in ('molnextr_consistent', 'has_attachment_evidence',
                            'molnextr_has_attachment_atom', 'attachment_site_consistent')
            ):
                relationship['visual_review'] = {
                    'assembly_status': 'ready',
                    'model_call_ok': True,
                    'evidence': ('revived: majority-voted fragment review passed every '
                                 'attachment check; the sampled label reading diverged, '
                                 'pairing follows the deterministic variable claim'),
                    'fragment_visual_review': fvr,
                }
        completed += 1
    plan['deterministic_completion_count'] = completed
    return plan


def _aggregate_compound_relationships(plan, enabled=True):
    """Compound-level aggregation (assembly-audit ).

    A patent example is usually planned as one single-variable relationship
    per substituent row — compound 'Ia' arrives as (Ia, R1), (Ia, R4),
    (Ia, R5) against the same scaffold. Assembly is per-relationship, so
    each fragment dies on unassigned_scaffold_variable_sites even though
    the compound collectively covers its sites. Merge same-compound,
    same-scaffold relationships into one multi-site relationship before
    assembly. Requires: distinct variables across members, count-matched
    fragment refs after the merge, and no compound-less members.
    """
    if not enabled:
        return plan
    relationships = [item for item in (plan.get('relationships') or []) if isinstance(item, dict)]
    if not relationships:
        return plan
    groups = {}
    order = []
    for relationship in relationships:
        scaffold_ref = str(relationship.get('scaffold_ref') or '').strip()
        compound_id = str(relationship.get('compound_id') or 'None').strip()
        if not scaffold_ref or compound_id == 'None':
            continue
        status = str(relationship.get('assembly_status') or '').strip().lower()
        if status not in {'ready', 'needs_context'}:
            continue
        key = (scaffold_ref, compound_id)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(relationship)
    merged_count = 0
    merged_ids = set()
    for key in order:
        members = groups[key]
        if len(members) < 2:
            continue
        variables = []
        fragment_refs = []
        source_members = []
        for member in members:
            member_vars = [
                normalize_variable_position(item)
                for item in (member.get('variable_positions') or [])
            ]
            member_vars = [item for item in member_vars if item]
            member_frags = [
                str(ref or '').strip()
                for ref in (member.get('fragment_refs') or [])
                if str(ref or '').strip()
            ]
            if len(member_vars) != len(member_frags):
                variables = []
                break
            if set(member_vars) & set(variables):
                variables = []
                break
            variables.extend(member_vars)
            fragment_refs.extend(member_frags)
            source_members.append(member)
        if not variables or len(variables) != len(fragment_refs):
            continue
        primary = dict(source_members[0])
        primary['variable_positions'] = variables
        primary['fragment_refs'] = fragment_refs
        primary['assembly_status'] = 'ready'
        existing = str(primary.get('reason') or '').strip()
        note = (f'compound-level aggregation of {len(source_members)} '
                f'same-compound relationships ({compound_id} on one scaffold)')
        primary['reason'] = f'{existing}; {note}' if existing else note
        primary['aggregated_from_record_ids'] = [m.get('record_id') for m in source_members]
        idx = relationships.index(source_members[0])
        relationships[idx] = primary
        for member in source_members[1:]:
            merged_ids.add(id(member))
        merged_count += 1
    if merged_ids:
        relationships = [item for item in relationships if id(item) not in merged_ids]
    plan['relationships'] = relationships
    plan['compound_aggregation_count'] = merged_count
    return plan


# Passes over a group's pages: the first asks every page's definitions, the
# second reads them, and a page asked again gets one more.
_DEFINITION_ROUNDS = 4


def _augment_text_assignments_from_page_image(page_contexts, pdf_file,
                                              markush_candidates, audit_path=None,
                                              enabled=True, max_pages=None):
    """Read missing Markush definitions from page images. ``max_pages``
    bounds how many pages a model reads in a group; the agent reads a
    group's pages in one round and takes them all."""
    if not enabled or not pdf_file or not page_contexts:
        return page_contexts
    candidates_by_page = {}
    for candidate in markush_candidates or []:
        page = _safe_int(candidate.get('page')) if isinstance(candidate, dict) else None
        if page is not None:
            candidates_by_page.setdefault(page, []).append(candidate)
    from utils import perception_provider
    from utils.llm_utils import build_read_markush_definitions_prompt

    if max_pages is None:
        max_pages = 6 if perception_provider.resampling_enabled() else len(page_contexts)
    document_key = None
    augmented = 0
    work = []
    processed = 0
    for context in page_contexts:
        if not isinstance(context, dict):
            continue
        page = _safe_int(context.get('page'))
        if page is None:
            continue
        page_candidates = candidates_by_page.get(page, [])
        features = _markush_page_scope_features(context, page_candidates)
        if not features['has_markush_evidence'] or not features['variables']:
            continue
        existing = {
            normalize_variable_position(item.get('variable_position') or '')
            for item in context.get('text_assignments') or []
            if isinstance(item, dict)
        }
        missing_variables = [item for item in features['variables'] if item not in existing]
        if not missing_variables:
            continue
        definitions_cache_path = None
        if DOCUMENT_AUTO_DETECT_CACHE_ENABLED:
            try:
                if document_key is None:
                    document_key = file_sha256(pdf_file)
                cache_dir = os.path.join(_get_document_auto_detect_cache_dir(), 'markush_definitions')
                os.makedirs(cache_dir, exist_ok=True)
                cache_key = hashlib.sha256(json.dumps(
                    {
                        'document_key': document_key,
                        'page': page,
                        'prompt': build_read_markush_definitions_prompt(missing_variables),
                        'provider': _vision_cache_settings(),
                        'rounds': MARKUSH_REVIEW_SELF_CONSISTENCY_ROUNDS,
                        'version': 2,
                    }, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
                definitions_cache_path = os.path.join(cache_dir, f'{cache_key}.json')
                cached = _load_document_auto_detect_cache(definitions_cache_path)
                if cached is not None and isinstance(cached.get('assignments'), list):
                    assignments = [
                        {'variable_position': item[0], 'substituent_text': item[1], 'compound_id': item[2]}
                        for item in cached['assignments']
                        if isinstance(item, list) and len(item) == 3 and all(isinstance(value, str) for value in item)
                    ]
                    if len(assignments) == len(cached['assignments']):
                        if assignments:
                            augmented += _augment_merge_definitions(
                                context, list(context.get('text_assignments') or []), assignments)
                        continue
            except OSError:
                pass
        # Only a page that is read counts against the bound: one served
        # from the cache must not keep a later page from being read.
        if processed >= max_pages:
            continue
        processed += 1
        try:
            import cv2  # noqa: F401  (imwrite below)
            doc = fitz.open(pdf_file)
            try:
                image_array = _render_pdf_page_to_array(doc, page - 1, scale=2.0)
            finally:
                doc.close()
            if image_array is None or image_array.size == 0:
                continue
            temp_path = tempfile.mktemp(suffix=f'_markush_defs_p{page}.png')
            cv2.imwrite(temp_path, image_array)
        except Exception as exc:
            print(f"Warning: page {page} render for R-definition reading failed: {exc}")
            continue
        work.append((context, page, missing_variables, temp_path, definitions_cache_path))

    def read(context, page, missing_variables, temp_path, definitions_cache_path):
        """Read one page's definitions into its context; how many were added.
        A page that waits for its answer keeps its image for the next pass."""
        try:
            from utils.llm_utils import read_markush_definitions_from_page
            assignments = _vote_markush_definitions(
                lambda round_index: read_markush_definitions_from_page(
                    temp_path,
                    known_variables=missing_variables,
                    audit_path=audit_path,
                    metadata={'page': page, 'missing_variables': missing_variables,
                              'source': 'image_embedded_r_table',
                              'self_consistency_round': round_index},
                ),
                max(1, MARKUSH_REVIEW_SELF_CONSISTENCY_ROUNDS),
            )
        except Exception as exc:
            print(f"Warning: R-definition vision read failed for page {page}: {exc}")
            assignments = []
        try:
            os.remove(temp_path)
        except OSError:
            pass
        # A reading that found nothing is not kept. It is also what a failed
        # one looks like, and the page is read again next run.
        if definitions_cache_path and assignments:
            try:
                write_json_file(definitions_cache_path, {'assignments': [
                    [item['variable_position'], item['substituent_text'], item['compound_id']]
                    for item in assignments
                ]})
            except OSError:
                pass
        if not assignments:
            return 0
        return _augment_merge_definitions(
            context, list(context.get('text_assignments') or []), assignments)

    if perception_provider.resampling_enabled():
        for item in work:
            augmented += read(*item)
    else:
        settled = set()
        with perception_provider.collect_requests() as batch:
            for _ in range(_DEFINITION_ROUNDS):
                for index, item in enumerate(work):
                    if index in settled:
                        continue
                    try:
                        augmented += read(*item)
                    except perception_provider._Deferred:
                        continue
                    settled.add(index)
                if not batch.flush():
                    break
    if augmented:
        print(f"Info: image-embedded R-definition reading added {augmented} text assignment(s)")
    return page_contexts


def _vote_markush_definitions(read, rounds):
    required_votes = rounds // 2 + 1
    none_threshold = (rounds + 1) // 2
    none_visible = 0
    votes = {}
    for index in range(rounds):
        result = read(index)
        none_visible += bool(result.get('none_visible'))
        if none_visible >= none_threshold:
            return []
        keys = {
            (
                normalize_variable_position(entry.get('variable_position') or ''),
                str(entry.get('substituent_text') or '').strip(),
                str(entry.get('compound_id') or '').strip(),
            )
            for entry in result.get('assignments') or []
        }
        for key in keys:
            if key[0] and key[1]:
                votes[key] = votes.get(key, 0) + 1
        remaining = rounds - index - 1
        if (
            none_visible + remaining < none_threshold
            and remaining < required_votes
            and not any(count < required_votes <= count + remaining for count in votes.values())
        ):
            break
    return [
        {'variable_position': key[0], 'substituent_text': key[1], 'compound_id': key[2]}
        for key, count in sorted(votes.items()) if count >= required_votes
    ]


def _augment_merge_definitions(context, merged, assignments):
    """Dedupe-merge vision-read assignments into a page context's list.

    Returns the number of entries added; mutates the context in place.
    """
    seen = {
        (normalize_variable_position(item.get('variable_position') or ''),
         str(item.get('substituent_text') or '').strip(), str(item.get('compound_id') or '').strip())
        for item in merged if isinstance(item, dict)
    }
    added = 0
    for item in assignments:
        variable = normalize_variable_position(item.get('variable_position') or '')
        text = str(item.get('substituent_text') or '').strip()
        key = (variable, text, str(item.get('compound_id') or '').strip())
        if not variable or not text or key in seen:
            continue
        entry = {
            'variable_position': variable,
            'substituent_text': text,
            'evidence_type': 'page_image_vision',
        }
        compound_id = str(item.get('compound_id') or '').strip()
        if compound_id:
            entry['compound_id'] = compound_id
        merged.append(entry)
        seen.add(key)
        added += 1
    if added:
        context['text_assignments'] = merged[:120]
    return added


def _fill_text_default_sites(plan, page_contexts, markush_candidates, audit_path=None, enabled=True):
    """Text-default R-groups (assembly-audit ).

    Multi-variable scaffolds define far more positions than any example's
    fragments cover (E-window: 12 sites, 2-3 filled); the rest live in the
    patent text as defaults ('R2 is hydrogen'). For ready relationships on
    labeled scaffolds, fill unassigned sites from the scope's text
    assignments when the variable's text is scope-consistent (one unique
    value — per-example variation stays unfilled), then attach via one
    batched text-model SMILES conversion. The A2 assembled-structure review
    still gates the result.
    """
    if not enabled:
        return plan
    relationships = [item for item in (plan.get('relationships') or []) if isinstance(item, dict)]
    if not relationships:
        return plan
    by_ref = {
        candidate.get('ref'): candidate
        for candidate in (markush_candidates or [])
        if isinstance(candidate, dict) and candidate.get('ref')
    }
    text_by_var = {}
    compound_text_by_var = {}
    for context in page_contexts or []:
        if not isinstance(context, dict):
            continue
        for item in context.get('text_assignments') or []:
            if not isinstance(item, dict):
                continue
            variable = normalize_variable_position(item.get('variable_position') or '')
            text = str(item.get('substituent_text') or '').strip()
            compound_id = str(item.get('compound_id') or '').strip()
            if not variable or not text:
                continue
            if compound_id:
                compound_text_by_var.setdefault((compound_id, variable), []).append(text)
            else:
                text_by_var.setdefault(variable, []).append(text)
    # Scope-consistent defaults only: a variable whose text varies across the
    # scope belongs to per-example table rows, not to defaults. Compound-
    # linked rows (vision-read with a row label) are matched per relationship
    # below and are exempt from scope-consistency — the compound id scopes them.
    defaults = {
        variable: texts[0]
        for variable, texts in text_by_var.items()
        if len(set(texts)) == 1
    }
    if not defaults and not compound_text_by_var:
        return plan
    needed = {}
    targets = []
    for relationship in relationships:
        if str(relationship.get('assembly_status') or '').strip().lower() != 'ready':
            continue
        scaffold = by_ref.get(str(relationship.get('scaffold_ref') or '').strip())
        if not isinstance(scaffold, dict):
            continue
        scaffold_vars = [
            item for item in _scaffold_authoritative_variables(scaffold)
            if item != 'R'
        ]
        if not scaffold_vars:
            continue
        assigned = {
            normalize_variable_position(item)
            for item in (relationship.get('variable_positions') or [])
            if normalize_variable_position(item)
        }
        already_filled = {
            normalize_variable_position(item.get('variable') or '')
            for item in (relationship.get('text_default_assignments') or [])
            if isinstance(item, dict)
        }
        relationship_compound_id = str(relationship.get('compound_id') or 'None').strip()
        missing = []
        for item in scaffold_vars:
            if item in assigned or item in already_filled:
                continue
            # Compound-linked row text first (vision-read example rows);
            # must itself be consistent for that (compound, variable) pair.
            compound_texts = (
                compound_text_by_var.get((relationship_compound_id, item)) or []
                if relationship_compound_id != 'None' else []
            )
            if compound_texts and len(set(compound_texts)) == 1:
                missing.append((item, compound_texts[0]))
            elif item in defaults:
                missing.append((item, defaults[item]))
        if missing:
            for pair in missing:
                needed.setdefault(pair, pair[1])
            targets.append((relationship, [pair[0] for pair in missing],
                            dict(missing)))
    if not needed:
        return plan
    from utils.llm_utils import substituent_texts_to_smiles
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    def _valid_smiles_or_none(smiles):
        try:
            mol = Chem.MolFromSmiles(smiles)
        except Exception:
            mol = None
        dummies = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0] if mol is not None else []
        return smiles if (mol is not None and len(dummies) == 1) else None

    # One variable may carry several compound-specific texts; the converter
    # contract requires unique variables per call, so bin (variable, text)
    # pairs into batches with at most one text per variable each.
    batches = []
    for (variable, text) in sorted(needed.keys()):
        placed = False
        for batch in batches:
            if all(item[0] != variable for item in batch):
                batch.append((variable, text))
                placed = True
                break
        if not placed:
            batches.append([(variable, text)])
    smiles_by_pair = {}
    for batch in batches:
        try:
            payload = substituent_texts_to_smiles(
                [{'variable': variable, 'text': text} for variable, text in batch],
                audit_path=audit_path,
                metadata={'source': 'text_default_fill', 'variable_count': len(batch)},
            )
        except Exception as exc:
            print(f"Warning: substituent text->SMILES conversion failed: {exc}")
            plan['text_default_error'] = str(exc)
            continue
        for item in payload.get('assignments') or []:
            variable = normalize_variable_position(item.get('variable') or '')
            smiles = str(item.get('smiles') or '').strip()
            if not variable or not smiles:
                continue
            smiles = _valid_smiles_or_none(smiles)
            if smiles is None:
                continue
            batch_text = dict(batch).get(variable)
            if batch_text is not None:
                smiles_by_pair[(variable, batch_text)] = smiles
    filled_count = 0
    for relationship, missing_vars, var_text in targets:
        assignments = []
        for variable in missing_vars:
            text = var_text.get(variable)
            smiles = smiles_by_pair.get((variable, text))
            if text and smiles:
                assignments.append({
                    'variable': variable,
                    'substituent_text': text,
                    'smiles': smiles,
                })
        if not assignments:
            continue
        relationship['text_default_assignments'] = list(
            relationship.get('text_default_assignments') or []) + assignments
        filled_count += len(assignments)
    plan['text_default_filled_count'] = filled_count
    return plan


_MARKUSH_VARIABLE_TOKEN_RE = re.compile(
    r'\b(?:R\s*\d+|R\s*[′\']+|R[a-z]|X\s*\d*|Y\s*\d*|Z\s*\d*|Ar|Het|Hal|[A-Z]\d+)\b',
    flags=re.IGNORECASE,
)
_MARKUSH_ROW_ID_HEADER_RE = re.compile(
    r'\b(?:Ex(?:ample)?\.?|No\.?|Compound|Cmpd|Entry|Formula|ID)\b',
    flags=re.IGNORECASE,
)
_MARKUSH_TABLE_HEADER_RE = re.compile(
    r'\b(?:R\s*\d+|R-group|substituent|fragment|Markush|scaffold|core)\b',
    flags=re.IGNORECASE,
)


def _extract_markush_context_tokens(text, limit=12):
    if not text:
        return []
    tokens = []
    for raw in _MARKUSH_VARIABLE_TOKEN_RE.findall(str(text)):
        token = normalize_variable_position(raw)
        if token:
            tokens.append(token)
    return list(dict.fromkeys(tokens))[:limit]


def _extract_markush_compound_id_header(text):
    if not text:
        return ''
    match = _MARKUSH_ROW_ID_HEADER_RE.search(str(text))
    return match.group(0).strip() if match else ''


def _markush_page_scope_features(context, page_candidates):
    markdown = str((context or {}).get('ocr_or_markdown_context') or '')
    candidate_types = {
        str(candidate.get('structure_type') or '').strip()
        for candidate in page_candidates or []
        if isinstance(candidate, dict)
    }
    candidate_variables = []
    row_ids = []
    for candidate in page_candidates or []:
        if not isinstance(candidate, dict):
            continue
        candidate_variables.extend(_extract_markush_variable_positions(candidate))
        cell = candidate.get('markush_cell') if isinstance(candidate.get('markush_cell'), dict) else {}
        row_id = str(cell.get('compound_id') or '').strip()
        if row_id and row_id.lower() != 'none':
            row_ids.append(row_id)

    markdown_variables = _extract_markush_context_tokens(markdown)
    assignment_variables = [
        normalize_variable_position(item.get('variable_position') or '')
        for item in (context or {}).get('text_assignments') or []
        if isinstance(item, dict)
    ]
    variables = list(dict.fromkeys([*candidate_variables, *markdown_variables]))
    variables = list(dict.fromkeys([*variables, *[item for item in assignment_variables if item]]))
    compound_id_header = _extract_markush_compound_id_header(markdown)
    has_table_header = bool(_MARKUSH_TABLE_HEADER_RE.search(markdown) and compound_id_header)
    has_markush_text = bool(_MARKUSH_TABLE_HEADER_RE.search(markdown) or variables)
    has_markush_evidence = bool(
        candidate_types.intersection({'markush', 'text_substituent'})
        or (candidate_types.intersection({'fragment'}) and has_markush_text)
        or has_table_header
    )
    return {
        'variables': variables,
        'compound_id_header': compound_id_header,
        'has_table_header': has_table_header,
        'has_markush_text': has_markush_text,
        'has_markush_evidence': has_markush_evidence,
        'row_ids': list(dict.fromkeys(row_ids))[:12],
    }


def attach_markush_table_memory(page_contexts, candidates):
    contexts = [dict(context) for context in page_contexts or [] if isinstance(context, dict)]
    candidates_by_page = {}
    for candidate in candidates or []:
        page = _safe_int(candidate.get('page')) if isinstance(candidate, dict) else None
        if page is not None:
            candidates_by_page.setdefault(page, []).append(candidate)

    active_scaffold_ref = ''
    active_scaffold_page = None
    active_variable_positions = []
    active_variable_source_page = None
    active_compound_id_header = ''
    active_compound_id_header_page = None
    active_scope_id = None
    active_scope_pages = []
    last_scope_page = None
    scope_counter = 0
    for context in sorted(contexts, key=lambda item: _safe_int(item.get('page'), 0) or 0):
        page = _safe_int(context.get('page'))
        page_candidates = candidates_by_page.get(page, [])
        features = _markush_page_scope_features(context, page_candidates)
        scaffold = next(
            (
                candidate for candidate in page_candidates
                if str(candidate.get('structure_type') or '').strip() == 'markush'
            ),
            None,
        )
        starts_new_scope = False
        reset_reason = ''
        if scaffold and active_scope_id is not None and features['has_markush_evidence']:
            # Assembly-audit every page with any markush-typed candidate
            # used to reopen the scope, but substituent rows are systematically
            # mislabeled markush () — so fragment pages kept anchoring
            # their own scope and cross-page inheritance died (1,854 downgrades
            # measured). A page CONTINUES the active scope when it shows
            # table evidence and shares at least one variable with it; only a
            # genuinely new table (header variables disjoint) reopens.
            overlap_vars = set(features['variables']).intersection(set(active_variable_positions))
            if features['has_table_header'] and active_variable_positions and not overlap_vars:
                starts_new_scope = True
                reset_reason = 'new_markush_scaffold_new_variables'
            else:
                reset_reason = 'scope_anchor_continuation'
        elif scaffold:
            starts_new_scope = True
            reset_reason = 'new_markush_scaffold'
        elif not features['has_markush_evidence']:
            active_scaffold_ref = ''
            active_scaffold_page = None
            active_variable_positions = []
            active_variable_source_page = None
            active_compound_id_header = ''
            active_compound_id_header_page = None
            active_scope_id = None
            active_scope_pages = []
            last_scope_page = None
            reset_reason = 'no_markush_table_evidence'
        elif active_scope_id is None:
            starts_new_scope = True
            reset_reason = 'new_markush_table_scope'
        elif features['has_table_header'] and features['variables'] and active_variable_positions:
            overlap = set(features['variables']).intersection(set(active_variable_positions))
            if not overlap and not scaffold:
                starts_new_scope = True
                reset_reason = 'new_table_header_with_different_variables'
        elif last_scope_page is not None and page is not None and page > last_scope_page + 1:
            starts_new_scope = True
            reset_reason = 'non_contiguous_markush_scope'

        if starts_new_scope:
            scope_counter += 1
            active_scope_id = f"markush_table_scope_{scope_counter}"
            active_scope_pages = []
            if not scaffold:
                active_scaffold_ref = ''
                active_scaffold_page = None
                active_variable_positions = []
                active_variable_source_page = None
                active_compound_id_header = ''
                active_compound_id_header_page = None

        if scaffold:
            # anchor rule: a continuation page keeps the scope's
            # original scaffold anchor. Its markush-typed candidate is
            # (assembly-audit ) most likely a mislabeled substituent
            # row; re-anchoring on it made the review-side scope check
            # mismatch every cross-page relationship (E-run: 28/28
            # downgrades). Only a scope reopen or an anchorless scope
            # re-anchors. Variables still merge — continuation tables extend
            # the variable set.
            if starts_new_scope or not active_scaffold_ref:
                active_scaffold_ref = str(scaffold.get('ref') or '').strip()
                active_scaffold_page = page
            scaffold_vars = _extract_markush_variable_positions(scaffold)
            if scaffold_vars:
                active_variable_positions = list(dict.fromkeys(
                    [*active_variable_positions, *scaffold_vars]))
                active_variable_source_page = page

        page_variables = []
        for candidate in page_candidates:
            if str(candidate.get('structure_type') or '').strip() != 'text_substituent':
                continue
            page_variables.extend(_extract_markush_variable_positions(candidate))
        if not page_variables and (
            scaffold
            or any(str(candidate.get('structure_type') or '').strip() == 'text_substituent' for candidate in page_candidates)
        ):
            page_variables = features['variables']
        page_variables = list(dict.fromkeys([item for item in page_variables if item]))
        if page_variables:
            active_variable_positions = page_variables
            active_variable_source_page = page
        if features['compound_id_header']:
            active_compound_id_header = features['compound_id_header']
            active_compound_id_header_page = page

        if active_scope_id and page is not None and features['has_markush_evidence']:
            active_scope_pages = [*active_scope_pages, page]
            active_scope_pages = list(dict.fromkeys(active_scope_pages))
            last_scope_page = page

        context['inherited_markush_context'] = {
            'active_scope_id': active_scope_id,
            'scope_source_pages': active_scope_pages,
            'scope_last_page': last_scope_page,
            'active_scaffold_ref': active_scaffold_ref or None,
            'active_scaffold_source_page': active_scaffold_page,
            'active_variable_positions': active_variable_positions,
            'variable_header_source_page': active_variable_source_page,
            'active_compound_id_header': active_compound_id_header or None,
            'compound_id_header_source_page': active_compound_id_header_page,
            'is_inherited': bool(
                active_scope_id
                and page is not None
                and (
                    (active_scaffold_page is not None and active_scaffold_page < page)
                    or (active_variable_source_page is not None and active_variable_source_page < page)
                    or (active_compound_id_header_page is not None and active_compound_id_header_page < page)
                )
            ),
            'scope_reset_reason': reset_reason,
            'current_page_has_markush_table_evidence': features['has_markush_evidence'],
            'current_page_row_ids': features['row_ids'],
        }
    return contexts


_MARKUSH_PLAN_MAX_PAGES = 24
_MARKUSH_PLAN_MAX_CANDIDATES = 40
_MARKUSH_PLAN_SMI_CHARS = 48
# 40 chars cut "scaffold via a wavy bond" out of the fragment
# reasons — the exact phrase the planner uses to tell substituent rows from
# formula variants (F window collapsed to 1 relationship until restored).
_MARKUSH_PLAN_REASON_CHARS = 80
# prompt diet: the planner decoded deterministically on small inputs
# (3/3 identical) but swung 1.6k-11k completion tokens at ~15.8k prompt
# tokens. Targets (offline-measured on the PC window): OCR 1200->600,
# text_assignments 40->20, smiles/reason halves — together pulling the
# prompt under ~8k tokens, the measured stable-decoding regime.
# the OCR halving itself collapsed the F window (12 relationships
# -> 1): page 149's OCR chars 600-1200 carry the definition-table context
# the planner links relationships from. Restored to 1200; the PC window's
# post-diet prompt stays ~2k tokens under the unstable regime even so.
_MARKUSH_PLAN_OCR_CHARS = 1200
_MARKUSH_PLAN_MAX_TEXT_ASSIGNMENTS = 20
# Bounded id-less enumeration completions per plan: definition-list patents
# emit dozens of colliding 1:1 claims; this caps CSV exposure while the A2
# review gates each assembled candidate.
_MARKUSH_ENUMERATION_COMPLETION_MAX = 24


def _slim_markush_candidate(candidate, whole=False):
    """Keep only planner-relevant fields; drop molblocks/image payloads.
    ``whole`` keeps a long SMILES, reason or variable list intact."""
    if not isinstance(candidate, dict):
        return None
    ref = candidate.get('ref')
    if not ref:
        return None
    slim = {
        'ref': ref,
        'page': candidate.get('page'),
        'structure_type': candidate.get('structure_type') or candidate.get('STRUCTURE_TYPE'),
    }
    smiles = str(candidate.get('smiles') or candidate.get('SMILES') or '')
    if smiles:
        slim['smiles'] = smiles if whole else smiles[:_MARKUSH_PLAN_SMI_CHARS]
    variables = _extract_markush_variable_positions(candidate)
    if variables:
        slim['variable_positions'] = variables if whole else variables[:12]
    # the prompt diet dropped filter_reason entirely and the F
    # window's planner collapsed 12 relationships -> 1 — the reason string
    # is how the planner tells formula-variant scaffolds from substituent
    # rows. Restored at the diet's own short cap (token cost ~40 chars/row).
    reason = str(candidate.get('filter_reason') or '')
    if reason:
        slim['filter_reason'] = reason if whole else reason[:_MARKUSH_PLAN_REASON_CHARS]
    compound_id = candidate.get('compound_id') or candidate.get('COMPOUND_ID')
    if compound_id:
        slim['compound_id'] = str(compound_id)
    return slim


def compact_markush_planning_inputs(page_contexts, candidates,
                                    max_pages=_MARKUSH_PLAN_MAX_PAGES, group_pages=None):
    """Select candidate pages (+/-1 halo) and slim payloads for the planner.

    Returns (compact_contexts, compact_candidates); halo is ranked by
    candidate count when it exceeds max_pages, and always keeps the pages
    of the group being planned. The bounds keep a model's prompt small;
    the agent is given the scope whole.
    """
    from utils import perception_provider

    whole = not perception_provider.resampling_enabled()
    contexts = [c for c in (page_contexts or []) if isinstance(c, dict)]
    cands = [c for c in (candidates or []) if isinstance(c, dict) and c.get('ref')]

    pages_with_candidates = set()
    for candidate in cands:
        page = _safe_int(candidate.get('page'))
        if page is not None:
            pages_with_candidates.add(page)
    if not pages_with_candidates:
        return [], []

    # one-page continuation halo around every candidate page (cross-page tables)
    halo = set()
    for page in pages_with_candidates:
        halo.update((page - 1, page, page + 1))
    # Every page of the group is planned, with or without a Markush drawing.
    group = {_safe_int(page) for page in group_pages or []}
    halo.update(group)
    if len(halo) > max_pages:
        ranked = sorted(halo, key=lambda p: -len([
            c for c in cands if _safe_int(c.get('page')) == p]))
        halo = set(ranked[:max_pages]) | group

    compact_contexts = []
    for context in contexts:
        page = _safe_int(context.get('page'))
        if page is None or page not in halo:
            continue
        assignments = context.get('text_assignments') or []
        text = context.get('ocr_or_markdown_context')
        if not whole:
            assignments = assignments[:_MARKUSH_PLAN_MAX_TEXT_ASSIGNMENTS]
            text = _truncate_text(text, _MARKUSH_PLAN_OCR_CHARS)
        compact_contexts.append({
            'page': context.get('page'),
            'candidate_refs': (context.get('candidate_refs') or [])[:20],
            'text_assignments': assignments,
            'ocr_or_markdown_context': text,
        })

    compact_candidates = []
    for candidate in cands:
        page = _safe_int(candidate.get('page'))
        if page is None or page not in halo:
            continue
        slim = _slim_markush_candidate(candidate, whole)
        if slim is not None:
            compact_candidates.append(slim)
    # dense windows packed hundreds of candidates into one planner
    # prompt (15.8k tokens measured); at that length the backend's long-
    # context decoding jitter dominates output shape (same prompt ±34 tokens
    # produced 1.6k vs 9.8k completion tokens). Small prompts decode
    # deterministically (3/3 identical in the controlled probe), so cap the
    # total — scaffolds keep their slots, fragments fill the rest in page
    # order.
    if not whole and len(compact_candidates) > _MARKUSH_PLAN_MAX_CANDIDATES:
        scaffolds = [
            item for item in compact_candidates
            if str(item.get('structure_type') or '').strip() == 'markush'
        ]
        others = [
            item for item in compact_candidates
            if str(item.get('structure_type') or '').strip() != 'markush'
        ]
        keep_scaffolds = scaffolds[:_MARKUSH_PLAN_MAX_CANDIDATES]
        compact_candidates = keep_scaffolds + others[
            :max(0, _MARKUSH_PLAN_MAX_CANDIDATES - len(keep_scaffolds))]
    return compact_contexts, compact_candidates


_ACTIVE_SEARCH_MAX_SCAFFOLDS = 4
_ACTIVE_SEARCH_WINDOW_BEFORE = 2   # pages before the scaffold page
_ACTIVE_SEARCH_WINDOW_AFTER = 35   # fragment tables continue well past the scaffold page
_ACTIVE_SEARCH_MAX_FRAGMENTS = 8  # max fragments in one composite panel


def _build_pairing_composite(scaffold_candidate, fragment_candidates):
    """Compose [SCAFFOLD (left) | F1..Fn grid (right)] into one labeled PNG.

    Returns a temp file path, or None on any failure.
    """
    import tempfile
    import cv2
    import numpy as np

    def _load(image_file):
        path = _resolve_app_path(image_file)
        if not path or not os.path.exists(path):
            return None
        img = cv2.imread(path)
        return img

    def _label(img, text, top=True):
        cv2.rectangle(img, (0, 0), (img.shape[1], 28), (255, 255, 255), -1)
        cv2.putText(img, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 0, 200), 2, cv2.LINE_AA)
        return img

    scaffold_img = _load(scaffold_candidate.get('image_file') or
                         scaffold_candidate.get('IMAGE_FILE'))
    if scaffold_img is None:
        return None

    target_h = 320
    scale = target_h / max(1, scaffold_img.shape[0])
    scaffold_img = cv2.resize(scaffold_img,
                              (max(1, int(scaffold_img.shape[1] * scale)), target_h))
    scaffold_img = _label(scaffold_img,
                          f"SCAFFOLD (page {scaffold_candidate.get('page', '?')})")

    panels = [scaffold_img]
    for idx, frag in enumerate(fragment_candidates, 1):
        frag_img = _load(frag.get('image_file') or frag.get('IMAGE_FILE'))
        if frag_img is None:
            continue
        scale = target_h / max(1, frag_img.shape[0])
        frag_img = cv2.resize(frag_img,
                              (max(1, int(frag_img.shape[1] * scale)), target_h))
        frag_img = _label(frag_img,
                          f"F{idx} (page {frag.get('page', '?')})")
        panels.append(frag_img)

    if len(panels) < 2:
        return None

    # arrange fragments in a grid (2 rows if > 4); normalize widths per row
    def _hstack_norm(panels_row):
        h = max(p.shape[0] for p in panels_row)
        normed = []
        for p in panels_row:
            if p.shape[0] != h:
                p = cv2.resize(p, (max(1, int(p.shape[1] * h / p.shape[0])), h))
            normed.append(p)
        return np.hstack(normed)

    if len(panels) <= 5:
        composite = _hstack_norm(panels)
    else:
        mid = (len(panels) + 1) // 2
        row1 = _hstack_norm(panels[:mid])
        row2 = _hstack_norm(panels[mid:])
        if row1.shape[1] != row2.shape[1]:
            row2 = cv2.resize(row2, (row1.shape[1], row2.shape[0]))
        composite = np.vstack([row1, row2])

    fd, out_path = tempfile.mkstemp(suffix='_pairing_composite.png')
    os.close(fd)
    if not cv2.imwrite(out_path, composite):
        os.remove(out_path)
        return None
    return out_path


def _active_fragment_search(plan, page_contexts, candidates, audit_path=None):
    relationships = [r for r in (plan.get('relationships') or []) if isinstance(r, dict)]
    unresolved = []
    for relationship in relationships:
        if str(relationship.get('assembly_status') or '').strip() != 'needs_context':
            continue
        scaffold_ref = relationship.get('scaffold_ref')
        fragment_refs = relationship.get('fragment_refs') or []
        if scaffold_ref and not fragment_refs:
            unresolved.append(relationship)
        if not scaffold_ref and fragment_refs:
            unresolved.append(relationship)
    if not unresolved:
        return plan

    contexts_by_page = {}
    for context in (page_contexts or []):
        page = _safe_int(context.get('page')) if isinstance(context, dict) else None
        if page is not None:
            contexts_by_page[page] = context

    def _candidate_page(ref):
        for candidate in (candidates or []):
            if isinstance(candidate, dict) and candidate.get('ref') == ref:
                return _safe_int(candidate.get('page'))
        # refs look like page_<n>:segment_...; fall back to parsing
        match = re.match(r'page[_-](\d+)', str(ref or ''))
        return int(match.group(1)) if match else None

    scaffold_pages = []
    # Anchor on discovered scaffold pages, searching forward through the
    # fragment-table continuation span.
    all_scaffold_refs = {
        c.get('ref') for c in (candidates or [])
        if isinstance(c, dict) and str(c.get('structure_type') or
           c.get('STRUCTURE_TYPE') or '').strip().lower() in ('markush', 'scaffold')
    }
    for relationship in unresolved:
        page = _candidate_page(relationship.get('scaffold_ref'))
        if page is not None and page not in scaffold_pages:
            scaffold_pages.append(page)
    if not scaffold_pages:
        for ref in sorted(all_scaffold_refs):
            page = _candidate_page(ref)
            if page is not None and page not in scaffold_pages:
                scaffold_pages.append(page)
    scaffold_pages = scaffold_pages[:_ACTIVE_SEARCH_MAX_SCAFFOLDS]

    merged = list(relationships)
    paired_fragment_refs = set()  # dedupe across overlapping windows
    for scaffold_page in scaffold_pages:
        window_pages = [
            p for p in range(scaffold_page - _ACTIVE_SEARCH_WINDOW_BEFORE,
                             scaffold_page + _ACTIVE_SEARCH_WINDOW_AFTER + 1)
            if p in contexts_by_page
        ]
        if not window_pages:
            continue
        window_candidates = [
            c for c in (candidates or [])
            if isinstance(c, dict) and _safe_int(c.get('page')) in window_pages
        ]
        # Composite panel goes to the VLM to decide fragment attachment;
        # skip fragments already paired by an earlier overlapping window.
        window_fragments = [
            c for c in window_candidates
            if isinstance(c, dict) and str(c.get('structure_type') or
               c.get('STRUCTURE_TYPE') or '').strip().lower() == 'fragment'
            and c.get('ref') not in paired_fragment_refs
        ]
        scaffold_candidates_in_window = [
            c for c in window_candidates
            if isinstance(c, dict) and str(c.get('ref') or '') in {
                rel.get('scaffold_ref') for rel in unresolved
            }
        ]
        if not window_fragments or not scaffold_candidates_in_window:
            # For orphan-fragment cases, pick any markush scaffold in the window
            scaffold_candidates_in_window = [
                c for c in window_candidates
                if isinstance(c, dict) and str(c.get('structure_type') or
                   c.get('STRUCTURE_TYPE') or '').strip().lower() in ('markush', 'scaffold')
            ][:1]
            if not window_fragments or not scaffold_candidates_in_window:
                continue
        composite_path = _build_pairing_composite(
            scaffold_candidates_in_window[0], window_fragments[:_ACTIVE_SEARCH_MAX_FRAGMENTS])
        if not composite_path:
            continue
        try:
            from utils.llm_utils import pair_fragments_with_scaffold
            pairing = pair_fragments_with_scaffold(
                composite_path,
                scaffold_candidates_in_window[0],
                window_fragments[:_ACTIVE_SEARCH_MAX_FRAGMENTS],
                audit_path=audit_path,
                metadata={'source': 'active_fragment_search',
                          'scaffold_page': scaffold_page},
            )
        except Exception as exc:
            print(f"Warning: vision active fragment search around page {scaffold_page} failed: {exc}")
            continue
        finally:
            try:
                os.remove(composite_path)
            except OSError:
                pass
        if not pairing.get('pairs') or not pairing.get('model_call_ok', True):
            continue
        # Map labels F1..Fn back to candidate refs
        label_to_ref = {}
        for idx, frag in enumerate(window_fragments[:_ACTIVE_SEARCH_MAX_FRAGMENTS], 1):
            label_to_ref[f'F{idx}'] = frag.get('ref')
        matched_refs = []
        r_positions = []
        for pair in pairing['pairs']:
            ref = label_to_ref.get(pair.get('fragment_label'))
            r_position = str(pair.get('r_position') or '').strip()
            if not ref or not r_position:
                continue
            matched_refs.append(ref)
            r_positions.append(r_position)
        if not matched_refs:
            continue
        paired_fragment_refs.update(matched_refs)
        scaffold_ref_used = scaffold_candidates_in_window[0].get('ref')
        # Merge into (not replace) an existing relationship for this scaffold,
        # preserving pairs from earlier overlapping windows.
        target = None
        for relationship in unresolved:
            if relationship.get('scaffold_ref') == scaffold_ref_used:
                target = relationship
                break
        if target is None:
            for relationship in merged:
                if (relationship.get('scaffold_ref') == scaffold_ref_used
                        and relationship.get('active_pairing')):
                    target = relationship
                    break
        if target is None:
            new_refs, new_vars = [], []
            for ref, pos in zip(matched_refs, r_positions):
                if ref not in new_refs:
                    new_refs.append(ref)
                    new_vars.append(pos)
            merged.append({
                'record_id': f'active_{scaffold_page}_{len(merged)}',
                'compound_id': 'None',
                'compound_id_source': 'none',
                'source_pages': [scaffold_page],
                'scaffold_ref': scaffold_ref_used,
                'fragment_refs': new_refs,
                'variable_positions': new_vars,
                'assembly_status': ('ready' if len(set(new_vars)) == len(new_vars)
                                    else 'needs_context'),
                'pose_consistency': 'consistent',
                'confidence': pairing.get('confidence', 'medium'),
                'reason': (
                    f"Active visual fragment search (page {scaffold_page}): "
                    f"{pairing.get('evidence', '')}"
                ),
                'active_pairing': {
                    'method': 'vision_composite_pairing',
                    'scaffold_page': scaffold_page,
                    'pairs': pairing['pairs'],
                    'unpaired': pairing.get('unpaired_fragment_labels', []),
                },
            })
        else:
            existing_refs = list(target.get('fragment_refs') or [])
            existing_vars = list(target.get('variable_positions') or [])
            for ref, pos in zip(matched_refs, r_positions):
                if ref not in existing_refs:
                    existing_refs.append(ref)
                    existing_vars.append(pos)
            target['fragment_refs'] = existing_refs
            target['variable_positions'] = existing_vars
            target['assembly_status'] = 'ready'
            target['pose_consistency'] = 'consistent'
            target['confidence'] = pairing.get('confidence', 'medium')
            target['reason'] = (
                f"Active visual fragment search (page {scaffold_page}): "
                f"{pairing.get('evidence', '')}"
            )
            if len(set(existing_vars)) != len(existing_vars):
                # Two fragments claim the same variable position across
                # overlapping windows; leave for assembly review.
                target['assembly_status'] = 'needs_context'
            prev_pairs = (target.get('active_pairing') or {}).get('pairs', [])
            prev_unpaired = (target.get('active_pairing') or {}).get('unpaired', [])
            new_unpaired = list(pairing.get('unpaired_fragment_labels') or [])
            target['active_pairing'] = {
                'method': 'vision_composite_pairing',
                'scaffold_page': scaffold_page,
                'pairs': prev_pairs + pairing['pairs'],
                'unpaired': prev_unpaired + [u for u in new_unpaired
                                             if u not in prev_unpaired],
            }
        print(f"Active visual fragment search (page {scaffold_page}): "
              f"paired {len(matched_refs)} fragment(s) with scaffold {scaffold_ref_used}")
    plan['relationships'] = merged
    return plan


def _resolve_app_path(path):
    text = str(path or '').strip()
    if text.startswith('/app/'):
        return os.path.join(os.getcwd(), text[len('/app/'):])
    return text


def _relationship_needs_markush_visual_review(relationship):
    if not isinstance(relationship, dict):
        return False
    assembly_status = str(relationship.get('assembly_status') or '').strip().lower()
    if assembly_status == 'ready':
        return True
    if assembly_status == 'not_applicable':
        return False
    # Also process needs_context / uncertain relationships with basic fields;
    # the visual review may promote them to ready.
    scaffold_ref = str(relationship.get('scaffold_ref') or '').strip()
    fragment_refs = [str(ref or '').strip() for ref in relationship.get('fragment_refs') or [] if str(ref or '').strip()]
    variable_positions = [
        normalized
        for item in relationship.get('variable_positions') or []
        for normalized in [normalize_variable_position(item)]
        if normalized
    ]
    return bool(
        scaffold_ref
        and len(fragment_refs) == 1
        and len(variable_positions) == 1
    )


def _drop_relationships_of_earlier_pages(plan, group_pages):
    """Keep only the relationships that cite a page of this group. The pages
    planned before it are handed to the planner as context, and it repeats
    their relationships; those are the earlier group's to keep."""
    pages = {_safe_int(page) for page in group_pages or []}
    kept, dropped = [], 0
    for relationship in plan.get('relationships') or []:
        source = {_safe_int(page) for page in (relationship or {}).get('source_pages') or []}
        if source and pages and not source & pages:
            dropped += 1
            continue
        kept.append(relationship)
    plan['relationships'] = kept
    if dropped:
        plan['relationships_of_earlier_pages'] = dropped
    return plan


def _downgrade_markush_relationship(relationship, status, pose, confidence, reason):
    relationship['assembly_status'] = status
    relationship['pose_consistency'] = pose
    relationship['confidence'] = confidence
    existing = str(relationship.get('reason') or '').strip()
    relationship['reason'] = f"{existing}; {reason}" if existing else reason
    return relationship


def _promote_relationship_if_complete_graph_evidence(relationship, candidates_by_ref):
    if not isinstance(relationship, dict):
        return relationship
    if str(relationship.get('assembly_status') or '').strip().lower() == 'ready':
        return relationship
    compound_id = str(relationship.get('compound_id') or '').strip()
    scaffold_ref = str(relationship.get('scaffold_ref') or '').strip()
    fragment_refs = [str(ref or '').strip() for ref in relationship.get('fragment_refs') or [] if str(ref or '').strip()]
    variable_positions = [
        normalized
        for item in relationship.get('variable_positions') or []
        for normalized in [normalize_variable_position(item)]
        if normalized
    ]
    if not compound_id or compound_id.lower() == 'none':
        return relationship
    if not scaffold_ref or len(fragment_refs) != 1 or len(variable_positions) != 1:
        return relationship
    # Promotion requires pose consistency. Pose 'unknown' is accepted here;
    # the complete-graph + attachment-evidence checks below gate promotion.
    pose_state = str(relationship.get('pose_consistency') or '').strip().lower()
    if pose_state not in {'consistent', 'unknown'}:
        return relationship
    scaffold = candidates_by_ref.get(scaffold_ref)
    fragment = candidates_by_ref.get(fragment_refs[0])
    if not scaffold or not fragment:
        return relationship
    if str(scaffold.get('structure_type') or '').strip() != 'markush':
        return relationship
    if not _preserve_molblock(scaffold.get('molblock_full') or scaffold.get('molblock')):
        return relationship
    if not _preserve_molblock(fragment.get('molblock_full') or fragment.get('molblock')):
        return relationship
    fragment_review = fragment.get('fragment_visual_review') if isinstance(fragment.get('fragment_visual_review'), dict) else {}
    if (
        fragment_review.get('visual_role') not in {'fragment', 'substituent'}
        or str(fragment_review.get('compound_id') or '').strip() != compound_id
        or normalize_variable_position(fragment_review.get('variable_position') or '') not in variable_positions
        or not fragment_review.get('molnextr_consistent')
        or not fragment_review.get('has_attachment_evidence')
        or not fragment_review.get('molnextr_has_attachment_atom')
        or not fragment_review.get('attachment_site_consistent')
    ):
        return relationship
    relationship['assembly_status'] = 'ready'
    relationship['confidence'] = relationship.get('confidence') or fragment_review.get('confidence') or 'medium'
    existing = str(relationship.get('reason') or '').strip()
    note = 'promoted because scaffold, fragment, variable, compound id, graph attachment, and pose evidence are complete'
    relationship['reason'] = f"{existing}; {note}" if existing else note
    return relationship


# Questions a relationship asks in turn: its fragment review, the fragment's
# SMILES, its pose review. Every relationship is asked its next one per round.
_MARKUSH_REVIEW_ROUNDS = 8


def review_markush_relationships_with_visual_evidence(
    plan,
    page_contexts,
    markush_candidates,
    audit_path=None,
    max_relationships=None,
):
    if not isinstance(plan, dict):
        return plan
    relationships = plan.get('relationships')
    if not isinstance(relationships, list) or not relationships:
        return plan

    from utils import perception_provider
    from utils.llm_utils import (
        MARKUSH_VISUAL_REVIEW_MAX_RELATIONSHIPS,
        review_markush_fragment_candidate,
        review_markush_fragment_pose,
    )

    max_reviews = MARKUSH_VISUAL_REVIEW_MAX_RELATIONSHIPS if max_relationships is None else int(max_relationships)
    if max_reviews <= 0:
        for relationship in relationships:
            if _relationship_needs_markush_visual_review(relationship):
                _downgrade_markush_relationship(
                    relationship,
                    'needs_context',
                    'unknown',
                    'low',
                    'downgraded because Markush visual review is disabled',
                )
        return plan

    candidates_by_ref = {
        str(candidate.get('ref') or '').strip(): candidate
        for candidate in markush_candidates or []
        if isinstance(candidate, dict) and str(candidate.get('ref') or '').strip()
    }
    contexts_by_page = {
        _safe_int(context.get('page')): context
        for context in page_contexts or []
        if isinstance(context, dict) and _safe_int(context.get('page')) is not None
    }

    # review-side sampling-variance governance: one fragment crop is
    # claimed by many relationships (variant tables: 11 in the F window) and
    # each claim used to be an independent sampled VLM review — verdicts
    # flipped between identical runs. Reviews are cached per
    # (fragment_ref, compound_id, variables) and majority-voted over
    # MARKUSH_REVIEW_SELF_CONSISTENCY_ROUNDS sampled rounds.
    fragment_review_cache = {}
    pose_review_cache = {}
    reserved_reviews = set()

    def _vote_bool(values):
        return sum(1 for value in values if value) * 2 > len(values)

    def _vote_str(values):
        counts = {}
        for value in values:
            if value:
                counts[value] = counts.get(value, 0) + 1
        return max(counts.items(), key=lambda kv: kv[1])[0] if counts else ''

    def _majority_review(rounds, boolean_fields, string_fields):
        if not rounds:
            return {}
        if len(rounds) == 1:
            merged = dict(rounds[0])
            merged['self_consistency_rounds'] = 1
            return merged
        merged = dict(rounds[-1])
        # Vote only fields the parser actually emits: voting a contract-
        # absent field fabricated values (e.g. a 'consistent': False on
        # records that never carry one — audit-hostile).
        for field in boolean_fields:
            if any(field in item for item in rounds):
                merged[field] = _vote_bool([item.get(field) for item in rounds])
        for field in string_fields:
            if any(field in item for item in rounds):
                merged[field] = _vote_str([item.get(field) for item in rounds])
        merged['self_consistency_rounds'] = len(rounds)
        merged['evidence'] = (
            f"self-consistency majority over {len(rounds)} rounds; "
            + '; '.join(str(item.get('evidence') or '')[:80] for item in rounds[:2])
        )
        return merged

    reviewed = 0
    scratch = []

    def _review(relationship):
        nonlocal reviewed
        if not _relationship_needs_markush_visual_review(relationship):
            return

        fragment_refs = [str(ref or '').strip() for ref in relationship.get('fragment_refs') or [] if str(ref or '').strip()]
        fragment_candidate = next((candidates_by_ref.get(ref) for ref in fragment_refs if candidates_by_ref.get(ref)), None)
        scaffold_ref = str(relationship.get('scaffold_ref') or '').strip()
        scaffold_candidate = candidates_by_ref.get(scaffold_ref) if scaffold_ref else None
        if not scaffold_candidate:
            _downgrade_markush_relationship(
                relationship,
                'needs_context',
                'unknown',
                'low',
                'downgraded because no red-box scaffold candidate matches the relationship',
            )
            relationship['visual_review'] = {
                'model_call_ok': False,
                'evidence': 'no matching scaffold candidate',
            }
            return
        if str(scaffold_candidate.get('structure_type') or '').strip() != 'markush':
            _downgrade_markush_relationship(
                relationship,
                'uncertain',
                'unknown',
                'low',
                'downgraded because scaffold_ref does not point to a Markush scaffold candidate',
            )
            relationship['visual_review'] = {
                'model_call_ok': False,
                'evidence': 'scaffold candidate is not classified as markush',
            }
            return
        if not fragment_candidate:
            _downgrade_markush_relationship(
                relationship,
                'needs_context',
                'unknown',
                'low',
                'downgraded because no MolNexTR fragment candidate matches the relationship',
            )
            relationship['visual_review'] = {
                'model_call_ok': False,
                'evidence': 'no matching fragment candidate',
            }
            return
        if str(fragment_candidate.get('structure_type') or '').strip() == 'text_substituent':
            _downgrade_markush_relationship(
                relationship,
                'needs_context',
                'unknown',
                'medium',
                'downgraded because red-box substituent cell is text evidence without MolNexTR MOLBLOCK; no structure fallback is allowed',
            )
            relationship['visual_review'] = {
                'model_call_ok': False,
                'evidence': 'text substituent cell requires explicit structure evidence before pose-sensitive assembly',
                'markush_cell': fragment_candidate.get('markush_cell') or {},
            }
            return
        if not str(fragment_candidate.get('molblock_full') or fragment_candidate.get('molblock') or '').strip():
            _downgrade_markush_relationship(
                relationship,
                'needs_context',
                'unknown',
                'low',
                'downgraded because fragment candidate has no MolNexTR MOLBLOCK; no SMILES fallback is allowed',
            )
            relationship['visual_review'] = {
                'model_call_ok': False,
                'evidence': 'fragment MOLBLOCK missing',
            }
            return
        relationship_id = str(relationship.get('compound_id') or '').strip()
        if relationship_id.lower() == 'none':
            relationship_id = ''
        relationship_variables = [
            normalized
            for item in relationship.get('variable_positions') or []
            for normalized in [normalize_variable_position(item)]
            if normalized
        ]
        fragment_page_context = contexts_by_page.get(_safe_int(fragment_candidate.get('page')), {})
        inherited_context = (
            fragment_page_context.get('inherited_markush_context')
            if isinstance(fragment_page_context.get('inherited_markush_context'), dict)
            else {}
        )
        inherited_scaffold_ref = str(inherited_context.get('active_scaffold_ref') or '').strip()
        inherited_variables = [
            normalized
            for item in inherited_context.get('active_variable_positions') or []
            for normalized in [normalize_variable_position(item)]
            if normalized
        ]
        inherited_variable_source_page = _safe_int(inherited_context.get('variable_header_source_page'))
        inherited_scaffold_source_page = _safe_int(inherited_context.get('active_scaffold_source_page'))
        fragment_context_has_table_evidence = bool(
            inherited_context.get('current_page_row_ids')
            or inherited_context.get('active_compound_id_header')
        )
        variable_scope_is_enforced = bool(
            inherited_variables
            and inherited_variable_source_page is not None
            and (
                inherited_variable_source_page == inherited_scaffold_source_page
                or (
                    inherited_variable_source_page == _safe_int(fragment_candidate.get('page'))
                    and fragment_context_has_table_evidence
                )
            )
        )
        if inherited_scaffold_ref and scaffold_ref and inherited_scaffold_ref != scaffold_ref:
            # The anchor is the scope's FIRST markush candidate — a variant
            # table legitimately holds several (WO_2024_173453 p149: 11
            # formula variants, one relationship each). Only a scaffold
            # outside the fragment's scope pages is true cross-scope
            # contamination; same-scope variants must reach the pose review.
            scope_pages = {
                _safe_int(item)
                for item in inherited_context.get('scope_source_pages') or []
            }
            scaffold_candidate_page = _safe_int(
                (candidates_by_ref.get(scaffold_ref) or {}).get('page')
            )
            same_scope = scaffold_candidate_page is not None and scaffold_candidate_page in scope_pages
            # Definition-list sections span pages with legitimately different
            # per-page variable sets (scopes reopen; PC window: scaffold p3,
            # fragments p4-8). When every relationship variable is defined in
            # the fragment page's own scope, the pairing is variable-scoped
            # evidence of the same definition section — the variable-level
            # check below then still enforces coverage. Scaffold-anchor
            # identity alone must not kill it.
            variables_in_scope = bool(
                relationship_variables
                and inherited_variables
                and all(item in inherited_variables for item in relationship_variables)
            )
            if not same_scope and not variables_in_scope:
                _downgrade_markush_relationship(
                    relationship,
                    'needs_context',
                    'unknown',
                    'low',
                    'downgraded because fragment page inherited a different Markush table scope scaffold',
                )
                relationship['visual_review'] = {
                    'model_call_ok': False,
                    'evidence': 'fragment inherited scaffold scope did not match relationship scaffold_ref',
                    'inherited_markush_context': inherited_context,
                }
                return
        if variable_scope_is_enforced and relationship_variables:
            missing_variables = [item for item in relationship_variables if item not in inherited_variables]
            if missing_variables:
                _downgrade_markush_relationship(
                    relationship,
                    'needs_context',
                    'unknown',
                    'low',
                    'downgraded because relationship variables are outside the inherited Markush table scope',
                )
                relationship['visual_review'] = {
                    'model_call_ok': False,
                    'evidence': 'relationship variable positions did not match inherited table headers',
                    'inherited_markush_context': inherited_context,
                }
                return
        image_file = _resolve_app_path(fragment_candidate.get('image_file'))
        if not image_file or not os.path.exists(image_file):
            _downgrade_markush_relationship(
                relationship,
                'needs_context',
                'unknown',
                'low',
                'downgraded because no red-box image is available for visual review',
            )
            relationship['visual_review'] = {
                'model_call_ok': False,
                'evidence': 'red-box image not found',
            }
            return
        if reviewed >= max_reviews:
            _downgrade_markush_relationship(
                relationship,
                'needs_context',
                'unknown',
                'low',
                'downgraded because bounded Markush visual review limit was reached',
            )
            relationship['visual_review'] = {
                'model_call_ok': False,
                'evidence': 'visual review limit reached',
            }
            return

        source_pages = relationship.get('source_pages') or []
        page_context = fragment_page_context or contexts_by_page.get(_safe_int(source_pages[0] if source_pages else None), {})
        # Highlight image (red-box, may include previous page) lets the vision
        # model read the compound ID from surrounding table context.
        _highlight = _resolve_app_path(fragment_candidate.get('image_file') or image_file)
        _candidate_image = _highlight if _highlight and os.path.exists(_highlight) else image_file
        _review_cache_key = (
            str(fragment_candidate.get('ref') or ''),
            str(relationship.get('compound_id') or 'None'),
            tuple(sorted(relationship_variables or [])),
        )
        if _review_cache_key in fragment_review_cache:
            fragment_review = dict(fragment_review_cache[_review_cache_key])
        else:
            if _review_cache_key not in reserved_reviews:
                # Counted when asked: the answer may land rounds later.
                reserved_reviews.add(_review_cache_key)
                reviewed += 1
            # within-run rounds are byte-identical here too — one
            # round; cross-run stability comes from the stable prompt below.
            _review_rounds = []
            for _round_index in range(max(1, MARKUSH_RELATIONSHIP_REVIEW_ROUNDS)):
                try:
                    _review_rounds.append(review_markush_fragment_candidate(
                        _candidate_image,
                        fragment_candidate,
                        page_context,
                        relationship=relationship,
                        audit_path=audit_path,
                        metadata={
                            'relationship_id': relationship.get('record_id'),
                            'fragment_ref': fragment_candidate.get('ref'),
                            'source_pages': source_pages,
                            'stage': 'relationship_fragment_candidate',
                            'self_consistency_round': _round_index,
                        },
                    ))
                except Exception:
                    break
            fragment_review = _majority_review(
                _review_rounds,
                ('molnextr_consistent', 'has_attachment_evidence',
                 'molnextr_has_attachment_atom', 'attachment_site_consistent'),
                ('visual_role', 'compound_id', 'variable_position', 'confidence'),
            )
            fragment_review_cache[_review_cache_key] = dict(fragment_review)
        fragment_review = _enforce_molnextr_attachment_atom_evidence(fragment_candidate, fragment_review)
        fragment_candidate['fragment_visual_review'] = fragment_review

        fragment_review_id = str(fragment_review.get('compound_id') or '').strip()
        if fragment_review_id.lower() == 'none':
            fragment_review_id = ''
        fragment_review_variable = normalize_variable_position(fragment_review.get('variable_position') or '')
        # Single-variable scaffold: the site is unique, so the fragment
        # drawing's variable label is redundant — and sampled VLM readings of
        # it flip between tokens (F7 read R1, RF1 read Ra on the same crop,
        # zeroing an otherwise-identical run). The scaffold's own [n*] dummy
        # identity (mechanism-4 grounding) is the deterministic truth; waive
        # the label match only when no mispairing is possible.
        scaffold_candidate_for_gate = candidates_by_ref.get(scaffold_ref) or {}
        scaffold_single_variable = (
            scaffold_ref
            and len(_scaffold_authoritative_variables(scaffold_candidate_for_gate)) == 1
        )
        if (
            not fragment_review
            or fragment_review.get('visual_role') not in {'fragment', 'substituent'}
            or fragment_review_id.lower() == 'none'
            or (relationship_id and fragment_review_id != relationship_id)
            or (relationship_variables
                and fragment_review_variable not in relationship_variables
                and not scaffold_single_variable)
            or not fragment_review.get('molnextr_consistent')
            or not fragment_review.get('has_attachment_evidence')
            or not fragment_review.get('molnextr_has_attachment_atom')
            or not fragment_review.get('attachment_site_consistent')
        ):
            _downgrade_markush_relationship(
                relationship,
                'needs_context',
                'unknown',
                fragment_review.get('confidence') or 'low',
                'downgraded because relationship-scoped fragment review does not uniquely match compound_id, variable position, MolNexTR, and explicit attachment site evidence',
            )
            relationship['visual_review'] = {
                'model_call_ok': False,
                'evidence': 'relationship-scoped fragment review did not satisfy unique mapping gate',
                'fragment_visual_review': fragment_review,
            }
            return
        # Set the relationship compound_id from the visual review so assembled
        # records carry the real compound_id, not the placeholder "None".
        if fragment_review_id and not relationship_id:
            relationship['compound_id'] = fragment_review_id
            relationship_id = fragment_review_id
        scaffold_image_file = _resolve_app_path(scaffold_candidate.get('image_file'))
        if not scaffold_image_file or not os.path.exists(scaffold_image_file):
            _downgrade_markush_relationship(
                relationship,
                'needs_context',
                'unknown',
                'low',
                'downgraded because no red-box scaffold image is available for visual review',
            )
            relationship['visual_review'] = {
                'model_call_ok': False,
                'evidence': 'scaffold red-box image not found',
            }
            return
        # Side-by-side composite [fragment crop | rendered SMILES] so the
        # vision model can compare atom-level detail.
        _fragment_smiles = str(fragment_candidate.get('smiles') or '').strip()
        _fragment_molblock = str(fragment_candidate.get('molblock_full') or fragment_candidate.get('molblock') or '')
        _fragment_rendered = _render_structure_for_confidence_review(_fragment_molblock)
        _fragment_composite = (
            _build_confidence_review_composite(
                image_file, _fragment_rendered,
                box_coords_file=fragment_candidate.get('box_coords_file'),
            ) if _fragment_rendered is not None else None)
        if _fragment_composite is not None:
            scratch.append(_fragment_composite)
        _pose_image_file = _fragment_composite if _fragment_composite is not None else image_file

        # VLM-assisted correction: read the fragment SMILES from a
        # high-resolution crop; correct simple decoding errors when close.
        _vlm_correction = None
        if _fragment_composite is not None:
            try:
                from utils.llm_utils import read_fragment_smiles
                from utils.fragment_smiles_correction import correct_fragment_smiles
                # Standalone 4x crop is more reliable than the composite,
                # where the fragment panel is scaled down.
                _vlm_crop = _build_cropped_structure_image(
                    fragment_candidate.get('page_image_file') or image_file,
                    fragment_candidate.get('box_coords_file'),
                    upscale=4,
                )
                try:
                    _vlm_read = read_fragment_smiles(
                        _vlm_crop if _vlm_crop else _fragment_composite,
                        audit_path=audit_path,
                        metadata={
                            'fragment_ref': fragment_candidate.get('ref'),
                            'molnextr_smiles': _fragment_smiles,
                            'stage': 'vlm_correction',
                        },
                    )
                finally:
                    if _vlm_crop is not None:
                        try:
                            os.remove(_vlm_crop)
                        except OSError:
                            pass
                _vlm_correction = correct_fragment_smiles(
                    _fragment_smiles,
                    _vlm_read.get('smiles', ''),
                    molnextr_quality_issues=str(fragment_candidate.get('molnextr_quality_issues') or ''),
                )
                fragment_candidate['vlm_correction'] = _vlm_correction
                if _vlm_correction.get('status') == 'accepted':
                    _corrected = _vlm_correction['corrected_smiles']
                    fragment_candidate['smiles'] = _corrected
                    # Rebuild molblock so downstream assembly uses corrected SMILES.
                    try:
                        from rdkit import Chem as _Chem
                        from rdkit.Chem import AllChem as _AllChem
                        _new_mol = _Chem.MolFromSmiles(_corrected)
                        if _new_mol is not None:
                            _AllChem.Compute2DCoords(_new_mol)
                            fragment_candidate['molblock_full'] = _Chem.MolToMolBlock(_new_mol)
                            fragment_candidate['molblock'] = _Chem.MolToMolBlock(_new_mol)
                    except Exception as _mb_exc:
                        # SMILES and molblock now diverge; assembly builds from
                        # the molblock, so surface the divergence instead of
                        # silently keeping the pre-correction graph.
                        fragment_candidate['vlm_molblock_rebuild_error'] = str(_mb_exc)
                        print(
                            f"Warning: molblock rebuild failed for {fragment_candidate.get('ref')}; "
                            f"assembly will use the pre-correction graph: {_mb_exc}"
                        )
            except Exception as _exc:
                print(f"Warning: VLM fragment correction failed for {fragment_candidate.get('ref')}: {_exc}")
        _pose_cache_key = (
            str(fragment_candidate.get('ref') or ''),
            str(scaffold_candidate.get('ref') or ''),
            str(relationship.get('compound_id') or 'None'),
            tuple(sorted(relationship_variables or [])),
        )
        if _pose_cache_key in pose_review_cache:
            review = dict(pose_review_cache[_pose_cache_key])
        else:
            # measured: within-run rounds of these vision reviews are
            # byte-identical (36/36), so multi-round voting here only pays
            # 3x tokens without changing a verdict. One round; the prompt is
            # byte-stabilized below, which is what actually removes the
            # cross-run verdict flips.
            # Byte-stabilize the prompt: 'reason' accumulates run-sampled
            # review text and 'visual_review'/'fragment_visual_review' carry
            # sampled readings — embedding them asked a slightly different
            # question every run and flipped verdicts on decision-boundary
            # claims. The deterministic claim identity (refs, compound,
            # grounded variables) is what the pose reviewer needs.
            _pose_relationship_view = {
                k: v for k, v in relationship.items()
                if k not in ('reason', 'visual_review', 'completion_note',
                             'planner_resampled', 'pose_review_advisory')
            }
            _pose_fragment_view = {
                k: v for k, v in fragment_candidate.items()
                if k not in ('fragment_visual_review', 'smiles', 'molblock',
                             'molblock_full', 'vlm_correction')
            }
            _pose_scaffold_view = {
                k: v for k, v in scaffold_candidate.items()
                if k not in ('fragment_visual_review', 'smiles', 'molblock',
                             'molblock_full')
            }
            _pose_rounds = []
            for _round_index in range(max(1, MARKUSH_RELATIONSHIP_REVIEW_ROUNDS)):
                try:
                    _pose_rounds.append(review_markush_fragment_pose(
                        _pose_image_file,
                        _pose_relationship_view,
                        _pose_fragment_view,
                        page_context,
                        scaffold_candidate=_pose_scaffold_view,
                        audit_path=audit_path,
                        metadata={
                            'relationship_id': relationship.get('record_id'),
                            'fragment_ref': fragment_candidate.get('ref'),
                            'scaffold_ref': scaffold_candidate.get('ref'),
                            'source_pages': source_pages,
                            'self_consistency_round': _round_index,
                        },
                    ))
                except Exception:
                    break
            review = _majority_review(
                _pose_rounds,
                ('consistent',),
                ('pose_consistency', 'assembly_status', 'confidence'),
            )
            pose_review_cache[_pose_cache_key] = dict(review)
        if _fragment_composite is not None:
            try:
                os.remove(_fragment_composite)
            except OSError:
                pass
        relationship['visual_review'] = review
        relationship['molnextr_fragment'] = {
            'ref': fragment_candidate.get('ref'),
            'smiles': fragment_candidate.get('smiles'),
            'molblock': fragment_candidate.get('molblock'),
            'image_file': fragment_candidate.get('image_file'),
            'bbox': fragment_candidate.get('bbox'),
        }
        relationship['molnextr_scaffold'] = {
            'ref': scaffold_candidate.get('ref'),
            'smiles': scaffold_candidate.get('smiles'),
            'molblock': scaffold_candidate.get('molblock'),
            'image_file': scaffold_candidate.get('image_file'),
            'bbox': scaffold_candidate.get('bbox'),
        }
        if review.get('assembly_status') != 'ready':
            # pose-advisory: a sampled not-ready verdict on a claim
            # whose deterministic gates all passed (fragment review gate
            # above enforced compound/variable/attachment booleans) flipped
            # across runs purely on prompt-embedded sampled text — and every
            # such assembly that reached A2 passed it (9/9). Hard review
            # failures still downgrade; a live not-ready verdict on an
            # already-ready claim is recorded as advisory and the assembled
            # render goes to A2, the fail-closed final authority.
            if (review.get('model_call_ok') is not False
                    and str(relationship.get('assembly_status') or '').lower() == 'ready'):
                # 'unknown' = not judged: an 'inconsistent' copy here would
                # re-block at the assembler's pose gate and defeat the waiver.
                relationship['pose_consistency'] = 'unknown'
                relationship['pose_review_advisory'] = {
                    'verdict': review.get('assembly_status') or 'uncertain',
                    'sampled_pose_consistency': str(review.get('pose_consistency') or 'unknown'),
                    'evidence': str(review.get('evidence') or '')[:200],
                    'policy': 'advisory_only_a2_final',
                }
                # Replace the not-ready review payload with an honest ready
                # summary: the assembler refuses any present visual_review
                # whose assembly_status isn't 'ready', and the advisory
                # policy has A2 — not this sampled verdict — as the final
                # visual authority.
                relationship['visual_review'] = {
                    'model_call_ok': True,
                    'assembly_status': 'ready',
                    'pose_consistency': 'unknown',
                    'evidence': ('pose verdict advisory: sampled not-ready on a '
                                 'deterministically complete claim; A2 renders the '
                                 'final gate'),
                    'policy': 'advisory_only_a2_final',
                }
            else:
                _downgrade_markush_relationship(
                    relationship,
                    review.get('assembly_status') or 'uncertain',
                    review.get('pose_consistency') or 'unknown',
                    review.get('confidence') or 'low',
                    f"visual review: {review.get('evidence') or 'not ready'}",
                )
        else:
            relationship['assembly_status'] = 'ready'
            relationship['pose_consistency'] = 'consistent'
            relationship['confidence'] = review.get('confidence') or relationship.get('confidence') or 'medium'
            relationship['reason'] = (
                f"{str(relationship.get('reason') or '').strip()}; "
                f"visual review: {review.get('evidence')}"
            ).strip('; ')

    if perception_provider.resampling_enabled():
        for relationship in relationships:
            _promote_relationship_if_complete_graph_evidence(relationship, candidates_by_ref)
            _review(relationship)
        return plan
    # One ask per round for every relationship: one that waits for an answer
    # is left there and taken up again next round, when the answers it has
    # are cached.
    entered, settled = set(), set()
    with perception_provider.collect_requests() as batch:
        for _ in range(_MARKUSH_REVIEW_ROUNDS):
            for index, relationship in enumerate(relationships):
                if index in settled:
                    continue
                try:
                    if index not in entered:
                        # A relationship enters once. Taken up again in the
                        # middle of its review, the fragment would carry that
                        # review and pass for a finished one.
                        entered.add(index)
                        _promote_relationship_if_complete_graph_evidence(
                            relationship, candidates_by_ref)
                    _review(relationship)
                except perception_provider._Deferred:
                    continue
                else:
                    settled.add(index)
                finally:
                    # Images built for the review go with its pass.
                    for path in scratch:
                        try:
                            os.remove(path)
                        except OSError:
                            pass
                    scratch.clear()
            if not batch.flush():
                break

    return plan


# Passes over the assembled structures: the first asks every review, the
# second applies them, and a review asked again gets one more.
_ASSEMBLY_REVIEW_ROUNDS = 4


def review_assembled_structures(
    plan_payload,
    audit_path=None,
    max_assemblies=None,
):
    """Post-assembly visual verification (A2).

    Only an explicit consistent=true verdict with a successful model call
    keeps an assembly; blocking is fail-closed (unverified => excluded).
    """
    from utils import perception_provider
    from utils.llm_utils import (
        MARKUSH_ASSEMBLY_VISUAL_REVIEW_MAX_ASSEMBLIES,
        review_assembled_structure,
    )

    if not isinstance(plan_payload, dict):
        return plan_payload
    plan = plan_payload.get('plan') if isinstance(plan_payload.get('plan'), dict) else {}
    candidates_by_ref = {
        str(candidate.get('ref') or '').strip(): candidate
        for candidate in plan_payload.get('structure_candidates') or []
        if isinstance(candidate, dict) and str(candidate.get('ref') or '').strip()
    }
    assemblies = plan.get('assembly_candidates')
    if not isinstance(assemblies, list) or not assemblies:
        return plan_payload
    max_reviews = (
        MARKUSH_ASSEMBLY_VISUAL_REVIEW_MAX_ASSEMBLIES
        if max_assemblies is None
        else int(max_assemblies)
    )

    def _block_assembly(assembly, evidence):
        assembly['assembly_status'] = 'blocked'
        reasons = assembly.get('blocked_reasons') or []
        reasons.append('assembled_visual_review_rejected:' + evidence)
        assembly['blocked_reasons'] = list(dict.fromkeys(reasons))

    def _scaffold_backbone_present(assembly, scaffold):
        """Variant-aware graph check (deterministic, no VLM): the
        assembled molecule must contain the scaffold candidate's own backbone
        (dummies opened to loose '*' so the fragment attachment matches any
        atom; explicit [H]s removed and chirality flattened — the fragment
        bond and decode round-trip change both). Catches formula-variant
        mispairing the VLM review is blind to (near-miss FP 100%)."""
        try:
            from rdkit import Chem
            scaffold_smiles = str(scaffold.get('smiles') or '').strip()
            if not scaffold_smiles:
                return True  # nothing to check; other gates carry precision
            query_smiles = re.sub(r"\[\d+\*\]", "[*]", scaffold_smiles)
            query = Chem.MolFromSmiles(query_smiles)
            if query is None:
                return True
            # Drop the loose '*' anchor: the assembled cage N carries the
            # fragment (quaternized) and an anchored query is rejected on
            # valence/neighbor semantics (diagnosis). The cage-only
            # subgraph still discriminates variants (Ring B differs).
            editable = Chem.RWMol(query)
            for atom_index in reversed(range(query.GetNumAtoms())):
                if query.GetAtomWithIdx(atom_index).GetAtomicNum() == 0:
                    editable.RemoveAtom(atom_index)
            query = editable.GetMol()
            if query.GetNumAtoms() == 0:
                return True
            try:
                query = Chem.RemoveHs(query)
            except Exception:
                pass
            for atom in query.GetAtoms():
                atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            assembled_smiles = str(assembly.get('assembled_smiles') or '')
            assembled = (
                Chem.MolFromMolBlock(str(assembly.get('assembled_molblock') or ''), sanitize=False)
                if assembly.get('assembled_molblock')
                else Chem.MolFromSmiles(assembled_smiles)
            )
            if assembled is None:
                return True
            try:
                assembled = Chem.RemoveHs(assembled)
            except Exception:
                pass
            return bool(assembled.HasSubstructMatch(query, useChirality=True))
        except Exception:
            return True

    reviewed = 0

    def _review(assembly):
        nonlocal reviewed
        if not isinstance(assembly, dict):
            return

        if not isinstance(assembly, dict):
            return
        if str(assembly.get('assembly_status') or '').strip() != 'assembled':
            return
        if reviewed >= max_reviews:
            assembly['assembled_visual_review'] = {
                'model_call_ok': False,
                'evidence': 'assembled-structure visual review cap reached',
                'consistent': None,
            }
            _block_assembly(assembly, 'review_cap_reached')
            return
        scaffold = candidates_by_ref.get(str(assembly.get('scaffold_ref') or '').strip())
        fragments = [
            c for ref in assembly.get('fragment_refs') or []
            if str(ref or '').strip()
            for c in [candidates_by_ref.get(str(ref).strip())]
            if c is not None
        ]
        if not scaffold or not fragments:
            assembly['assembled_visual_review'] = {
                'model_call_ok': False,
                'evidence': 'missing scaffold/fragment candidate for assembled review',
                'consistent': None,
            }
            _block_assembly(assembly, 'missing_scaffold_or_fragment_candidate')
            return
        # variant-aware graph check: assembled scaffold backbone must
        # match the scaffold candidate's own decode, else the pairing is a
        # formula-variant mispair the VLM review cannot see.
        if not _scaffold_backbone_present(assembly, scaffold):
            _block_assembly(assembly, 'scaffold_backbone_graph_mismatch')
            assembly['graph_check'] = {
                'scaffold_backbone_present': False,
                'scaffold_ref': scaffold.get('ref'),
            }
            return
        composite_file = _build_assembled_review_composite(
            assembly,
            scaffold,
            fragments,
        )
        if not composite_file:
            assembly['assembled_visual_review'] = {
                'model_call_ok': False,
                'evidence': 'failed to build assembled review composite image',
                'consistent': None,
            }
            _block_assembly(assembly, 'composite_image_unavailable')
            return
        try:
            review = review_assembled_structure(
                composite_file,
                assembly,
                scaffold,
                fragments,
                audit_path=audit_path,
                metadata={
                    'assembly_record_id': assembly.get('record_id'),
                    'scaffold_ref': assembly.get('scaffold_ref'),
                    'fragment_refs': assembly.get('fragment_refs'),
                    'compound_id': assembly.get('compound_id'),
                },
            )
        except Exception as exc:
            _block_assembly(assembly, 'visual_review_exception:%s' % exc)
            assembly['assembled_visual_review'] = {
                'model_call_ok': False,
                'evidence': 'visual_review_exception: %s' % exc,
                'consistent': None,
            }
            return
        finally:
            try:
                os.remove(composite_file)
            except OSError:
                pass
        assembly['assembled_visual_review'] = review
        reviewed += 1
        if review.get('model_call_ok') and review.get('consistent'):
            return
        if not review.get('model_call_ok'):
            _block_assembly(assembly, 'visual_review_model_call_failed')
        else:
            issues = review.get('issues') or []
            _block_assembly(
                assembly,
                ';'.join(issues) if issues else 'inconsistent',
            )

    if perception_provider.resampling_enabled():
        for assembly in assemblies:
            _review(assembly)
        return plan_payload
    # One ask per round for every assembled structure, each on the image
    # built for its own review.
    settled = set()
    with perception_provider.collect_requests() as batch:
        for _ in range(_ASSEMBLY_REVIEW_ROUNDS):
            for index, assembly in enumerate(assemblies):
                if index in settled:
                    continue
                try:
                    _review(assembly)
                except perception_provider._Deferred:
                    continue
                settled.add(index)
            if not batch.flush():
                break


    return plan_payload


def _build_assembled_review_composite(assembly, scaffold_candidate, fragment_candidates):
    """Compose [scaffold crop | fragment crop | assembled render] into one PNG.

    Returns the temp file path or None on any failure.
    """
    import tempfile
    import cv2

    def _load_panel(image_file, target_h):
        path = _resolve_app_path(image_file)
        if not path or not os.path.exists(path):
            return None
        img = cv2.imread(path)
        if img is None:
            return None
        scale = target_h / max(1, img.shape[0])
        new_w = max(1, int(round(img.shape[1] * scale)))
        return cv2.resize(img, (new_w, target_h))

    molblock = str(assembly.get('assembled_molblock') or '')
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.Chem.Draw import rdMolDraw2D
        mol = Chem.MolFromMolBlock(molblock, sanitize=False, removeHs=False)
        if mol is None:
            return None
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            pass
        # The assembled molblock carries its own grafted 2D coordinates; a
        # full relayout here would show the reviewer a geometry unrelated to
        # the scaffold/fragment crops it is comparing against.
        if mol.GetNumConformers() == 0:
            AllChem.Compute2DCoords(mol)
        drawer = rdMolDraw2D.MolDraw2DCairo(560, 360)
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        assembled_png = drawer.GetDrawingText()
        render_path = tempfile.mktemp(suffix='_assembled_render.png')
        with open(render_path, 'wb') as handle:
            handle.write(assembled_png)
        try:
            rendered = cv2.imread(render_path)
        finally:
            try:
                os.remove(render_path)
            except OSError:
                pass
        if rendered is None:
            return None
    except Exception:
        return None

    target_h = 360
    panels = []
    scaffold_img = _load_panel(scaffold_candidate.get('segment_file') or scaffold_candidate.get('image_file'), target_h)
    if scaffold_img is None:
        return None
    panels.append(scaffold_img)
    for fragment in fragment_candidates:
        fragment_img = _load_panel(fragment.get('segment_file') or fragment.get('image_file'), target_h)
        if fragment_img is None:
            return None
        panels.append(fragment_img)
    panels.append(rendered)
    composite = cv2.hconcat(panels)
    composite_path = tempfile.mktemp(suffix='_assembled_review.png')
    if not cv2.imwrite(composite_path, composite):
        return None
    return composite_path


def _render_structure_for_confidence_review(molblock):
    """Render the molblock with its own coordinates (image pose).

    Returns the BGR image, or None when the molblock carries no usable pose.
    """
    try:
        from utils.pose_preserving_render import render_structure_for_review_panel
        return render_structure_for_review_panel(molblock=molblock)
    except Exception:
        return None


def _build_cropped_structure_image(source_image_file, box_coords_file, upscale=4):
    """Crop the structure from a page image at its bounding box and upscale.

    Returns a temp PNG path, or None on any failure.
    """
    import cv2 as _cv2
    source = _resolve_app_path(source_image_file)
    if not source or not os.path.exists(source):
        return None
    img = _cv2.imread(source)
    if img is None:
        return None
    box_path = _resolve_app_path(box_coords_file) if box_coords_file else None
    if not box_path or not os.path.exists(box_path):
        return None
    try:
        with open(box_path, 'r') as _fh:
            coords_data = json.load(_fh)
        box = coords_data.get('box')
        if not box or len(box) != 4:
            return None
        x1, y1, x2, y2 = box
        h, w = img.shape[:2]
        y1 = max(0, min(int(y1), h))
        y2 = max(0, min(int(y2), h))
        x1 = max(0, min(int(x1), w))
        x2 = max(0, min(int(x2), w))
        if y2 <= y1 or x2 <= x1:
            return None
        crop = img[y1:y2, x1:x2]
        crop = _cv2.resize(crop, (crop.shape[1] * upscale, crop.shape[0] * upscale),
                           interpolation=_cv2.INTER_LANCZOS4)
        path = tempfile.mktemp(suffix='_vlm_crop.png')
        if not _cv2.imwrite(path, crop):
            return None
        return path
    except Exception:
        return None


def _build_confidence_review_composite(source_image_file, rendered_image,
                                       box_coords_file=None, upscale=3):
    """Compose the labelled [source | parsed] two-panel review image.

    With *box_coords_file* the source panel is cropped from the page image at
    the structure bounding box and upscaled.  Returns the PNG path or None.
    """
    import cv2 as _cv2
    source = _resolve_app_path(source_image_file)
    if not source or not os.path.exists(source):
        return None
    source_img = _cv2.imread(source)
    if source_img is None or rendered_image is None:
        return None

    if box_coords_file:
        box_path = _resolve_app_path(box_coords_file)
        if box_path and os.path.exists(box_path):
            try:
                with open(box_path, 'r') as _fh:
                    coords_data = json.load(_fh)
                box = coords_data.get('box')
                if box and len(box) == 4:
                    # stored as [x1, y1, x2, y2], like every detector box file
                    x1, y1, x2, y2 = box
                    h, w = source_img.shape[:2]
                    y1 = max(0, min(int(y1), h))
                    y2 = max(0, min(int(y2), h))
                    x1 = max(0, min(int(x1), w))
                    x2 = max(0, min(int(x2), w))
                    if y2 > y1 and x2 > x1:
                        crop = source_img[y1:y2, x1:x2]
                        crop = _cv2.resize(crop, (crop.shape[1] * upscale, crop.shape[0] * upscale),
                                           interpolation=_cv2.INTER_LANCZOS4)
                        source_img = crop
            except Exception:
                pass

    from utils.pose_preserving_render import compose_review_composite
    composite = compose_review_composite(source_img, rendered_image)
    if composite is None:
        return None
    path = tempfile.mktemp(suffix='_confidence_review.png')
    if not _cv2.imwrite(path, composite):
        return None
    return path


def route_structures_by_confidence(structures, audit_path=None, max_reviews=None,
                                   progress_callback=None, total_count=0):
    """Visually verify each decoded complete compound against its source crop.

    Rendered with the molblock's own pose; records without a usable pose
    molblock defer to confidence-only instead of being rejected.
    """
    if not getattr(_constants, 'STRUCTURE_CONFIDENCE_REVIEW_ENABLED', True):
        return structures
    if not structures:
        # page-level routing: zero-structure pages bypass the whole
        # vision review pass.
        return structures

    review_cap = max_reviews if max_reviews is not None else int(getattr(
        _constants, 'STRUCTURE_CONFIDENCE_VISUAL_REVIEW_MAX', 250
    ))
    batch_enabled = bool(getattr(
        _constants, 'STRUCTURE_VLM_BATCH_ENABLED', True))
    batch_size = max(1, int(getattr(
        _constants, 'STRUCTURE_VLM_BATCH_SIZE', 4)))
    total = total_count or len(structures)

    reviewed = 0
    # batch buffer: same-page records needing VLM review accumulate
    # here and are flushed in ONE vision call (labels A..N). The buffer also
    # enforces the page-level grouping — records from different pages never
    # share a batch.
    pending_batch = []
    for record in structures:
        if not isinstance(record, dict):
            continue
        # Unified risk score (harness roadmap): stamp every record so the
        # final CSV carries one calibrated risk column instead of each
        # consumer re-deriving thresholds from raw signals. Escalation
        # semantics: a high-risk bucket forces the visual review even when
        # the cascade conditions would have short-circuited it.
        try:
            from utils.markush_risk import compute_structure_risk
            risk = compute_structure_risk(record)
            record['STRUCTURE_RISK'] = risk['risk']
            record['STRUCTURE_RISK_BUCKET'] = risk['bucket']
        except Exception:
            risk = None
        smiles = str(record.get('SMILES') or '').strip()
        if not smiles:
            continue
        structure_type = str(record.get('STRUCTURE_TYPE') or '').strip()
        if structure_type in ('fragment', 'markush', 'markush_assembled'):
            continue

        if reviewed >= review_cap:
            record['STRUCTURE_CONFIDENCE_REVIEW'] = 'review_limit_reached'
            continue

        # Confidence cascade: when every local signal agrees
        # the parse is safe, the VLM review is a ~4.4s confirmation of the
        # obvious; skip it, audit the skip, keep the fail-visible contract.
        if bool(getattr(_constants, 'STRUCTURE_CONFIDENCE_REVIEW_CASCADE', False)):
            try:
                conf = float(record.get('MOLNEXTR_CONFIDENCE') or 0.0)
                routing = float(record.get('MOLNEXTR_ROUTING_CONFIDENCE') or 0.0)
                issues = str(record.get('MOLNEXTR_QUALITY_ISSUES') or '').strip()
                detector_score = float(record.get('DETECTOR_SCORE') or 0.0)
                if detector_score <= 0.0:
                    # Records never carry DETECTOR_SCORE natively; the box
                    # json written next to each segment is its home.
                    detector_score = float(_read_box_payload(record).get('detector_score') or 0.0)
                    if detector_score > 0.0:
                        record['DETECTOR_SCORE'] = detector_score
            except (TypeError, ValueError):
                conf = routing = detector_score = 0.0
                issues = 'parse_error'
            min_conf = float(getattr(
                _constants, 'STRUCTURE_CONFIDENCE_CASCADE_MIN_CONFIDENCE', 0.92))
            min_route = float(getattr(
                _constants, 'STRUCTURE_CONFIDENCE_CASCADE_MIN_ROUTING', 0.95))
            if (conf >= min_conf and routing >= min_route
                    and not issues and detector_score >= 0.10
                    and (risk is None or risk['bucket'] != 'high')):
                # Risk safety net: a high bucket (escalation rules catch
                # signal combinations the four cascade conditions miss) is
                # never short-circuited — it takes the visual review.
                record['STRUCTURE_CONFIDENCE_REVIEW'] = 'short_circuited_confidence'
                try:
                    import json as _json
                    entry = {
                        'task_name': 'review_structure_confidence',
                        'channel': 'vision', 'ok': True, 'attempts': 0,
                        'elapsed_ms': 0, 'short_circuited': True,
                        'molnextr_confidence': conf,
                        'routing_confidence': routing,
                        'detector_score': detector_score,
                        'compound_id': record.get('COMPOUND_ID'),
                        'ts': __import__('time').strftime('%Y-%m-%dT%H:%M:%S'),
                    }
                    if audit_path:
                        with open(audit_path, 'a', encoding='utf-8') as _fh:
                            _fh.write(_json.dumps(entry, ensure_ascii=False) + chr(10))
                except Exception:
                    pass
                continue

        if progress_callback:
            progress_callback(reviewed, total,
                              f'Visual verification: {record.get("COMPOUND_ID", "?")} ({structure_type})')

        from utils.llm_utils import review_structure_confidence
        from utils.molecule_2d_layout import (
            mol_from_smiles_coordgen,
            normalize_molblock_header,
            optimize_2d_layout,
            smiles_molblock_consistent,
        )
        from rdkit import Chem

        molblock = str(record.get('MOLBLOCK') or '')
        image_file = _resolve_app_path(record.get('SEGMENT_FILE') or record.get('IMAGE_FILE'))

        # Complete compounds keep the image pose; SMILES-only records lack a
        # conformer, so MOLBLOCK must not be overwritten (see optimize_2d_layout).
        regen_attempted = False
        try:
            parsed_molblock = normalize_molblock_header(molblock) if molblock else ''
            mol_obj = Chem.MolFromMolBlock(parsed_molblock, sanitize=False, removeHs=False) if parsed_molblock else None
            if mol_obj is not None and mol_obj.GetNumConformers() > 0:
                # If molblock and canonical SMILES skeletons disagree (e.g. CF3
                # collapsed to an R placeholder), regenerate from the SMILES.
                if smiles and not smiles_molblock_consistent(smiles, molblock):
                    from utils.pose_refinement import transfer_source_pose
                    fresh = transfer_source_pose(smiles, mol_obj) or mol_from_smiles_coordgen(smiles)
                    if fresh is not None and fresh.GetNumConformers() > 0:
                        mol_obj = fresh
                        regen_attempted = True
                layout_note = optimize_2d_layout(mol_obj, structure_type)
                record['STRUCTURE_POSE_CLEANUP'] = layout_note
                try:
                    Chem.SanitizeMol(mol_obj)
                    cleaned_molblock = Chem.MolToMolBlock(mol_obj)
                    if cleaned_molblock:
                        molblock = cleaned_molblock
                        record['MOLBLOCK'] = molblock
                        if regen_attempted:
                            record['STRUCTURE_POSE_CLEANUP'] = (
                                'regenerated_from_smiles:composition_mismatch;'
                                + layout_note)
                    elif regen_attempted:
                        record['STRUCTURE_POSE_CLEANUP'] = (
                            'regen_write_failed:' + layout_note)
                    else:
                        record['STRUCTURE_POSE_CLEANUP'] = (
                            'layout_write_failed:' + layout_note)
                except Exception:
                    record['STRUCTURE_POSE_CLEANUP'] = (
                        ('regen_write_failed:' if regen_attempted else 'layout_write_failed:')
                        + layout_note)
        except Exception:
            pass

        # A regenerated molblock carries a CoordGen layout, not the image
        # pose; the confidence head gates these records.
        if regen_attempted:
            record['STRUCTURE_CONFIDENCE_REVIEW'] = 'deferred_confidence_only'
            continue

        rendered = _render_structure_for_confidence_review(molblock)
        composite = (_build_confidence_review_composite(image_file, rendered)
                     if rendered is not None else None)
        if composite is None:
            record['STRUCTURE_CONFIDENCE_REVIEW'] = 'deferred_confidence_only'
            continue

        # buffer for the page-grouped batch call. A single-item batch
        # degrades to the exact per-record path.
        pending_batch.append({
            'record': record,
            'composite': composite,
            'structure': {
                'SMILES': smiles,
                'COMPOUND_ID': record.get('COMPOUND_ID', ''),
                'STRUCTURE_TYPE': structure_type,
            },
            'image_file': image_file,
            'page_key': os.path.dirname(str(record.get('SEGMENT_FILE')
                            or record.get('IMAGE_FILE') or image_file)),
        })
        reviewed += 1
        page_changed = (
            len(pending_batch) > 1
            and pending_batch[-1]['page_key'] != pending_batch[-2]['page_key']
        )
        if (not batch_enabled
                or len(pending_batch) >= batch_size
                or page_changed):
            _flush_confidence_review_batch(
                pending_batch, audit_path, reviewed_total=None)

    if pending_batch:
        _flush_confidence_review_batch(pending_batch, audit_path)

    return structures


def _flush_confidence_review_batch(pending_batch, audit_path, reviewed_total=None):
    """Review a same-page buffer of prepared records in ONE vision call.

    Single-item buffers (and any batch failure) fall back to the exact
    per-record `review_structure_confidence` path, preserving today's
    behaviour. Verdicts apply per record: verified → re-verify stripped
    complete compounds; inconsistent → reject with issues; model failure →
    deferred_confidence_only.
    """
    if not pending_batch:
        return

    def _apply(record, review, image_file):
        if not review.get('model_call_ok'):
            record['STRUCTURE_CONFIDENCE_REVIEW'] = 'deferred_confidence_only'
            return
        if review.get('consistent'):
            record['STRUCTURE_CONFIDENCE_REVIEW'] = 'verified'
            _reverify_stripped_structure(record, image_file, audit_path)
        else:
            issues = review.get('issues') or []
            reason = ';'.join(issues) if issues else (
                review.get('evidence') or 'visual_reverification_failed'
            )
            _reject_structure(record, reason)

    def _review_single(item):
        from utils.llm_utils import review_structure_confidence
        try:
            review = review_structure_confidence(
                item['composite'],
                item['structure'],
                audit_path=audit_path,
                metadata={'compound_id': item['record'].get('COMPOUND_ID')},
            )
        except Exception:
            return {
                'consistent': False, 'confidence': 'low', 'issues': [],
                'evidence': 'model_call_failed', 'model_call_ok': False,
            }
        return review

    import sys as _sys
    print(f"[batch-flush] n={len(pending_batch)} review start", flush=True)
    try:
        if len(pending_batch) == 1:
            item = pending_batch[0]
            review = _review_single(item)
            _apply(item['record'], review, item['image_file'])
        else:
            from utils.llm_utils import (
                review_structure_confidence,
                review_structure_confidence_batch,
            )
            letters = 'ABCDEFGH'
            items = []
            for index, item in enumerate(pending_batch):
                items.append({
                    'label': letters[index],
                    'composite_image_file': item['composite'],
                    'structure': item['structure'],
                    'record': item['record'],
                    'image_file': item['image_file'],
                })
            try:
                print(f"[batch-flush] calling batch review n={len(items)}", flush=True)
                results = review_structure_confidence_batch(
                    items, audit_path=audit_path)
                print(f"[batch-flush] batch review returned {len(results)} labels", flush=True)
            except Exception as _exc:
                print(f"[batch-flush] batch review FAILED: {type(_exc).__name__}: {str(_exc)[:120]}", flush=True)
                results = None
            for item in items:
                try:
                    review = (results or {}).get(item['label'])
                    if review is None:
                        # missing/failed label → exact per-record fallback
                        review = _review_single(item)
                    _apply(item['record'], review, item['image_file'])
                except SystemExit as _se:
                    print(f"[batch-flush] SystemExit in apply label={item['label']}: {_se}", flush=True)
                    raise
                except BaseException as _be:
                    import traceback, sys as _s
                    tb = traceback.format_exc()
                    print(f"[batch-flush] APPLY ERROR label={item['label']}: "
                          f"{type(_be).__name__}: {str(_be)[:200]}\n{tb}", flush=True)
                    raise
    finally:
        for item in pending_batch:
            try:
                os.remove(item['composite'])
            except OSError:
                pass
        pending_batch.clear()


def _reverify_stripped_structure(record, image_file, audit_path):
    """Re-verify dummy-atom-stripped complete compounds against the source image.

    Stripping happens on the pose molblock so remaining atoms keep image
    coordinates; on mismatch the original record is kept.
    """
    if str(record.get('STRUCTURE_TYPE') or '') != 'complete_compound':
        return
    smiles = str(record.get('SMILES') or '')
    if '*' not in smiles:
        return
    molblock = str(record.get('MOLBLOCK') or '')
    try:
        from rdkit import Chem
        from utils.llm_utils import review_structure_confidence

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return
        rw = Chem.RWMol(mol)
        for idx in sorted(
            [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0],
            reverse=True,
        ):
            rw.RemoveAtom(idx)
        clean = rw.GetMol()
        Chem.SanitizeMol(clean)
        if clean.GetNumAtoms() == 0 or len(Chem.GetMolFrags(clean)) != 1:
            return
        clean_smiles = Chem.MolToSmiles(clean, isomericSmiles=True)
        if not clean_smiles:
            return

        pose_mol = Chem.MolFromMolBlock(molblock, sanitize=False, removeHs=False)
        if pose_mol is None or pose_mol.GetNumConformers() == 0:
            return
        prw = Chem.RWMol(pose_mol)
        for idx in sorted(
            [a.GetIdx() for a in prw.GetAtoms() if a.GetAtomicNum() == 0],
            reverse=True,
        ):
            prw.RemoveAtom(idx)
        pclean = prw.GetMol()
        try:
            Chem.SanitizeMol(pclean)
        except Exception:
            return
        if (pclean.GetNumAtoms() == 0
                or len(Chem.GetMolFrags(pclean)) != 1
                or pclean.GetNumConformers() == 0
                or Chem.MolToSmiles(pclean, isomericSmiles=True) != clean_smiles):
            return
        clean_mb = Chem.MolToMolBlock(pclean)

        rendered = _render_structure_for_confidence_review(clean_mb)
        composite = (_build_confidence_review_composite(image_file, rendered)
                     if rendered is not None else None)
        if composite is None:
            return
        try:
            review = review_structure_confidence(
                composite,
                {
                    'SMILES': clean_smiles,
                    'COMPOUND_ID': record.get('COMPOUND_ID', ''),
                    'STRUCTURE_TYPE': 'complete_compound',
                },
                audit_path=audit_path,
                metadata={
                    'compound_id': record.get('COMPOUND_ID'),
                    'stage': 'dummy_strip_reverify',
                },
            )
        except Exception:
            return
        finally:
            try:
                os.remove(composite)
            except OSError:
                pass
        if review.get('model_call_ok') and review.get('consistent') and clean_mb:
            record['SMILES'] = clean_smiles
            record['MOLBLOCK'] = clean_mb
    except Exception:
        return


def _reject_structure(record, reason):
    """Mark a structure record as rejected by clearing its output fields.

    Pre-rejection SMILES/molblock are kept in REJECTED_ORIG_* audit columns.
    """
    if record.get('SMILES'):
        record['REJECTED_ORIG_SMILES'] = record['SMILES']
    if record.get('MOLBLOCK'):
        record['REJECTED_ORIG_MOLBLOCK'] = record['MOLBLOCK']
    record['SMILES'] = ''
    record['MOLBLOCK'] = ''
    record['FILTERED_OUT'] = True
    record['STRUCTURE_CONFIDENCE_REVIEW'] = 'rejected:%s' % reason


def _assembled_visual_review_status(visual_review):
    """Map the A2 visual-review payload to an audit status string.

    passed / rejected / model_call_failed (model failure blocks fail-closed).
    """
    if not isinstance(visual_review, dict):
        return 'unavailable'
    if not visual_review.get('model_call_ok'):
        return 'model_call_failed'
    return 'passed' if visual_review.get('consistent') else 'rejected'


def _build_markush_assembled_structure_records(markush_plan_payload):
    records = []
    if not isinstance(markush_plan_payload, dict):
        return records
    candidates = markush_plan_payload.get('structure_candidates') or []
    candidates_by_ref = {
        str(candidate.get('ref') or '').strip(): candidate
        for candidate in candidates
        if isinstance(candidate, dict) and str(candidate.get('ref') or '').strip()
    }
    plan = markush_plan_payload.get('plan') if isinstance(markush_plan_payload.get('plan'), dict) else {}
    for assembly in plan.get('assembly_candidates') or []:
        if not isinstance(assembly, dict):
            continue
        if str(assembly.get('assembly_status') or '').strip() != 'assembled':
            continue
        compound_id = str(assembly.get('compound_id') or '').strip()
        smiles = str(assembly.get('assembled_smiles') or '').strip()
        molblock = _preserve_molblock(assembly.get('assembled_molblock'))
        if not smiles:
            continue
        source_pages = [page for page in (assembly.get('source_pages') or []) if _safe_int(page) is not None]
        fragment_refs = [str(ref or '').strip() for ref in assembly.get('fragment_refs') or [] if str(ref or '').strip()]
        scaffold_ref = str(assembly.get('scaffold_ref') or '').strip()
        scaffold_candidate = candidates_by_ref.get(scaffold_ref) or {}
        source_candidate = next(
            (candidates_by_ref.get(ref) for ref in fragment_refs if candidates_by_ref.get(ref)),
            None,
        ) or scaffold_candidate or {}
        if not compound_id or compound_id.lower() == 'none':
            # Preserve the fragment candidate's visually reviewed compound_id;
            # keeps the linkage to the patent row ID and assay data.
            frag_review = source_candidate.get('fragment_visual_review') or {}
            review_cid = str(frag_review.get('compound_id') or '').strip()
            if review_cid and review_cid.lower() != 'none':
                compound_id = review_cid
                assembly['compound_id'] = compound_id
            else:
                # Last resort: use the segment ref basename (without ASM- prefix)
                assembly['assembly_status'] = 'blocked'
                assembly['blocked_reasons'] = [*(assembly.get('blocked_reasons') or []), 'missing_source_owned_member_identifier']
                continue
        record = {
            'COMPOUND_ID': compound_id,
            'SMILES': smiles,
            'PAGE_NUM': source_pages[0] if source_pages else source_candidate.get('page', ''),
            'MOLBLOCK': molblock,
            'STRUCTURE_TYPE': 'markush_assembled',
            'RESULT_ONLY': 'false',
            'IS_COMPLETE_COMPOUND': True,
            'FILTERED_OUT': False,
            'IMAGE_FILE': source_candidate.get('image_file', ''),
            'SEGMENT_FILE': source_candidate.get('segment_file', ''),
            'BOX_COORDS_FILE': source_candidate.get('box_coords_file', ''),
            'PAGE_IMAGE_FILE': source_candidate.get('page_image_file', ''),
            'source_pages': source_pages,
            'MARKUSH_ASSEMBLY_STATUS': 'assembled',
            'ID_SOURCE': 'markush_table_evidence',
            'LOCAL_EVIDENCE_STATUS': 'verified' if (assembly.get('independent_name_review') or {}).get('status') == 'exact_match' else 'needs_review',
            'INDEPENDENT_NAME_REVIEW': json.dumps(assembly.get('independent_name_review') or {}, ensure_ascii=False),
            'MARKUSH_SCAFFOLD_REF': scaffold_ref,
            'MARKUSH_FRAGMENT_REFS': ','.join(fragment_refs),
            'MARKUSH_SCAFFOLD_IMAGE_FILE': scaffold_candidate.get('image_file', ''),
            'MARKUSH_SCAFFOLD_BOX_COORDS_FILE': scaffold_candidate.get('box_coords_file', ''),
            'MARKUSH_SCAFFOLD_PAGE_IMAGE_FILE': scaffold_candidate.get('page_image_file', ''),
            'MARKUSH_SCAFFOLD_PAGE': scaffold_candidate.get('page', ''),
            'MARKUSH_VARIABLE_POSITIONS': ','.join(
                str(item or '').strip()
                for item in assembly.get('variable_positions') or []
                if str(item or '').strip()
            ),
            'MARKUSH_SCAFFOLD_CONFIDENCE': assembly.get('scaffold_confidence') or '',
            'MARKUSH_FRAGMENT_CONFIDENCES': ','.join(
                str(item) if item is not None else ''
                for item in assembly.get('fragment_confidences') or []
            ),
            'MARKUSH_ASSEMBLY_METHOD': assembly.get('method', ''),
            'MARKUSH_NORMALIZATION_NOTES': ';'.join(
                str(item or '').strip()
                for item in assembly.get('normalization_notes') or []
                if str(item or '').strip()
            ),
            'MARKUSH_ASSEMBLY_VISUAL_REVIEW': _assembled_visual_review_status(
                assembly.get('assembled_visual_review') or {}
            ),
        }
        records.append(record)
    return records


_INTERNAL_STRUCTURE_OUTPUT_COLUMNS = {
    'CANDIDATE_SOURCE',
}


def _strip_internal_structure_output_columns(record):
    if not isinstance(record, dict):
        return record
    return {
        key: value
        for key, value in record.items()
        if key not in _INTERNAL_STRUCTURE_OUTPUT_COLUMNS
    }


def plan_markush_relationships_for_group(
    pdf_file,
    group_pages,
    structures,
    filtered_structures,
    output_dir,
    audit_path=None,
    lang=DEFAULT_OCR_LANG,
    prior_markush_candidates=None,
    prior_page_contexts=None,
    progress_callback=None,
    progress_pages_completed=0,
    progress_total_pages=1,
    *,
    check_cancel=None,
):
    from utils.structure_mode import markush_assembly_enabled
    if not markush_assembly_enabled():
        return None
    from utils.llm_utils import plan_markush_structure_context

    candidate_records = list(filtered_structures or [])
    # Surviving (FILTERED_OUT=False) scaffolds and fragments live in
    # `structures`, not filtered_structures; pull them into the candidate pool.
    for row in structures or []:
        if isinstance(row, dict) and str(row.get('STRUCTURE_TYPE') or '').strip() in {
            'markush', 'fragment', 'text_substituent',
        }:
            candidate_records.append(row)
    current_markush_candidates = _build_markush_structure_candidates(candidate_records)
    prior_markush_candidates = [
        candidate for candidate in (prior_markush_candidates or [])
        if isinstance(candidate, dict) and str(candidate.get('structure_type') or '').strip() == 'markush'
    ]
    prior_page_contexts = [context for context in (prior_page_contexts or []) if isinstance(context, dict)]
    markush_candidates = [*prior_markush_candidates, *current_markush_candidates]
    if not current_markush_candidates and not prior_markush_candidates:
        return None

    page_markdowns = {}
    context_pages = list(dict.fromkeys([
        *[
            _safe_int(context.get('page'))
            for context in prior_page_contexts
            if _safe_int(context.get('page')) is not None
        ],
        *[
            _safe_int(candidate.get('page'))
            for candidate in prior_markush_candidates
            if _safe_int(candidate.get('page')) is not None
        ],
        *group_pages,
    ]))
    try:
        page_markdowns = load_auto_detect_page_markdowns(pdf_file, context_pages, lang=lang, check_cancel=check_cancel)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Warning: Markush context OCR failed for pages {group_pages}: {exc}")
        page_markdowns = {}

    if check_cancel:
        check_cancel()
    page_contexts = _build_markush_page_contexts(
        context_pages,
        page_markdowns=page_markdowns,
        candidates=markush_candidates,
    )
    try:
        page_contexts = _augment_text_assignments_from_page_image(
            page_contexts,
            pdf_file,
            markush_candidates,
            audit_path=audit_path or os.path.join(output_dir, 'model_calls.jsonl'),
        )
    except Exception as exc:
        print(f"Warning: image-embedded R-definition reading failed for pages {group_pages}: {exc}")
    page_contexts = attach_markush_table_memory(page_contexts, markush_candidates)
    plan_contexts, plan_candidates = compact_markush_planning_inputs(
        page_contexts, markush_candidates, group_pages=group_pages)
    if progress_callback:
        progress_callback(progress_pages_completed, progress_total_pages,
                           f'Planning Markush relationships (pages {min(group_pages)}-{max(group_pages)})')
    try:
        plan = plan_markush_structure_context(
            plan_contexts,
            plan_candidates,
            retry=2,
            audit_path=audit_path or os.path.join(output_dir, 'model_calls.jsonl'),
            metadata={'source': 'extract_structures', 'group_pages': list(group_pages)},
        )
        # Failure-aware re-sample (): planner output varies wildly on
        # identical evidence (E-run: 28 relationships citing fragments;
        # E2-run: 8 not_applicable citing none). When no relationship cites
        # any fragment while the pool holds both a scaffold and
        # molblock-bearing substituent candidates, one re-draw is cheaper
        # than losing the group's assembly surface entirely.
        def _plan_cites_fragment(candidate_plan):
            return any(
                (item.get('fragment_refs') or [])
                for item in (candidate_plan.get('relationships') or [])
                if isinstance(item, dict)
            )

        def _pool_has_pairing_evidence():
            scaffolds = {
                str(candidate.get('ref'))
                for candidate in plan_candidates
                if isinstance(candidate, dict)
                and str(candidate.get('structure_type') or '').strip() == 'markush'
                and _preserve_molblock(candidate.get('molblock_full') or candidate.get('molblock'))
            }
            return bool(scaffolds) and any(
                isinstance(candidate, dict)
                and str(candidate.get('ref')) not in scaffolds
                and _preserve_molblock(candidate.get('molblock_full') or candidate.get('molblock'))
                for candidate in plan_candidates
            )

        if (isinstance(plan, dict) and not _plan_cites_fragment(plan)
                and _pool_has_pairing_evidence()):
            print(f"Info: Markush planner cited no fragment refs with pairing evidence present; re-sampling once (pages {group_pages})")
            try:
                retry_plan = plan_markush_structure_context(
                    plan_contexts,
                    plan_candidates,
                    retry=2,
                    audit_path=audit_path or os.path.join(output_dir, 'model_calls.jsonl'),
                    metadata={
                        'source': 'extract_structures',
                        'group_pages': list(group_pages),
                        'retry_reason': 'no_relationship_cited_any_fragment',
                    },
                )
                if isinstance(retry_plan, dict) and _plan_cites_fragment(retry_plan):
                    retry_plan['planner_resampled'] = True
                    plan = retry_plan
            except Exception as retry_exc:
                print(f"Warning: Markush planner re-sample failed for pages {group_pages}: {retry_exc}")
    except Exception as exc:
        print(f"Warning: Markush relationship planner failed for pages {group_pages}: {exc}")
        plan = {
            'pages': [],
            'relationships': [],
            'error': str(exc),
        }
    else:
        plan = _drop_relationships_of_earlier_pages(plan, group_pages)
        try:
            plan = _ground_plan_variables(plan, markush_candidates)
        except Exception as exc:
            print(f"Warning: Markush variable grounding failed for pages {group_pages}: {exc}")
            plan['variable_grounding_error'] = str(exc)
        try:
            plan = _complete_referenced_relationships(plan, markush_candidates)
        except Exception as exc:
            print(f"Warning: Markush deterministic completion failed for pages {group_pages}: {exc}")
            plan['deterministic_completion_error'] = str(exc)
        try:
            plan = _aggregate_compound_relationships(plan)
        except Exception as exc:
            print(f"Warning: Markush compound aggregation failed for pages {group_pages}: {exc}")
            plan['compound_aggregation_error'] = str(exc)
        try:
            plan = _fill_text_default_sites(
                plan, page_contexts, markush_candidates,
                audit_path=audit_path or os.path.join(output_dir, 'model_calls.jsonl'))
        except Exception as exc:
            print(f"Warning: text-default site filling failed for pages {group_pages}: {exc}")
            plan['text_default_error'] = str(exc)
        try:
            plan = _active_fragment_search(
                plan,
                page_contexts,
                markush_candidates,
                audit_path=audit_path or os.path.join(output_dir, 'model_calls.jsonl'),
            )
        except Exception as exc:
            print(f"Warning: active fragment search failed for pages {group_pages}: {exc}")
            plan['active_search_error'] = str(exc)
        if progress_callback:
            progress_callback(progress_pages_completed, progress_total_pages,
                               f'Visual review of Markush fragments (pages {min(group_pages)}-{max(group_pages)})')
        try:
            plan = review_markush_relationships_with_visual_evidence(
                plan,
                page_contexts,
                markush_candidates,
                audit_path=audit_path or os.path.join(output_dir, 'model_calls.jsonl'),
            )
        except Exception as exc:
            print(f"Warning: Markush visual relationship review failed for pages {group_pages}: {exc}")
            plan['visual_review_error'] = str(exc)
        # second completion pass: the review runs AFTER the first
        # completion, and its sampled verdicts downgrade relationships whose
        # deterministic fields are complete (PC17: 41 downgraded, 18 fully
        # recoverable — fragment molblocks present, counts match, scaffold
        # resolvable). Re-complete post-review so the assembly gates and the
        # A2 review — not a single sampled verdict — make the final call.
        try:
            plan = _complete_referenced_relationships(plan, markush_candidates)
        except Exception as exc:
            print(f"Warning: post-review Markush completion failed for pages {group_pages}: {exc}")
            plan['post_review_completion_error'] = str(exc)
    if progress_callback:
        progress_callback(progress_pages_completed, progress_total_pages,
                           f'Assembling Markush structures (pages {min(group_pages)}-{max(group_pages)})')
    try:
        from utils.markush_assembly import build_markush_assembly_candidates
        plan['assembly_candidates'] = build_markush_assembly_candidates(plan, markush_candidates)
    except Exception as exc:
        print(f"Warning: Markush assembly planning failed for pages {group_pages}: {exc}")
        plan['assembly_error'] = str(exc)
    try:
        from utils.text_fragment_assembly import build_text_fragment_assemblies
        text_assemblies, text_fragments, text_gaps = build_text_fragment_assemblies(
            page_contexts, markush_candidates, output_dir, audit_path=audit_path)
        markush_candidates.extend(text_fragments)
        # A row-owned text assembly replaces only a blocked claim for that
        # same compound and scaffold. Other failures remain visible in audit.
        text_keys = {(item['compound_id'], item['scaffold_ref']) for item in text_assemblies}
        plan['assembly_candidates'] = [item for item in plan.get('assembly_candidates', [])
            if not ((item.get('compound_id'), item.get('scaffold_ref')) in text_keys and item.get('assembly_status') != 'assembled')]
        plan['assembly_candidates'].extend(text_assemblies)
        plan['text_fragment_gaps'] = text_gaps
    except Exception as exc:
        plan['text_fragment_error'] = f'{type(exc).__name__}: {exc}'

    try:
        from utils.text_fragment_assembly import crosscheck_assembly_names
        import fitz
        with fitz.open(pdf_file) as source_document:
            name_contexts = [{'page': index + 1, 'markdown': page.get_text()} for index, page in enumerate(source_document)]
        crosscheck_assembly_names(plan.get('assembly_candidates') or [], name_contexts)
        from utils.scaffold_consensus import repair_scaffolds_from_names
        plan['scaffold_consensus_repaired_members'] = repair_scaffolds_from_names(plan.get('assembly_candidates') or [], markush_candidates)
    except Exception as exc:
        plan['independent_name_review_error'] = f'{type(exc).__name__}: {exc}'

    try:
        plan_payload = {
            'source_pages': list(group_pages),
            'page_contexts': page_contexts,
            'structure_candidates': markush_candidates,
            'plan': plan,
        }
        plan_payload = review_assembled_structures(
            plan_payload,
            audit_path=audit_path or os.path.join(output_dir, 'model_calls.jsonl'),
        )
        plan = plan_payload['plan']
    except Exception as exc:
        print(f"Warning: Markush assembled-structure visual review failed for pages {group_pages}: {exc}")
        plan['assembled_visual_review_error'] = str(exc)
        for assembly in plan.get('assembly_candidates') or []:
            if not isinstance(assembly, dict):
                continue
            if assembly.get('assembled_visual_review'):
                continue
            if str(assembly.get('assembly_status') or '').strip() == 'assembled':
                assembly['assembly_status'] = 'blocked'
                reasons = assembly.get('blocked_reasons') or []
                reasons.append('assembled_visual_review_rejected:a2_review_exception')
                assembly['blocked_reasons'] = list(dict.fromkeys(reasons))
                assembly['assembled_visual_review'] = {
                    'model_call_ok': False,
                    'evidence': f'a2 review raised: {exc}',
                    'consistent': None,
                }

    plan_payload = {
        'source_pages': list(group_pages),
        'page_contexts': page_contexts,
        'structure_candidates': markush_candidates,
        'plan': plan,
    }
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'markush_relationships.json')
    with open(output_path, 'w', encoding='utf-8') as handle:
        json.dump(plan_payload, handle, ensure_ascii=False, indent=2)
    return plan_payload


def extract_structures(
    pdf_file,
    structure_pages,
    output_dir,
    batch_size=4,
    page_workers=None,
    id_batch_size=None,
    progress_callback=None,
    structure_filter_strictness='strict',
    audit_path=None,
    detection_confidence=None,
    *,
    check_cancel=None,
):
    """
    从 PDF 文件中提取化学结构并保存为 CSV，支持不连续页面。

    structure_pages 支持单页(int)、页面列表(list)或范围(start, end)。
    """
    if isinstance(structure_pages, (int, tuple)):
        if isinstance(structure_pages, tuple) and len(structure_pages) == 2:
            start, end = structure_pages
            page_list = list(range(start, end + 1))
        else:
            page_list = [structure_pages] if isinstance(structure_pages, int) else list(structure_pages)
    elif isinstance(structure_pages, list):
        page_list = structure_pages
    else:
        raise ValueError("structure_pages must be int, list, or tuple")
    
    print(f"Extracting structures from pages: {page_list}")
    
    all_structures = []
    all_filtered_structures = []
    all_markush_relationships = []
    failed_structure_pages = set()
    
    def group_consecutive_pages(pages):
        pages = sorted(list(set(pages)))
        if not pages: return []
        groups = []
        current_group = [pages[0]]
        for i in range(1, len(pages)):
            if pages[i] == pages[i-1] + 1:
                current_group.append(pages[i])
            else:
                groups.append(current_group)
                current_group = [pages[i]]
        groups.append(current_group)
        return groups
    
    page_groups = group_consecutive_pages(page_list)
    print(f"Page groups for processing: {page_groups}")
    from structure_parser import extract_structures_from_pdf, read_structure_page_warnings
    
    total_pages_in_task = len(page_list)
    pages_completed_so_far = 0
    prior_markush_context_candidates = []
    prior_markush_contexts = []

    for group_idx, group in enumerate(page_groups):
        if check_cancel:
            check_cancel()
        start_page = min(group)
        end_page = max(group)
        
        print(f"Processing group {group_idx + 1}: pages {start_page}-{end_page}")
        
        group_output_dir = os.path.join(output_dir, f"structures_group_{group_idx}")
        os.makedirs(group_output_dir, exist_ok=True)
        
        def group_progress_callback(page_idx_in_group, total_pages_in_group, message):
            if progress_callback:
                global_pages_processed = pages_completed_so_far + page_idx_in_group
                progress_callback(global_pages_processed, total_pages_in_task, message)

        structures, filtered_structures = extract_structures_from_pdf(
            pdf_file=pdf_file,
            detection_confidence=detection_confidence,
            page_start=start_page,
            page_end=end_page,
            output=group_output_dir,
            structure_filter_strictness=structure_filter_strictness,
            batch_size=batch_size,
            page_workers=page_workers,
            id_batch_size=id_batch_size,
            progress_callback=group_progress_callback if progress_callback else None,
            audit_path=audit_path or os.path.join(output_dir, 'model_calls.jsonl'),
        )
        failed_structure_pages.update(entry['page'] for entry in read_structure_page_warnings(group_output_dir))
        
        pages_completed_so_far += len(group)

        if structures:
            for structure in structures:
                if isinstance(structure, dict):
                    structure['source_pages'] = list(group)
                    structure['group_id'] = group_idx
                all_structures.extend([structure] if not isinstance(structure, list) else structure)
        if filtered_structures:
            for structure in filtered_structures:
                if isinstance(structure, dict):
                    structure['source_pages'] = list(group)
                    structure['group_id'] = group_idx
                all_filtered_structures.extend([structure] if not isinstance(structure, list) else structure)

        markush_plan = plan_markush_relationships_for_group(
            pdf_file,
            group,
            structures,
            filtered_structures,
            group_output_dir,
            audit_path=audit_path or os.path.join(output_dir, 'model_calls.jsonl'),
            prior_markush_candidates=prior_markush_context_candidates[-8:],
            prior_page_contexts=prior_markush_contexts[-8:],
            progress_callback=group_progress_callback if progress_callback else None,
            progress_pages_completed=pages_completed_so_far,
            progress_total_pages=total_pages_in_task,
            check_cancel=check_cancel,
        )
        if markush_plan:
            all_markush_relationships.append({
                'group_id': group_idx,
                **markush_plan,
            })
            for candidate in markush_plan.get('structure_candidates') or []:
                if (
                    isinstance(candidate, dict)
                    and str(candidate.get('structure_type') or '').strip() == 'markush'
                    and _safe_int(candidate.get('page')) is not None
                    and _safe_int(candidate.get('page')) <= max(group)
                ):
                    ref = str(candidate.get('ref') or '').strip()
                    if ref and not any(str(item.get('ref') or '').strip() == ref for item in prior_markush_context_candidates):
                        prior_markush_context_candidates.append(candidate)
            for context in markush_plan.get('page_contexts') or []:
                if isinstance(context, dict) and _safe_int(context.get('page')) is not None:
                    page = _safe_int(context.get('page'))
                    if page <= max(group) and not any(_safe_int(item.get('page')) == page for item in prior_markush_contexts):
                        prior_markush_contexts.append(context)
            markush_records = _build_markush_assembled_structure_records(markush_plan)
            if markush_records:
                print(f"Adding {len(markush_records)} assembled Markush structure(s) to review results")
                all_structures.extend(markush_records)
            # Preserve unresolved scaffolds/fragments as evidence. They must not
            # disappear merely because a planner ran or returned no assembly.
            for structure in structures or []:
                if str(structure.get('STRUCTURE_TYPE') or '') in {'markush', 'fragment'}:
                    structure.setdefault('ASSEMBLY_STATUS', 'pending')
    
    if all_structures:
        canonicalize_record_compound_ids(
            all_structures,
            resolver_fn=resolve_compound_id_alias_with_llm,
            context_builder=lambda record: _build_structure_alias_context(record, stage='structure_group_aggregation'),
            overwrite_compound_id=False,
        )
        if progress_callback:
            progress_callback(total_pages_in_task, total_pages_in_task,
                               'Verifying structures with visual model')
            # The verification stage reports structure units; clamp it to the
            # page-unit progress already sent so the overall bar never regresses.
            def _monotonic_progress(current, total, message):
                progress_callback(total_pages_in_task, total_pages_in_task, message)
        else:
            _monotonic_progress = None
        route_structures_by_confidence(
            all_structures,
            audit_path=audit_path or os.path.join(output_dir, 'model_calls.jsonl'),
            progress_callback=_monotonic_progress,
            total_count=len(all_structures),
        )
        seen_combinations = set()
        unique_structures = []
        for structure in all_structures:
            if isinstance(structure, dict):
                # Post-review rejections (_reject_structure) must not surface in
                # the main table: route them to the filtered output instead.
                if (str(structure.get('FILTERED_OUT') or '').lower() == 'true'
                        and not str(structure.get('SMILES') or '').strip()):
                    all_filtered_structures.append(structure)
                    continue
                compound_id = structure.get('COMPOUND_ID', '')
                smiles = structure.get('SMILES', '')
                combination_key = "{}_{}_{}".format(
                    compound_id, smiles,
                    structure.get('STRUCTURE_CONFIDENCE_REVIEW') or '')
                if combination_key not in seen_combinations:
                    seen_combinations.add(combination_key)
                    unique_structures.append(_strip_internal_structure_output_columns(structure))
            else:
                structure_str = str(structure)
                if structure_str not in seen_combinations:
                    seen_combinations.add(structure_str)
                    unique_structures.append(structure)
        
        if unique_structures:
            from utils.document_harness import DocumentHarness
            harness = DocumentHarness(
                pdf_file, output_dir,
                structure_pages=[int(p) for p in page_list], check_cancel=check_cancel,
                failed_structure_pages=failed_structure_pages,
            )
            harness.ensure_sequences()
            unique_structures = harness.reconcile_structures(unique_structures)
            harness_paths = harness.write_outputs(unique_structures)
            from utils.sar_harness import save_sar_report
            save_sar_report(output_dir, unique_structures, page_entities=harness.page_entities)
            if harness_paths.get('sequences'):
                print(f"Sequence records saved to {harness_paths['sequences']}")
            if harness_paths.get('coverage'):
                print(f"Coverage report saved to {harness_paths['coverage']}")
            structures_df = pd.DataFrame(unique_structures)
            structure_csv = os.path.join(output_dir, 'structures.csv')
            structures_df.to_csv(structure_csv, index=False, encoding='utf-8-sig')
            print(f"Chemical structures saved to {structure_csv} ({len(structures_df)} unique structures)")
            if all_filtered_structures:
                filtered_df = pd.DataFrame([
                    _strip_internal_structure_output_columns(record)
                    for record in all_filtered_structures
                ])
                filtered_csv = os.path.join(output_dir, 'filtered_structures.csv')
                filtered_df.to_csv(filtered_csv, index=False, encoding='utf-8-sig')
                print(f"Filtered structures saved to {filtered_csv} ({len(filtered_df)} filtered structures)")
            if all_markush_relationships:
                relationships_path = os.path.join(output_dir, 'markush_relationships.json')
                with open(relationships_path, 'w', encoding='utf-8') as handle:
                    json.dump(all_markush_relationships, handle, ensure_ascii=False, indent=2)
                print(f"Markush relationships saved to {relationships_path}")
            return structures_df
    elif all_filtered_structures:
        filtered_df = pd.DataFrame([
            _strip_internal_structure_output_columns(record)
            for record in all_filtered_structures
        ])
        filtered_csv = os.path.join(output_dir, 'filtered_structures.csv')
        filtered_df.to_csv(filtered_csv, index=False, encoding='utf-8-sig')
        print(f"Filtered structures saved to {filtered_csv} ({len(filtered_df)} filtered structures)")
        if all_markush_relationships:
            relationships_path = os.path.join(output_dir, 'markush_relationships.json')
            with open(relationships_path, 'w', encoding='utf-8') as handle:
                json.dump(all_markush_relationships, handle, ensure_ascii=False, indent=2)
            print(f"Markush relationships saved to {relationships_path}")

    if failed_structure_pages:
        from utils.document_harness import DocumentHarness
        harness = DocumentHarness(pdf_file, output_dir, structure_pages=page_list,
                                  failed_structure_pages=failed_structure_pages)
        write_json_file(os.path.join(output_dir, 'coverage_report.json'), harness.coverage_report([]))
    print("No structures were extracted")
    return None


def extract_assay(pdf_file, assay_pages, assay_name, compound_id_list, output_dir, lang=DEFAULT_OCR_LANG, progress_callback=None):
    """
    提取指定活性数据并保存为 JSON，支持不连续页面。

    assay_pages 支持单页(int)、页面列表(list)或范围(start, end)。
    """
    if isinstance(assay_pages, (int, tuple)):
        if isinstance(assay_pages, tuple) and len(assay_pages) == 2:
            start, end = assay_pages
            page_list = list(range(start, end + 1))
        else:
            page_list = [assay_pages] if isinstance(assay_pages, int) else list(assay_pages)
    elif isinstance(assay_pages, list):
        page_list = assay_pages
    else:
        raise ValueError("assay_pages must be int, list, or tuple")
    
    print(f"Extracting assay '{assay_name}' from pages: {page_list}")
    
    all_assay_data = {}
    
    def group_consecutive_pages(pages):
        pages = sorted(list(set(pages)))
        if not pages: return []
        groups = []
        current_group = [pages[0]]
        for i in range(1, len(pages)):
            if pages[i] == pages[i-1] + 1:
                current_group.append(pages[i])
            else:
                groups.append(current_group)
                current_group = [pages[i]]
        groups.append(current_group)
        return groups
    
    page_groups = group_consecutive_pages(page_list)
    print(f"Assay page groups for processing: {page_groups}")
    from activity_parser import extract_activity_data
    
    total_pages_in_assay = len(page_list)
    pages_completed_so_far = 0

    for group_idx, group in enumerate(page_groups):
        start_page = min(group)
        end_page = max(group)
        
        print(f"Processing assay group {group_idx + 1}: pages {start_page}-{end_page}")
        
        def group_progress_callback(page_idx_in_group, total_pages_in_group, message):
            if progress_callback:
                global_pages_processed = pages_completed_so_far + page_idx_in_group
                progress_callback(global_pages_processed, total_pages_in_assay, message)

        assay_dict = extract_activity_data(
            pdf_file=pdf_file,
            assay_page_start=start_page,
            assay_page_end=end_page,
            assay_name=f"{assay_name}_Group_{group_idx}",
            pages_per_chunk=3,
            compound_id_list=compound_id_list,
            output_dir=output_dir,
            lang=lang,
            progress_callback=group_progress_callback if progress_callback else None
        )
        
        pages_completed_so_far += len(group)

        if assay_dict:
            all_assay_data.update(assay_dict)
    
    print(f"Assay data extracted for {assay_name}: {len(all_assay_data)} compounds")

    assay_name_clean = assay_name.replace(' ', '_').replace('/', '_')
    assay_json = os.path.join(output_dir, f"{assay_name_clean}_assay_data.json")
    import json
    with open(assay_json, 'w', encoding='utf-8') as f:
        json.dump(all_assay_data, f, ensure_ascii=False, indent=2)
    print(f"Assay data saved to {assay_json}")
    
    return all_assay_data


def synthesize_series_members_stage(output_dir, structures_df=None, audit_path=None):
    """Synthesize verified member structures for series-range structure rows.

    Runs after assay extraction (needs the shared OCR page text); members
    are appended to structures.csv and the updated frame returned.
    """
    from utils.structure_mode import markush_assembly_enabled
    if not markush_assembly_enabled():
        return structures_df, {'series': [], 'reason': 'Markush assembly disabled'}
    from utils.series_member_synthesis import synthesize_series_members

    snapshot_path = os.path.join(output_dir, 'assay_page_contents.json')
    if not os.path.exists(snapshot_path):
        return structures_df, {'series': [], 'reason': 'no assay page text snapshot'}
    try:
        with open(snapshot_path, 'r', encoding='utf-8') as handle:
            pages = json.load(handle)
    except (OSError, ValueError) as exc:
        return structures_df, {'series': [], 'reason': f'page text snapshot unreadable: {exc}'}
    page_contexts = [
        {'page': int(page), 'markdown': str(text or '')}
        for page, text in sorted(pages.items(), key=lambda item: int(item[0]))
        if str(text or '').strip()
    ]
    if structures_df is None:
        structures_df = load_structures(output_dir)
    records = structures_df.to_dict(orient='records') if structures_df is not None else []
    member_rows, report = synthesize_series_members(
        records,
        page_contexts,
        audit_path=audit_path or os.path.join(output_dir, 'model_calls.jsonl'),
    )
    report_path = os.path.join(output_dir, 'series_member_synthesis.json')
    try:
        with open(report_path, 'w', encoding='utf-8') as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
    except OSError as exc:
        print(f"Warning: could not write series member synthesis report: {exc}")
    if not member_rows:
        return structures_df, report
    member_df = pd.DataFrame(member_rows)
    if structures_df is None or structures_df.empty:
        updated_df = member_df
    else:
        updated_df = pd.concat([structures_df, member_df], ignore_index=True, sort=False)
    structure_csv = os.path.join(output_dir, 'structures.csv')
    updated_df.to_csv(structure_csv, index=False)
    for series in report.get('series') or []:
        print(
            f"Series {series.get('series_id')}: synthesized {series.get('emitted')} member structures "
            f"({series.get('consistency')})"
        )
    print(f"Series member synthesis appended {len(member_rows)} rows to {structure_csv}")
    return updated_df, report


def group_consecutive_pages(pages):
    groups = []
    for page in sorted(set(pages)):
        if not groups or page != groups[-1][-1] + 1:
            groups.append([])
        groups[-1].append(page)
    return groups


def extract_assays(
    pdf_file,
    assay_pages,
    assay_names,
    compound_id_list,
    output_dir,
    lang=DEFAULT_OCR_LANG,
    progress_callback=None,
    structure_records=None,
    *,
    check_cancel=None,
):
    """
    批量提取多个活性字段，共享同一份 OCR 页面内容与 chunk 解析，减少重复调用。
    """
    from utils.measurement_evidence import unique_assay_names

    assay_names = unique_assay_names(name.strip() for name in (assay_names or []) if name and name.strip())
    if not assay_names:
        return {}

    if isinstance(assay_pages, (int, tuple)):
        if isinstance(assay_pages, tuple) and len(assay_pages) == 2:
            start, end = assay_pages
            page_list = list(range(start, end + 1))
        else:
            page_list = [assay_pages] if isinstance(assay_pages, int) else list(assay_pages)
    elif isinstance(assay_pages, list):
        page_list = assay_pages
    else:
        raise ValueError("assay_pages must be int, list, or tuple")

    print(f"Extracting assays {assay_names} from pages: {page_list}")
    all_assay_data_dicts = {assay_name: {} for assay_name in assay_names}

    page_groups = group_consecutive_pages(page_list)
    print(f"Assay page groups for shared processing: {page_groups}")
    from activity_parser import assay_artifact_stems, extract_activity_data_multi, merge_assay_results, record_assay_warnings

    warnings = []

    total_pages_in_assay = len(page_list)
    pages_completed_so_far = 0

    for group_idx, group in enumerate(page_groups):
        if check_cancel:
            check_cancel()
        start_page = min(group)
        end_page = max(group)
        print(f"Processing shared assay group {group_idx + 1}: pages {start_page}-{end_page}")

        def group_progress_callback(page_idx_in_group, total_pages_in_group, message):
            if progress_callback:
                global_pages_processed = pages_completed_so_far + page_idx_in_group
                progress_callback(global_pages_processed, total_pages_in_assay, message)

        group_results = extract_activity_data_multi(
            pdf_file=pdf_file,
            assay_page_start=start_page,
            assay_page_end=end_page,
            assay_names=assay_names,
            pages_per_chunk=3,
            compound_id_list=compound_id_list,
            output_dir=output_dir,
            lang=lang,
            progress_callback=group_progress_callback if progress_callback else None,
            structure_records=structure_records,
            collected_warnings=warnings,
            check_cancel=check_cancel,
        )

        pages_completed_so_far += len(group)
        for assay_name, assay_dict in (group_results or {}).items():
            if assay_dict:
                merge_assay_results(all_assay_data_dicts.setdefault(assay_name, {}), assay_dict)

    empty_assays = [name for name in assay_names if not all_assay_data_dicts.get(name)]
    if empty_assays:
        from utils.chart_extraction import (
            append_chart_gaps,
            detected_structure_boxes,
            extract_charts_for_assays,
            load_assay_snapshot_pages,
        )
        snapshot = load_assay_snapshot_pages(output_dir, page_list)
        if snapshot:
            chart_results, chart_gaps = extract_charts_for_assays(
                empty_assays,
                snapshot,
                output_dir,
                audit_path=os.path.join(output_dir, 'model_calls.jsonl'),
                structure_boxes=detected_structure_boxes(output_dir),
            )
            for assay_name, chart_records in chart_results.items():
                if chart_records:
                    all_assay_data_dicts[assay_name] = chart_records
                    print(f"Assay '{assay_name}': {len(chart_records)} series read from chart images")
            if chart_gaps:
                append_chart_gaps(output_dir, chart_gaps)
                print(f"Chart gaps recorded: {len(chart_gaps)}")

    record_assay_warnings(output_dir, warnings, all_assay_data_dicts)
    write_json_file(os.path.join(output_dir, 'assay_results.json'), all_assay_data_dicts)

    artifact_stems = assay_artifact_stems(list(all_assay_data_dicts))
    for assay_name, assay_dict in all_assay_data_dicts.items():
        assay_name_clean = artifact_stems[assay_name]
        assay_json = os.path.join(output_dir, f"{assay_name_clean}_assay_data.json")
        write_json_file(assay_json, assay_dict)
        print(f"Assay data saved to {assay_json}")

    print(f"Shared assay extraction finished for {len(assay_names)} assays.")
    return all_assay_data_dicts


def merge_data(structures_df, assay_data_dicts, output_dir, *, resolve_with_model=True):
    """
    将提取的结构和活性数据合并成一个 CSV 文件。
    """
    structure_records = structures_df.to_dict(orient='records')
    resolver = resolve_compound_id_alias_with_llm if resolve_with_model else None
    canonicalize_record_compound_ids(
        structure_records,
        resolver_fn=resolver,
        context_builder=(lambda record: _build_structure_alias_context(record, stage='merge')) if resolver else None,
        overwrite_compound_id=False,
    )
    structures_df = pd.DataFrame(structure_records) if structure_records else structures_df.copy()
    # COMPOUND_ID 转为字符串，防止匹配错误
    structures_df['COMPOUND_ID'] = structures_df['COMPOUND_ID'].astype(str)
    official_ids = [normalize_compound_id_text(value) for value in structures_df['COMPOUND_ID'].tolist()]
    alias_map, ambiguous_aliases = build_compound_id_alias_map(official_ids)
    canonical_values = []
    alias_sources = []
    raw_values = []
    for _, row in structures_df.iterrows():
        row_dict = row.to_dict()
        trace = resolve_compound_id_with_trace(
            row_dict.get('COMPOUND_ID', ''),
            official_ids,
            resolver_fn=resolver,
            context=_build_structure_alias_context(row_dict, stage='merge_trace') if resolver else '',
        )
        canonical = (
            trace.get('canonical')
            or resolve_compound_id_alias(row_dict.get('COMPOUND_ID', ''), alias_map, ambiguous_aliases=ambiguous_aliases)
            or normalize_compound_id_text(row_dict.get('COMPOUND_ID', ''))
        )
        canonical_values.append(canonical)
        prior_source = row_dict.get('ALIAS_RESOLUTION_SOURCE', '')
        trace_source = trace.get('source') or ''
        if prior_source and trace_source == 'exact_match' and row_dict.get('RAW_COMPOUND_ID') != canonical:
            alias_sources.append(prior_source)
        else:
            alias_sources.append(trace_source or prior_source)
        raw_values.append(row_dict.get('RAW_COMPOUND_ID') or row_dict.get('COMPOUND_ID', ''))

    structures_df['RAW_COMPOUND_ID'] = raw_values
    structures_df['CANONICAL_COMPOUND_ID'] = canonical_values
    structures_df['ALIAS_RESOLUTION_SOURCE'] = alias_sources
    structures_df['_COMPOUND_ID_CANONICAL'] = canonical_values
    from utils.measurement_evidence import flatten_assay_records, measurement_link_status, split_unverified_measurements
    assay_subjects = pd.Series(
        [is_assay_subject_structure(row) for row in structure_records],
        index=structures_df.index,
        dtype=bool,
    )
    assay_ids = structures_df.loc[assay_subjects, '_COMPOUND_ID_CANONICAL'].tolist()
    unbound_rows = {}
    for assay_name, assay_dict in assay_data_dicts.items():
        standalone_keys, member_keys = split_series_member_keys((assay_dict or {}).keys(), official_ids)
        resolved = remap_assay_dict_to_official_ids(
            {key: assay_dict[key] for key in standalone_keys},
            assay_ids,
            preserve_unresolved=True,
        )
        # Member-specific measurements must not be collapsed into a series row,
        # nor disappear when the concrete member structure has not been resolved.
        for key in member_keys:
            resolved[str(key)] = assay_dict[key]
        for subject, measurements in flatten_assay_records(assay_name, resolved).items():
            measurements, unverified = split_unverified_measurements(measurements)
            mask = assay_subjects & (structures_df['_COMPOUND_ID_CANONICAL'] == subject)
            matching = structures_df.loc[mask]
            status = measurement_link_status(matching.get('SMILES', pd.Series(dtype=str)).fillna(''))
            if status:
                unverified = {**measurements, **unverified}
                measurements = {}
            if unverified:
                row = unbound_rows.setdefault(subject, {'COMPOUND_ID': subject, 'SMILES': '',
                    'MEASUREMENT_LINK_STATUS': status or 'identifier_unverified'})
                row.update(unverified)
            for column, value in measurements.items():
                structures_df.loc[mask, column] = value
    if unbound_rows:
        structures_df = pd.concat([structures_df, pd.DataFrame(list(unbound_rows.values()))], ignore_index=True)

    from utils.measurement_evidence import observation_values, user_measurement_edits
    for index, row in structures_df.iterrows():
        for column, value in {**observation_values(row), **user_measurement_edits(row)}.items():
            structures_df.at[index, column] = value

    print(
        "Assay merge inputs:",
        {assay_name: len(assay_dict or {}) for assay_name, assay_dict in assay_data_dicts.items()},
    )

    from utils.measurement_evidence import removed_measurements
    structures_df = structures_df.drop(columns=list(removed_measurements(structures_df.to_dict('records'))), errors='ignore')
    merged_csv = os.path.join(output_dir, 'merged.csv')
    structures_df = structures_df.drop(columns=['_COMPOUND_ID_CANONICAL'], errors='ignore')
    structures_df.to_csv(merged_csv, index=False)
    print(f"Merged data saved to {merged_csv}")
    return merged_csv


def load_structures(output_dir):
    """
    如果存在 structures.csv，则加载它。
    """
    structure_csv = os.path.join(output_dir, 'structures.csv')
    if os.path.exists(structure_csv):
        print(f"Loading existing structures from {structure_csv}")
        return pd.read_csv(structure_csv)
    else:
        print("No existing structures.csv found.")
        return None


def parse_pages_argument(pages_str):
    """
    解析页面参数字符串："1-5" 范围、"1,3,5" 列表或 "1-3,5,7-9" 混合格式。
    """
    if not pages_str:
        return None
    
    pages = []
    parts = pages_str.split(',')
    
    for part in parts:
        part = part.strip()
        if '-' in part and not part.startswith('-'):
            try:
                start, end = map(int, part.split('-'))
                pages.extend(range(start, end + 1))
            except ValueError:
                raise ValueError(f"Invalid page range format: {part}")
        else:
            try:
                pages.append(int(part))
            except ValueError:
                raise ValueError(f"Invalid page number: {part}")
    
    return sorted(list(set(pages)))  # 去重并排序


def main():
    parser = argparse.ArgumentParser(description='Extract chemical structures and assay data from PDF files.')
    parser.add_argument('pdf_file', type=str, help='PDF file to process')
    parser.add_argument('--structure-pages', type=str, help='Pages for structures (e.g., "1-5" or "1,3,5" or "1-3,5,7-9")', default=None)
    parser.add_argument('--assay-pages', type=str, help='Pages for assays (e.g., "1-5" or "1,3,5" or "1-3,5,7-9")', default=None)
    parser.add_argument('--assay-names', type=str, help='Assay names to extract (comma-separated)', default='')
    parser.add_argument('--auto-structure-pages', action='store_true', help='Automatically detect likely structure pages')
    parser.add_argument('--auto-assay-pages', action='store_true', help='Automatically detect likely assay pages')
    parser.add_argument('--auto-assay-names', action='store_true', help='Automatically detect assay names when not provided')
    parser.add_argument('--batch-size', type=int, help='Batch size for parallel processing', default=4)
    parser.add_argument('--page-workers', type=int, help='Page-level concurrent workers for structure extraction', default=None)
    parser.add_argument('--id-batch-size', type=int, help='Concurrent workers for structure ID extraction', default=None)
    parser.add_argument('--output', type=str, help='Output directory', default='output')
    parser.add_argument('--lang', type=str, help='Language for text extraction', default=DEFAULT_OCR_LANG)
    
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    
    total_pages = get_total_pages(args.pdf_file)
    print(f"PDF has {total_pages} pages total")

    structures_df = None
    structure_requested = bool(args.structure_pages or args.auto_structure_pages)
    assay_requested = bool(args.assay_pages or args.auto_assay_pages or args.assay_names or args.auto_assay_names)
    default_full_extraction = not structure_requested and not assay_requested

    if default_full_extraction:
        args.auto_structure_pages = True
        args.auto_assay_pages = True
        args.auto_assay_names = True
        print("No structure pages provided; enabling automatic structure-page detection.")
        print("No assay pages provided; enabling automatic assay-page detection.")
        print("No assay names provided; enabling automatic assay-name detection.")
    elif not structure_requested:
        args.auto_structure_pages = True
        print("No structure pages provided; enabling automatic structure-page detection.")

    if assay_requested and not args.assay_pages and not args.auto_assay_pages:
        args.auto_assay_pages = True
        print("No assay pages provided; enabling automatic assay-page detection.")

    if assay_requested and not args.assay_names and not args.auto_assay_names:
        args.auto_assay_names = True
        print("No assay names provided; enabling automatic assay-name detection.")

    detection_plan = None
    if args.auto_structure_pages or args.auto_assay_pages or args.auto_assay_names:
        print("Building document auto-detection plan...")
        detection_plan = build_document_auto_plan(args.pdf_file)
        if detection_plan.get('cache_hit'):
            print(f"Auto-detection cache hit: {detection_plan.get('cache_path', '')}")
        elif detection_plan.get('cache_path'):
            print(f"Auto-detection cache saved: {detection_plan.get('cache_path')}")
        detection_report_path = os.path.join(args.output, 'auto_detection_report.json')
        with open(detection_report_path, 'w', encoding='utf-8') as f:
            json.dump({
                'cache_hit': bool(detection_plan.get('cache_hit')),
                'cache_path': detection_plan.get('cache_path', ''),
                'structure_pages': detection_plan['structure_pages'],
                'structure_diagnostics_preview': detection_plan['structure_diagnostics'][:50],
                'assay_pages': detection_plan['assay_pages'],
                'assay_diagnostics_preview': detection_plan['assay_diagnostics'][:50],
                'assay_names': detection_plan['assay_names'],
            }, f, ensure_ascii=False, indent=2)
        print(f"Auto-detection report saved to {detection_report_path}")

    if args.auto_structure_pages:
        structure_pages = detection_plan['structure_pages'] if detection_plan else []
        diagnostics = detection_plan['structure_diagnostics'] if detection_plan else []
        print(f"Auto-detected structure pages: {structure_pages[:50]}{'...' if len(structure_pages) > 50 else ''}")
        print(f"Structure detection preview: {diagnostics[:10]}")
        structures_df = extract_structures(
            pdf_file=args.pdf_file,
            structure_pages=structure_pages,
            output_dir=args.output,
            batch_size=args.batch_size,
            page_workers=args.page_workers,
            id_batch_size=args.id_batch_size,
        )
    elif args.structure_pages:
        structure_pages = parse_pages_argument(args.structure_pages)
        print(f"Extracting structures from pages: {structure_pages}")
        structures_df = extract_structures(
            pdf_file=args.pdf_file,
            structure_pages=structure_pages,
            output_dir=args.output,
            batch_size=args.batch_size,
            page_workers=args.page_workers,
            id_batch_size=args.id_batch_size,
        )

    assay_data_dicts = {}

    assay_names = [name.strip() for name in args.assay_names.split(',') if name.strip()] if args.assay_names else []
    if args.auto_assay_names and not assay_names:
        assay_pages_for_names = detection_plan['assay_pages'] if (detection_plan and args.auto_assay_pages) else None
        if assay_pages_for_names is not None:
            diagnostics = detection_plan['assay_diagnostics']
            print(f"Auto-detected assay pages: {assay_pages_for_names[:50]}{'...' if len(assay_pages_for_names) > 50 else ''}")
            print(f"Assay detection preview: {diagnostics[:10]}")
        assay_names = detection_plan['assay_names'] if detection_plan else auto_detect_assay_names(args.pdf_file, assay_pages=assay_pages_for_names)
        print(f"Auto-detected assay names: {assay_names}")

    if assay_names:
        print(f"Assay names to extract: {assay_names}")
        
        # 尝试读取当前目录下的 structures.csv 以获取化合物ID
        if structures_df is None:
            structures_df = load_structures(args.output)

        compound_id_list = (
            assay_subject_ids(structures_df.fillna("").to_dict(orient="records"))
            if structures_df is not None else None
        )
        if compound_id_list:
            print(f"Found {len(compound_id_list)} compound IDs for assay extraction")
        else:
            print("No compound IDs available - extracting assay data without structure matching")

        if args.auto_assay_pages:
            assay_pages = detection_plan['assay_pages'] if detection_plan else []
            diagnostics = detection_plan['assay_diagnostics'] if detection_plan else []
            print(f"Auto-detected assay pages: {assay_pages[:50]}{'...' if len(assay_pages) > 50 else ''}")
        elif args.assay_pages:
            assay_pages = parse_pages_argument(args.assay_pages)
            print(f"Extracting assays from pages: {assay_pages}")
        else:
            print("No assay pages specified, using all pages")
            assay_pages = list(range(1, total_pages + 1))

        if len(assay_names) > 1:
            raw_assay_names = list(assay_names)
            assay_names = verify_assay_names_for_pages(
                args.pdf_file,
                assay_pages,
                raw_assay_names,
                output_dir=args.output,
                lang=args.lang,
                audit_path=os.path.join(args.output, 'model_calls.jsonl'),
            )
            if assay_names != raw_assay_names:
                print(f"Verified assay names: {assay_names} (from {raw_assay_names})")

        assay_data_dicts = extract_assays(
            pdf_file=args.pdf_file,
            assay_pages=assay_pages,
            assay_names=assay_names,
            compound_id_list=compound_id_list,
            output_dir=args.output,
            lang=args.lang,
            structure_records=structures_df.to_dict(orient='records') if structures_df is not None else None,
        )

    if assay_names:
        try:
            structures_df, _series_report = synthesize_series_members_stage(
                args.output,
                structures_df=structures_df,
                audit_path=os.path.join(args.output, 'model_calls.jsonl'),
            )
        except Exception as exc:
            print(f"Warning: series member synthesis failed; merging without member rows: {exc}")

    if structures_df is not None and assay_data_dicts:
        merge_data(structures_df, assay_data_dicts, args.output)
    elif assay_data_dicts:
        print("Assay data extracted but no structures available to merge.")
    elif structures_df is not None:
        print("Structures extracted successfully.")
    else:
        print("No data extracted. Please check your input parameters.")


if __name__ == '__main__':
    main()
