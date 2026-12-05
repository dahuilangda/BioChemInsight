import os
import warnings
warnings.filterwarnings("ignore")

import time
import requests
import json
import base64
import logging
import hashlib
import math
import re
import sys
import signal
import threading
from contextvars import ContextVar

logger = logging.getLogger(__name__)

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    import PIL.Image
    import PIL.ImageDraw
    import PIL.ImageFont
except ImportError:
    logger.error("Pillow (PIL) package not found. Please install it: pip install Pillow")
    logger.info("Testing of structure_to_id with dummy image creation will be skipped.")
    PIL = None

try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(SCRIPT_DIR) != '' and os.path.exists(os.path.join(SCRIPT_DIR, '..', 'constants.py')):
         sys.path.insert(0, os.path.join(SCRIPT_DIR, '..'))
         import constants
         sys.path.pop(0)
    else:
        import constants
except ImportError:
    logger.error("constants.py not found. Please ensure it's in the same directory, parent directory, or your PYTHONPATH.")
    sys.exit(1)

from utils.skill_prompt_loader import load_merged_skill_json, render_skill_reference
from utils.compound_id_utils import canonicalize_alias_token, parse_compound_id_parts
from utils import perception_provider
from utils.perception_provider import PerceptionPromptNeeded
from utils.model_harness import (
    ModelCapacityError,
    ModelContractError,
    ModelDownstreamVerificationError,
    ModelTimeoutError,
    ModelOutputLimitError,
    classify_exception,
    contract_correction,
    extract_json_content,
    parse_validated_json_object,
    require_confidence_value,
    require_decision_contract,
    require_json_object,
    require_object_contract,
    require_required_keys,
    retry_after_seconds,
    run_json_task,
    is_retryable_exception,
    _thread_local_usage,
    _thread_local_timing,
)


LLM_TEXT_MODEL_NAME = getattr(constants, 'LLM_OPENAI_COMPATIBLE_MODEL_NAME', None)
LLM_TEXT_MODEL_URL = getattr(constants, 'LLM_OPENAI_COMPATIBLE_MODEL_URL', None)
LLM_TEXT_MODEL_KEY = getattr(constants, 'LLM_OPENAI_COMPATIBLE_MODEL_KEY', None)

VISUAL_MODEL_NAME = getattr(constants, 'VISUAL_MODEL_NAME', None)
VISUAL_MODEL_URL = getattr(constants, 'VISUAL_MODEL_URL', None)
VISUAL_MODEL_KEY = getattr(constants, 'VISUAL_MODEL_KEY', None)
STRUCTURE_FILTER_STRICTNESS = getattr(constants, 'STRUCTURE_FILTER_STRICTNESS', 'strict')
VISION_MODEL_TIMEOUT_SECONDS = int(getattr(constants, 'VISION_MODEL_TIMEOUT_SECONDS', 120))
VISION_MODEL_MAX_RETRIES = max(1, int(getattr(constants, 'VISION_MODEL_MAX_RETRIES', 1)))
VISION_MODEL_OUTER_TIMEOUT_PADDING_SECONDS = max(1, int(getattr(constants, 'VISION_MODEL_OUTER_TIMEOUT_PADDING_SECONDS', 10)))
VISION_MODEL_CONCURRENCY = max(1, int(
    os.environ.get('VISION_MODEL_CONCURRENCY') or getattr(constants, 'VISION_MODEL_CONCURRENCY', 2)
))
VISION_MAX_TOKENS = max(256, int(getattr(constants, 'VISION_MAX_TOKENS', 2048)))
LLM_MODEL_TIMEOUT_SECONDS = int(getattr(constants, 'LLM_MODEL_TIMEOUT_SECONDS', 180))
LLM_MODEL_OUTER_TIMEOUT_PADDING_SECONDS = max(1, int(getattr(constants, 'LLM_MODEL_OUTER_TIMEOUT_PADDING_SECONDS', 10)))
ASSAY_VALUE_VERIFIER_MAX_ITEMS = max(1, int(getattr(constants, 'ASSAY_VALUE_VERIFIER_MAX_ITEMS', 8) or 8))
ASSAY_MATCH_VERIFIER_MAX_ITEMS = max(1, int(getattr(constants, 'ASSAY_MATCH_VERIFIER_MAX_ITEMS', 8) or 8))
ASSAY_COMPOUND_ID_VERIFIER_MAX_ITEMS = max(1, int(getattr(constants, 'ASSAY_COMPOUND_ID_VERIFIER_MAX_ITEMS', 8) or 8))
MARKUSH_VISUAL_REVIEW_MAX_RELATIONSHIPS = max(
    0,
    int(getattr(constants, 'MARKUSH_VISUAL_REVIEW_MAX_RELATIONSHIPS', 8) or 8),
)
MARKUSH_ASSEMBLY_VISUAL_REVIEW_MAX_ASSEMBLIES = max(
    0,
    int(getattr(constants, 'MARKUSH_ASSEMBLY_VISUAL_REVIEW_MAX_ASSEMBLIES', 64) or 64),
)
ASSAY_EXTRACTION_PROMPT_MAX_COMPOUND_IDS = max(
    0,
    int(getattr(constants, 'ASSAY_EXTRACTION_PROMPT_MAX_COMPOUND_IDS', 128) or 128),
)
LOG_PREVIEW_CHARS = 8192

HTTP_PROXY = getattr(constants, 'HTTP_PROXY', '')
HTTPS_PROXY = getattr(constants, 'HTTPS_PROXY', '')
_visual_model_semaphore = threading.BoundedSemaphore(VISION_MODEL_CONCURRENCY)

if perception_provider.provider() == 'agent':
    logger.info("Perception requests are answered by the coding agent.")
elif not (LLM_TEXT_MODEL_NAME and LLM_TEXT_MODEL_URL and LLM_TEXT_MODEL_KEY):
    raise ValueError("No text model configured. Please set LLM_OPENAI_COMPATIBLE_MODEL_NAME, LLM_OPENAI_COMPATIBLE_MODEL_URL, and LLM_OPENAI_COMPATIBLE_MODEL_KEY in constants.py.")
elif not (VISUAL_MODEL_KEY and VISUAL_MODEL_URL and VISUAL_MODEL_NAME):
    raise ValueError("No visual model configured. Please set VISUAL_MODEL_NAME, VISUAL_MODEL_URL, and VISUAL_MODEL_KEY in constants.py.")
else:
    logger.info("Using OpenAI-compatible visual model: %s", VISUAL_MODEL_NAME)

def require_openai():
    if perception_provider.provider() == 'agent':
        raise RuntimeError('Deployment model access is disabled for agent perception')
    if OpenAI is None:
        raise ImportError("openai package not found. Please install it: pip install openai")

    def factory(**kwargs):
        if 'http_client' in kwargs:
            return OpenAI(**kwargs)
        import httpx
        from urllib.parse import urlsplit

        scheme = urlsplit(str(kwargs.get('base_url') or 'https://api.openai.com')).scheme
        proxy = HTTPS_PROXY if scheme == 'https' else HTTP_PROXY
        transport = httpx.Client(proxy=proxy or None, trust_env=False, timeout=None)
        try:
            return OpenAI(**kwargs, http_client=transport)
        except BaseException:
            transport.close()
            raise

    return factory


def sanitize_model_response_text(response_text):
    if not isinstance(response_text, str):
        return ''
    response_text = re.sub(r'<think>.*?</think>', '', response_text, flags=re.DOTALL | re.IGNORECASE)
    response_text = re.sub(r'<\|begin_of_box\|>(.*?)<\|end_of_box\|>', r'\1', response_text, flags=re.DOTALL)
    return response_text.strip()


def preview_text(value, limit=LOG_PREVIEW_CHARS):
    text = '' if value is None else str(value)
    return text[:limit] + ('...' if len(text) > limit else '')


def _tvc(verifier):
    """Decorate a nested verifier so its failures terminate the outer retry loop.

    The verifier retries internally; re-running the whole extraction on its
    deterministic failure only multiplies cost.
    """
    def wrapped(*args, **kwargs):
        try:
            return verifier(*args, **kwargs)
        except ModelContractError as exc:
            raise ModelDownstreamVerificationError(str(exc)) from exc
    return wrapped


def build_content_to_dict_prompt(content, assay_name, compound_id_list=None, assay_context_names=None):
    if compound_id_list is None:
        compound_id_list_block = (
            '本次主抽取 prompt 未提供化合物ID allowlist。仍必须从 OCR 表格/正文中可见的最终 '
            'Example / Compound / No. / ID / 实施例 / 化合物 单元格抽取 compound_id，'
            '并用页面内可见的完整 ID 文本作为 JSON key；不要因为没有 allowlist 就返回空对象。'
            '后续步骤会再做规范 ID 校验。\n\n开始提取数据...\n\n'
        )
    else:
        compound_id_list = list(dict.fromkeys(compound_id_list))
        compounds = ', '.join([f'"{cid}"' for cid in compound_id_list])
        compound_id_list_block = '已知结构编号如下。对其他有原文支持的受测对象，保留原文标识：\n'
        compound_id_list_block += f"{compounds}\n\n"
        compound_id_list_block += '\n开始提取数据: \n'
    assay_context_names = [str(item).strip() for item in (assay_context_names or []) if str(item).strip()]
    if str(assay_name or '').strip() and str(assay_name).strip() not in assay_context_names:
        assay_context_names = [str(assay_name).strip(), *assay_context_names]
    assay_context_names = list(dict.fromkeys(assay_context_names))
    requested_assays_context_block = (
        '本次任务请求的所有 assay 名称如下。当前只抽取目标 assay，但必须用这个列表判断'
        '候选列最应该归属哪个 assay：\n'
        f"{json.dumps(assay_context_names, ensure_ascii=False)}\n\n"
    )

    return render_skill_reference(
        'biocheminsight-text-models',
        'references/content_to_dict_prompt.md',
        {
            'ASSAY_NAME': assay_name,
            'MARKDOWN_TEXT': content,
            'COMPOUND_ID_LIST_BLOCK': compound_id_list_block,
            'REQUESTED_ASSAYS_CONTEXT_BLOCK': requested_assays_context_block,
        },
    )


def build_content_to_multi_assay_dict_prompt(content, assay_names, compound_id_list=None):
    assay_names = [str(name).strip() for name in (assay_names or []) if str(name).strip()]
    if compound_id_list is None:
        compound_id_list_block = (
            '本次主抽取 prompt 未提供化合物ID allowlist。仍必须从 OCR 表格/正文中可见的最终 '
            'Example / Compound / No. / ID / 实施例 / 化合物 单元格抽取 compound_id，'
            '并用页面内可见的完整 ID 文本作为 JSON key；不要因为没有 allowlist 就返回空对象。'
            '后续步骤会再做规范 ID 校验。\n\n开始提取数据...\n\n'
        )
    else:
        compound_id_list = list(dict.fromkeys(compound_id_list))
        compounds = ', '.join([f'"{cid}"' for cid in compound_id_list])
        compound_id_list_block = '已知结构编号如下。对其他有原文支持的受测对象，保留原文标识：\n'
        compound_id_list_block += f"{compounds}\n\n"
        compound_id_list_block += '\n开始提取数据: \n'

    return render_skill_reference(
        'biocheminsight-text-models',
        'references/content_to_multi_assay_dict_prompt.md',
        {
            'ASSAY_NAMES_JSON': json.dumps(assay_names, ensure_ascii=False),
            'MARKDOWN_TEXT': content,
            'COMPOUND_ID_LIST_BLOCK': compound_id_list_block,
        },
    )


def build_route_assays_for_content_prompt(content, assay_names):
    assay_names = [str(name).strip() for name in (assay_names or []) if str(name).strip()]
    return render_skill_reference(
        'biocheminsight-text-models',
        'references/route_assays_for_content_prompt.md',
        {
            'ASSAY_NAMES_JSON': json.dumps(assay_names, ensure_ascii=False, indent=2),
            'OCR_CONTEXT': str(content or ''),
        },
    )


def build_plan_assay_extraction_context_prompt(page_contexts, assay_names):
    assay_names = [str(name).strip() for name in (assay_names or []) if str(name).strip()]
    return render_skill_reference(
        'biocheminsight-text-models',
        'references/plan_assay_extraction_context_prompt.md',
        {
            'ASSAY_NAMES_JSON': json.dumps(assay_names, ensure_ascii=False, indent=2),
            'PAGE_CONTEXTS_JSON': json.dumps(page_contexts or [], ensure_ascii=False, indent=2),
        },
    )


def build_plan_markush_structure_context_prompt(page_contexts, structure_candidates):
    return render_skill_reference(
        'biocheminsight-text-models',
        'references/plan_markush_structure_context_prompt.md',
        {
            'PAGE_CONTEXTS_JSON': json.dumps(page_contexts or [], ensure_ascii=False, indent=2),
            'STRUCTURE_CANDIDATES_JSON': json.dumps(structure_candidates or [], ensure_ascii=False, indent=2),
        },
    )


def build_assay_reconciliation_prompt(candidates, sources, page_decisions=None):
    return render_skill_reference(
        'biocheminsight-text-models',
        'references/assay_reconciliation_prompt.md',
        {
            'CANDIDATES_JSON': json.dumps(candidates, ensure_ascii=False, indent=2),
            'SOURCE_PAGES_JSON': json.dumps(sources, ensure_ascii=False),
            'PAGE_DECISIONS_JSON': json.dumps(page_decisions or {}, ensure_ascii=False, indent=2),
        },
    )


def build_verify_assay_match_assignments_prompt(content, assay_name, assay_context_names, assay_payload):
    assay_context_names = [str(item).strip() for item in (assay_context_names or []) if str(item).strip()]
    if str(assay_name or '').strip() and str(assay_name).strip() not in assay_context_names:
        assay_context_names = [str(assay_name).strip(), *assay_context_names]
    assay_context_names = list(dict.fromkeys(assay_context_names))
    return render_skill_reference(
        'biocheminsight-text-models',
        'references/verify_assay_match_assignments_prompt.md',
        {
            'ASSAY_NAME': assay_name,
            'ASSAY_NAMES_JSON': json.dumps(assay_context_names, ensure_ascii=False, indent=2),
            'ASSAY_PAYLOAD_JSON': json.dumps(assay_payload or {}, ensure_ascii=False, indent=2),
            'OCR_CONTEXT': str(content or ''),
        },
    )


def build_verify_compound_id_assignments_prompt(content, compound_id_list, assay_payload):
    allowlist = [str(item).strip() for item in (compound_id_list or []) if str(item).strip()]
    return render_skill_reference(
        'biocheminsight-text-models',
        'references/verify_compound_id_assignments_prompt.md',
        {
            'COMPOUND_ID_LIST_JSON': json.dumps(allowlist, ensure_ascii=False, indent=2),
            'ASSAY_PAYLOAD_JSON': json.dumps(assay_payload or {}, ensure_ascii=False, indent=2),
            'OCR_CONTEXT': str(content or ''),
        },
    )


def build_verify_assay_value_assignments_prompt(content, assay_name, assay_context_names, assay_payload):
    assay_context_names = [str(item).strip() for item in (assay_context_names or []) if str(item).strip()]
    if str(assay_name or '').strip() and str(assay_name).strip() not in assay_context_names:
        assay_context_names = [str(assay_name).strip(), *assay_context_names]
    assay_context_names = list(dict.fromkeys(assay_context_names))
    return render_skill_reference(
        'biocheminsight-text-models',
        'references/verify_assay_value_assignments_prompt.md',
        {
            'ASSAY_NAME': assay_name,
            'ASSAY_NAMES_JSON': json.dumps(assay_context_names, ensure_ascii=False, indent=2),
            'ASSAY_PAYLOAD_JSON': json.dumps(assay_payload or {}, ensure_ascii=False, indent=2),
            'OCR_CONTEXT': str(content or ''),
        },
    )


def build_identify_assay_visual_review_requests_prompt(ocr_context, assay_dicts, parsed_tables=None):
    return render_skill_reference(
        'biocheminsight-text-models',
        'references/identify_assay_visual_review_requests_prompt.md',
        {
            'OCR_CONTEXT': str(ocr_context or ''),
            'ASSAY_DICTS_JSON': json.dumps(assay_dicts or {}, ensure_ascii=False, indent=2),
            'PARSED_TABLES_JSON': json.dumps(parsed_tables or [], ensure_ascii=False, indent=2),
        },
    )


def build_reconcile_assay_values_with_visual_report_prompt(ocr_context, assay_dicts, visual_report):
    return render_skill_reference(
        'biocheminsight-text-models',
        'references/reconcile_assay_values_with_visual_report_prompt.md',
        {
            'OCR_CONTEXT': str(ocr_context or ''),
            'ASSAY_DICTS_JSON': json.dumps(assay_dicts or {}, ensure_ascii=False, indent=2),
            'VISUAL_REPORT_JSON': json.dumps(visual_report or {}, ensure_ascii=False, indent=2),
        },
    )


def build_description_to_id_prompt(description):
    return render_skill_reference(
        'biocheminsight-text-models',
        'references/get_compound_id_from_description_prompt.md',
        {
            'DESCRIPTION': description,
        },
    )


def build_resolve_compound_id_alias_prompt(raw_id, compound_id_list, context=''):
    allowlist = [str(item).strip() for item in (compound_id_list or []) if str(item).strip()]
    allowlist_json = json.dumps(allowlist, ensure_ascii=False)
    return render_skill_reference(
        'biocheminsight-text-models',
        'references/resolve_compound_id_alias_prompt.md',
        {
            'RAW_ID': str(raw_id or ''),
            'OPTIONAL_CONTEXT': str(context or ''),
            'ALLOWLIST': allowlist_json,
        },
    )


def normalize_filter_strictness(value):
    normalized = str(value or 'strict').strip().lower()
    if normalized in {'strict', 'balanced', 'permissive'}:
        return normalized
    return 'strict'


def build_strictness_instruction(strictness):
    strictness = normalize_filter_strictness(strictness)
    if strictness == 'permissive':
        return (
            "Strictness mode: permissive.\n"
            "- Allow complete_compound when the full molecule appears plausibly complete.\n"
            "- Use uncertain only when incompleteness or ambiguity is substantial."
        )
    if strictness == 'balanced':
        return (
            "Strictness mode: balanced.\n"
            "- Use standard conservative chemistry-document judgment.\n"
            "- Prefer fragment or uncertain when clear incompleteness cues exist, but do not over-block on weak hints alone."
        )
    return (
        "Strictness mode: strict.\n"
        "- If completeness cannot be confirmed confidently, prefer uncertain instead of complete_compound.\n"
        "- Border-touching or near-cropping cues are high-risk review signals, not automatic rejection; reject only when chemistry is actually clipped or completeness cannot be visually confirmed."
    )


_AGENT_RING_SIZE = (
    "Also report `largest_ring`: the number of atoms in the largest closed ring "
    "of the drawn molecule, each ring of a fused system counted by its own "
    "atoms, and 0 when it has no ring. It joins the JSON object above."
)


def build_classify_structure_prompt(strictness='strict'):
    base_prompt = render_skill_reference(
        'biocheminsight-vision-models',
        'references/classify_structure_candidate_prompt.md',
    )
    if perception_provider.provider() == 'agent':
        base_prompt = f"{base_prompt}\n\n{_AGENT_RING_SIZE}"
    return f"{base_prompt}\n\n{build_strictness_instruction(strictness)}".strip()


def build_crop_check_prompt(border_sides_text, strictness='strict'):
    base_prompt = render_skill_reference(
        'biocheminsight-vision-models',
        'references/classify_structure_crop_check_prompt.md',
        {
            'BORDER_SIDES': border_sides_text,
        },
    )
    return f"{base_prompt}\n\n{build_strictness_instruction(strictness)}".strip()


def build_border_review_prompt(border_sides_text, strictness='strict'):
    base_prompt = render_skill_reference(
        'biocheminsight-vision-models',
        'references/classify_structure_border_review_prompt.md',
        {
            'BORDER_SIDES': border_sides_text,
        },
    )
    return f"{base_prompt}\n\n{build_strictness_instruction(strictness)}".strip()


def build_review_page_scheme_roles_prompt(box_markers=()):
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/review_page_scheme_roles_prompt.md',
        {'BOX_MARKERS': json.dumps(list(box_markers))},
    )


def parse_review_page_scheme_roles_payload(response_text, box_markers=()):
    task_name = 'review_page_scheme_roles'
    schema = VISION_MODEL_OUTPUT_SCHEMAS.get(task_name, {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    boxes = payload.get('boxes')
    if not isinstance(boxes, dict) or not boxes:
        raise ModelContractError('review_page_scheme_roles payload missing boxes')
    if box_markers and set(boxes) != set(box_markers):
        raise ModelContractError('Return one decision for each supplied box marker')
    markers = {marker.casefold() for marker in box_markers}
    for box_number, verdict in boxes.items():
        if not isinstance(verdict, dict) or not str(verdict.get('role') or '').strip():
            raise ModelContractError(
                'review_page_scheme_roles box %r missing role' % (box_number,))
        if 'compound_id' not in verdict:
            raise ModelContractError(
                'review_page_scheme_roles box %r missing compound_id' % (box_number,))
        if str(verdict['compound_id'] or '').strip().casefold() in markers:
            raise ModelContractError('Compound identifiers must come from the source, not the overlay')
    return {
        'boxes': boxes,
        'confidence': str(payload.get('confidence') or 'low'),
    }


def review_page_scheme_roles(image_file, audit_path=None, metadata=None):
    """Collectively assign roles to every boxed structure on one page."""
    if not os.path.exists(image_file):
        raise FileNotFoundError(f"Image file for review_page_scheme_roles not found: {image_file}")
    box_markers = (metadata or {}).get('box_markers', ())
    payload = run_vision_json_task(
        task_name='review_page_scheme_roles',
        image_file=image_file,
        prompt=build_review_page_scheme_roles_prompt(box_markers),
        parser=lambda reply: parse_review_page_scheme_roles_payload(reply, box_markers),
        audit_path=audit_path,
        metadata=metadata,
    )
    payload['model_call_ok'] = True
    return payload


def build_structure_to_id_prompt():
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/structure_to_id_prompt.md',
    )


def build_review_structure_box_completeness_prompt(candidate):
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/review_structure_box_completeness_prompt.md',
        {
            'CANDIDATE_JSON': json.dumps(candidate or {}, ensure_ascii=False, indent=2),
        },
    )


def build_review_markush_fragment_pose_prompt(relationship, fragment_candidate, page_context, scaffold_candidate=None):
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/review_markush_fragment_pose_prompt.md',
        {
            'RELATIONSHIP_JSON': json.dumps(relationship or {}, ensure_ascii=False, indent=2),
            'SCAFFOLD_CANDIDATE_JSON': json.dumps(
                _strip_structure_fields(scaffold_candidate), ensure_ascii=False, indent=2),
            'FRAGMENT_CANDIDATE_JSON': json.dumps(
                _strip_structure_fields(fragment_candidate), ensure_ascii=False, indent=2),
            'PAGE_CONTEXT_JSON': json.dumps(page_context or {}, ensure_ascii=False, indent=2),
        },
    )


def build_review_markush_substituent_cell_prompt(candidate, page_context):
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/review_markush_substituent_cell_prompt.md',
        {
            'CANDIDATE_JSON': json.dumps(candidate or {}, ensure_ascii=False, indent=2),
            'PAGE_CONTEXT_JSON': json.dumps(page_context or {}, ensure_ascii=False, indent=2),
        },
    )


def build_review_markush_fragment_candidate_prompt(fragment_candidate, page_context, relationship=None):
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/review_markush_fragment_candidate_prompt.md',
        {
            'FRAGMENT_CANDIDATE_JSON': json.dumps(fragment_candidate or {}, ensure_ascii=False, indent=2),
            'RELATIONSHIP_JSON': json.dumps(relationship or {}, ensure_ascii=False, indent=2),
            'PAGE_CONTEXT_JSON': json.dumps(page_context or {}, ensure_ascii=False, indent=2),
        },
    )


def build_pair_fragments_with_scaffold_prompt(scaffold_candidate, fragment_candidates):
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/pair_fragments_with_scaffold_prompt.md',
        {
            'SCAFFOLD_JSON': json.dumps(
                {k: scaffold_candidate.get(k) for k in ('ref', 'page', 'variable_positions')}
                if isinstance(scaffold_candidate, dict) else {},
                ensure_ascii=False, indent=2),
            'FRAGMENTS_JSON': json.dumps([
                {k: c.get(k) for k in ('ref', 'page')}
                for c in (fragment_candidates or []) if isinstance(c, dict)
            ], ensure_ascii=False, indent=2),
        },
    )


def parse_pair_fragments_with_scaffold_payload(response_text):
    task_name = 'pair_fragments_with_scaffold'
    schema = VISION_MODEL_OUTPUT_SCHEMAS.get(task_name, {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    require_object_contract(payload, schema, task_name, prefix='payload')
    pairs = []
    for item in payload.get('pairs') or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get('fragment_label') or '').strip()
        if not label:
            continue
        pairs.append({
            'fragment_label': label,
            'r_position': str(item.get('r_position') or '').strip(),
            'evidence': str(item.get('evidence') or '').strip(),
        })
    unpaired = [str(x or '').strip() for x in payload.get('unpaired_fragment_labels') or []
                if str(x or '').strip()]
    confidence = str(payload.get('confidence') or '').strip().lower()
    evidence = str(payload.get('evidence') or '').strip()
    require_confidence_value(confidence, task_name)
    return {
        'pairs': pairs,
        'unpaired_fragment_labels': unpaired,
        'confidence': confidence,
        'evidence': evidence,
    }


def pair_fragments_with_scaffold(image_file, scaffold_candidate, fragment_candidates,
                                  audit_path=None, metadata=None):
    """Vision-first active pairing: composite panel -> which fragments attach."""
    if not os.path.exists(image_file):
        raise FileNotFoundError(f"Image file for pair_fragments_with_scaffold not found: {image_file}")
    prompt = build_pair_fragments_with_scaffold_prompt(scaffold_candidate, fragment_candidates)
    try:
        def _parse(text):
            parsed = parse_pair_fragments_with_scaffold_payload(text)
            parsed['raw_response'] = text or ''
            return parsed
        payload = run_vision_json_task(
            task_name='pair_fragments_with_scaffold',
            image_file=image_file,
            prompt=prompt,
            parser=_parse,
            audit_path=audit_path,
            metadata=metadata,
        )
        payload['model_call_ok'] = True
        return payload
    except Exception as e:
        logger.warning("pair_fragments_with_scaffold failed for %s: %s", image_file, e)
        return {
            'pairs': [],
            'unpaired_fragment_labels': [],
            'confidence': 'low',
            'evidence': f'model_call_failed: {e}',
            'model_call_ok': False,
            'error_type': classify_exception(e),
        }


def _strip_structure_fields(candidate):
    """Remove SMILES/molblock fields so the vision model must judge the
    structure from the image panels only, not from the text JSON."""
    if not isinstance(candidate, dict):
        return candidate
    return {k: v for k, v in candidate.items()
            if k not in ('smiles', 'molblock', 'molblock_full')}


def build_read_fragment_smiles_prompt():
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/read_fragment_smiles_prompt.md',
        {},
    )


def parse_read_fragment_smiles_payload(response_text):
    task_name = 'read_fragment_smiles'
    schema = VISION_MODEL_OUTPUT_SCHEMAS.get(task_name, {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    smiles = str(payload.get('smiles') or '').strip()
    confidence = str(payload.get('confidence') or '').strip().lower()
    evidence = str(payload.get('evidence') or '').strip()
    positions = payload['atom_positions']
    if not isinstance(positions, list):
        raise ValueError('atom_positions must be a list of coordinate pairs')
    return {'smiles': smiles, 'atom_positions': positions, 'confidence': confidence, 'evidence': evidence,
            **({'abbreviations': payload['abbreviations']} if 'abbreviations' in payload else {})}


def read_fragment_smiles(image_file, audit_path=None, metadata=None):
    """Ask the vision model to read a SMILES directly from a fragment image."""
    if not os.path.exists(image_file):
        raise FileNotFoundError(f"Image file not found: {image_file}")
    prompt = build_read_fragment_smiles_prompt()
    try:
        payload = run_vision_json_task(
            task_name='read_fragment_smiles',
            image_file=image_file,
            prompt=prompt,
            parser=parse_read_fragment_smiles_payload,
            audit_path=audit_path,
            metadata=metadata,
        )
        payload['model_call_ok'] = True
        return payload
    except Exception as e:
        logger.warning("read_fragment_smiles failed for %s: %s", image_file, e)
        return {
            'smiles': '',
            'confidence': 'low',
            'evidence': f'model_call_failed: {e}',
            'model_call_ok': False,
        }


def build_substituent_smiles_prompt(items):
    lines = [f"- {item['variable']}: {item['text']}" for item in items]
    return (
        "The patent text below defines Markush substituents as chemical names or short "
        "fragments. Convert EACH into a SMILES string containing EXACTLY ONE '*' dummy "
        "atom, placed at the atom that attaches to the scaffold. Examples: 'methyl' -> "
        "'*C', 'fluoro' -> '*F', 'hydrogen' -> '*[H]', 'ethoxy' -> '*OCC', "
        "'cyclopropyl' -> '*C1CC1'. Preserve stereochemistry only when explicitly stated. "
        "Use standard organic shorthand as written (Me, Et, iPr, tBu, Ph, pyridinyl) and "
        "expand it to full SMILES.\n\n" + "\n".join(lines) + "\n\n"
        'Return JSON {"assignments": [{"variable": "R1", "smiles": "*C"}]} covering EVERY '
        "input variable exactly once. If a text cannot be represented as chemistry, use "
        "an empty string for its smiles."
    )


def parse_substituent_smiles_payload(response_text):
    payload = parse_validated_json_object(response_text, {}, 'substituent_texts_to_smiles')
    assignments = payload.get('assignments')
    if not isinstance(assignments, list) or not assignments:
        raise ModelContractError('substituent_texts_to_smiles payload has invalid assignments array')
    seen = set()
    normalized = []
    for item in assignments:
        if not isinstance(item, dict):
            raise ModelContractError('substituent_texts_to_smiles assignment must be an object')
        variable = str(item.get('variable') or '').strip()
        smiles = str(item.get('smiles') or '').strip()
        if not variable:
            raise ModelContractError('substituent_texts_to_smiles assignment lacks variable')
        if variable in seen:
            raise ModelContractError(
                f'substituent_texts_to_smiles duplicate variable: {variable}')
        seen.add(variable)
        normalized.append({'variable': variable, 'smiles': smiles})
    return {'assignments': normalized}


def substituent_texts_to_smiles(items, audit_path=None, metadata=None):
    """Batch-convert Markush substituent texts to attachment-marked SMILES."""
    items = [
        item for item in (items or [])
        if str(item.get('variable') or '').strip() and str(item.get('text') or '').strip()
    ]
    if not items:
        return {'assignments': []}
    return run_text_json_task(
        task_name='substituent_texts_to_smiles',
        prompt=build_substituent_smiles_prompt(items),
        parser=parse_substituent_smiles_payload,
        retry=2,
        audit_path=audit_path,
        metadata=metadata,
    )


def build_read_markush_definitions_prompt(known_variables):
    known = ', '.join(known_variables) if known_variables else '(unrestricted)'
    return (
        "Transcribe each visible Markush variable definition from tables, prose, "
        "or embedded images. Preserve each variable token, substituent text, and "
        "any shorthand exactly as printed. Skip cells containing only a structure "
        "drawing. Do not name, interpret, or transcribe a drawing as text. "
        "In a table, read the row and column intersection for each nonempty cell. "
        "A blank cell has no assignment and must remain absent. A printed H is an "
        "explicit hydrogen assignment only under the header above that cell. "
        "When separate scaffold drawings define different variables, keep the "
        "assignments for their respective columns separate. "
        "Use the governing row identifier as "
        "compound_id for row-specific definitions and JSON null for general definitions. "
        f"Variables in scope: {known}. "
        "Return one JSON object with assignments (a list of objects with variable, "
        "substituent_text, and compound_id) and none_visible (a boolean). "
        "If no definitions are visible, return an empty assignments list and set none_visible to true."
    )


def parse_read_markush_definitions_payload(response_text):
    payload = parse_validated_json_object(response_text, {}, 'read_markush_definitions_from_page')
    assignments = payload.get('assignments')
    if not isinstance(assignments, list):
        raise ModelContractError(
            'read_markush_definitions_from_page payload has invalid assignments array')
    normalized = []
    for item in assignments:
        if not isinstance(item, dict):
            raise ModelContractError(
                'read_markush_definitions_from_page assignment must be an object')
        variable = str(item.get('variable') or '').strip()
        text = str(item.get('substituent_text') or '').strip()
        compound_id = str(item.get('compound_id') or '').strip()
        if compound_id.lower() in {'', 'none', 'null'}:
            compound_id = ''
        if variable and text:
            normalized.append({
                'variable_position': variable,
                'substituent_text': text,
                'compound_id': compound_id,
            })
    return {
        'assignments': normalized,
        'none_visible': bool(payload.get('none_visible')),
    }


def read_markush_definitions_from_page(image_file, known_variables=None,
                                       audit_path=None, metadata=None):
    """Read Markush variable definitions from a full patent page image.

    Backs the image-embedded R-table path: when OCR yields only <img>
    placeholders where the R-definitions live, the vision model reads them
    directly off the page.
    """
    if not os.path.exists(image_file):
        raise FileNotFoundError(f"Image file not found: {image_file}")
    variables = list(known_variables or [])
    payload = run_vision_json_task(
        task_name='read_markush_definitions_from_page',
        image_file=image_file,
        prompt=build_read_markush_definitions_prompt(variables),
        context={'variables': variables, 'contract': 'table_cell_coordinates'},
        parser=parse_read_markush_definitions_payload,
        audit_path=audit_path,
        metadata=metadata,
    )
    payload['model_call_ok'] = True
    return payload


def build_review_structure_confidence_prompt(structure):
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/review_structure_confidence_pose_prompt.md',
        {
            'STRUCTURE_JSON': json.dumps(structure or {}, ensure_ascii=False, indent=2),
        },
    )


def parse_structure_confidence_review_payload(response_text):
    task_name = 'review_structure_confidence'
    schema = VISION_MODEL_OUTPUT_SCHEMAS.get(task_name, {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    require_object_contract(payload, schema, task_name, prefix='payload')
    consistent = bool(payload.get('consistent'))
    confidence = str(payload.get('confidence') or '').strip().lower()
    evidence = str(payload.get('evidence') or '').strip()
    issues = [str(item or '').strip() for item in payload.get('issues') or [] if str(item or '').strip()]
    if consistent and (issues or confidence == 'low'):
        raise ModelContractError(f"{task_name} acceptance requires readable evidence and no mismatches")
    if not consistent and confidence == 'high' and not issues:
        raise ModelContractError(f"{task_name} payload high-confidence rejection requires non-empty issues")
    return {
        'consistent': consistent,
        'confidence': confidence,
        'issues': issues,
        'evidence': evidence,
    }


def review_structure_confidence(
    composite_image_file,
    structure,
    prompt=None,
    audit_path=None,
    metadata=None,
):
    """Visual verification of a decoded structure against its source crop."""
    if not os.path.exists(composite_image_file):
        raise FileNotFoundError(f"Image file for review_structure_confidence not found: {composite_image_file}")

    if prompt is None:
        prompt = build_review_structure_confidence_prompt(structure)
    try:
        payload = run_vision_json_task(
            task_name='review_structure_confidence',
            image_file=composite_image_file,
            prompt=prompt,
            parser=parse_structure_confidence_review_payload,
            audit_path=audit_path,
            metadata=metadata,
        )
        payload['model_call_ok'] = True
        return payload
    except Exception as e:
        logger.warning("review_structure_confidence failed for %s: %s", composite_image_file, e)
        return {
            'consistent': False,
            'confidence': 'low',
            'issues': [],
            'evidence': f'model_call_failed: {e}',
            'raw_response': '',
            'model_call_ok': False,
            'error_type': classify_exception(e),
            'output_contract_error': str(e),
        }


def build_review_structure_confidence_batch_prompt(items):
    """Batched prompt: one call reviews N labeled composite sections."""
    lines = [
        "You are reviewing several decoded chemical structures, each against its source crop.",
        "The image contains sections stacked vertically, each introduced by a dark banner reading",
        "'STRUCTURE X' (X = A, B, C, ...). Within each section: LEFT = source crop from the",
        "document (panel A), RIGHT = rendered decoded structure (panel B, drawn with the same",
        "2D layout as panel A). Review EVERY section independently.",
        "For each section judge whether the decoded structure faithfully represents the source crop",
        "(atoms, bonds, ring scaffold, substituents, charge, and stereochemistry as printed).",
        "Rendering differences are never a difference: stroke weight, fonts, notation, scale,",
        "hydrogens shown or omitted, and stereo wedges present only in the source crop.",
        'Return STRICT JSON exactly shaped: {"results": [{"label": "A", "consistent": true, '
        '"confidence": "high", "issues": [], "evidence": "one sentence"}, ...]}',
        "One object per label, all labels covered, no extra keys. Field meanings are identical to",
        "the single-structure review; a rejection (consistent=false) MUST list concrete mismatches",
        "in issues.",
        "",
        "Sections:",
    ]
    for item in items:
        structure = item.get("structure") or {}
        lines.append(
            f'- Label {item["label"]}: COMPOUND_ID={structure.get("COMPOUND_ID", "")}; '
            f'SMILES={structure.get("SMILES", "")}; TYPE={structure.get("STRUCTURE_TYPE", "")}'
        )
    return "\n".join(lines)


def parse_structure_confidence_review_batch_payload(response_text, expected_labels=None):
    payload = parse_validated_json_object(
        response_text, {}, 'review_structure_confidence_batch')
    results = payload.get('results')
    if not isinstance(results, list) or not results:
        raise ModelContractError(
            'review_structure_confidence_batch payload missing results array')
    by_label = {}
    for item in results:
        if not isinstance(item, dict):
            continue
        label = str(item.get('label') or '').strip().upper()
        if not label:
            continue
        entry = {
            'consistent': bool(item.get('consistent')),
            'confidence': str(item.get('confidence') or '').strip().lower(),
            'evidence': str(item.get('evidence') or '').strip(),
            'issues': [
                str(issue or '').strip()
                for issue in item.get('issues') or []
                if str(issue or '').strip()
            ],
        }
        if not entry['consistent'] and entry['confidence'] == 'high' and not entry['issues']:
            entry['confidence'] = 'medium'
        by_label[label] = entry
    if expected_labels:
        missing = [l for l in expected_labels if l not in by_label]
        if missing:
            raise ModelContractError(
                f'review_structure_confidence_batch missing labels: {missing}')
    if not by_label:
        raise ModelContractError('review_structure_confidence_batch has no labeled results')
    return by_label


def _build_labeled_contact_sheet(items, out_path):
    """Stack labeled composite sections vertically with banner labels."""
    from PIL import Image, ImageDraw, ImageFont
    target_w = 900
    band = 56
    sections = []
    for item in items:
        image = Image.open(item['composite_image_file']).convert('RGB')
        if image.width != target_w:
            image = image.resize(
                (target_w, max(1, int(image.height * target_w / image.width))))
        sections.append((item['label'], image))
    total_h = sum(band + image.height for _, image in sections)
    sheet = Image.new('RGB', (target_w, total_h), 'white')
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(
            '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 40)
    except Exception:
        font = ImageFont.load_default()
    y = 0
    for label, image in sections:
        draw.rectangle([0, y, target_w, y + band], fill=(15, 15, 15))
        draw.text((12, y + 6), f'STRUCTURE {label}', fill='white', font=font)
        y += band
        sheet.paste(image, (0, y))
        y += image.height
    sheet.save(out_path)
    return out_path


def review_structure_confidence_batch(items, audit_path=None):
    """One vision call verifies N decoded-structure composites ().

    ``items``: [{label: 'A'.., composite_image_file, structure}]. Returns
    ``{label: {consistent, confidence, issues, evidence, model_call_ok}}``.
    Raises on any model/parse failure — the caller falls back to per-record
    review_structure_confidence for the whole batch.
    """
    import tempfile
    for item in items:
        if not os.path.exists(item['composite_image_file']):
            raise FileNotFoundError(
                f"composite missing for label {item['label']}: "
                f"{item['composite_image_file']}")
    labels = [item['label'] for item in items]
    with tempfile.TemporaryDirectory() as temp_dir:
        sheet = _build_labeled_contact_sheet(
            items, os.path.join(temp_dir, 'batch_contact_sheet.png'))
        payload = run_vision_json_task(
            task_name='review_structure_confidence_batch',
            image_file=sheet,
            prompt=build_review_structure_confidence_batch_prompt(items),
            parser=parse_structure_confidence_review_batch_payload,
            audit_path=audit_path,
            metadata={'labels': labels},
        )
    results = {}
    for label, entry in payload.items():
        entry = dict(entry)
        entry['model_call_ok'] = True
        results[label] = entry
    return results


def build_review_assay_values_prompt(assay_dicts, review_payload):
    """The draft is cut down to the requested cells: the review never looks
    at the rest, and a whole table runs to a hundred thousand characters."""
    draft = {}
    for assay_name, items in (review_payload or {}).items():
        values = (assay_dicts or {}).get(assay_name)
        subjects = {str(item.get('compound_id') or '') for item in items or [] if isinstance(item, dict)}
        draft[assay_name] = {
            compound_id: value for compound_id, value in (values or {}).items()
            if isinstance(values, dict) and compound_id in subjects
        }
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/review_assay_values_prompt.md',
        {
            'ASSAY_DICTS_JSON': json.dumps(draft, ensure_ascii=False, indent=2),
            'REVIEW_PAYLOAD_JSON': json.dumps(review_payload or {}, ensure_ascii=False, indent=2),
        },
    )


def build_label_only_structure_role_review_prompt(base_prompt, compound_id):
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/review_label_only_structure_role_prompt.md',
        {
            'BASE_STRUCTURE_TO_ID_PROMPT': str(base_prompt or ''),
            'COMPOUND_ID': str(compound_id or ''),
        },
    )


def build_review_structure_id_prompt(base_prompt, initial_result):
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/review_structure_id_prompt.md',
        {
            'BASE_STRUCTURE_TO_ID_PROMPT': str(base_prompt or ''),
            'INITIAL_RESULT_JSON': json.dumps(initial_result or {}, ensure_ascii=False, indent=2),
        },
    )


def build_review_structure_primary_id_prompt(base_prompt, initial_result):
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/review_structure_primary_id_prompt.md',
        {
            'BASE_STRUCTURE_TO_ID_PROMPT': str(base_prompt or ''),
            'INITIAL_RESULT_JSON': json.dumps(initial_result or {}, ensure_ascii=False, indent=2),
        },
    )


TEXT_MODEL_RUNTIME = load_merged_skill_json(
    'biocheminsight-model-common',
    'references/runtime.json',
    'biocheminsight-text-models',
    'references/runtime.json',
)
TEXT_MODEL_OUTPUT_SCHEMAS = load_merged_skill_json(
    'biocheminsight-model-common',
    'references/output_schemas.json',
    'biocheminsight-text-models',
    'references/output_schemas.json',
)
VISION_MODEL_RUNTIME = load_merged_skill_json(
    'biocheminsight-model-common',
    'references/runtime.json',
    'biocheminsight-vision-models',
    'references/runtime.json',
)
VISION_MODEL_OUTPUT_SCHEMAS = load_merged_skill_json(
    'biocheminsight-model-common',
    'references/output_schemas.json',
    'biocheminsight-vision-models',
    'references/output_schemas.json',
)


def get_task_runtime(skill_runtime, task_name):
    tasks = skill_runtime.get('tasks', {}) if isinstance(skill_runtime, dict) else {}
    task_runtime = tasks.get(task_name, {}) if isinstance(tasks, dict) else {}
    return task_runtime if isinstance(task_runtime, dict) else {}


def get_retry_delays(skill_runtime, task_name, channel=None):
    task_runtime = get_task_runtime(skill_runtime, task_name)
    delays = task_runtime.get('retry_delays_seconds', [])
    if not delays and channel:
        channel_defaults = skill_runtime.get(channel, {}).get('defaults', {}) if isinstance(skill_runtime, dict) else {}
        delays = channel_defaults.get('retry_delays_seconds', [])
    if isinstance(delays, list):
        return [float(value) for value in delays]
    return []


def get_task_temperature(skill_runtime, task_name, channel=None, default=0.0):
    task_runtime = get_task_runtime(skill_runtime, task_name)
    value = task_runtime.get('temperature')
    if value is None and channel:
        channel_defaults = skill_runtime.get(channel, {}).get('defaults', {}) if isinstance(skill_runtime, dict) else {}
        value = channel_defaults.get('temperature', default)
    if value is None:
        value = default
    try:
        return float(value)
    except Exception:
        return float(default)


def get_system_prompt(skill_runtime, channel, key, default):
    channel_config = skill_runtime.get(channel, {}) if isinstance(skill_runtime, dict) else {}
    prompts = channel_config.get('system_prompts', {}) if isinstance(channel_config, dict) else {}
    value = prompts.get(key, default) if isinstance(prompts, dict) else default
    return value if isinstance(value, str) and value.strip() else default


def sleep_before_retry(attempt, retry, delays):
    if attempt >= retry - 1:
        return
    delay = delays[attempt] if attempt < len(delays) else (1 + attempt)
    time.sleep(max(0.0, float(delay)))


def validate_required_keys(payload, schema):
    if not isinstance(payload, dict):
        return False
    required_keys = schema.get('required_keys', []) if isinstance(schema, dict) else []
    return all(key in payload for key in required_keys)


_STRUCTURE_TYPE_SYNONYMS = {
    'complete': 'complete_compound',
    'complete_compound': 'complete_compound',
    'complete compound': 'complete_compound',
    'compound': 'complete_compound',
    'full_structure': 'complete_compound',
    'markush': 'markush',
    'markush_structure': 'markush',
    'fragment': 'fragment',
    'partial_structure': 'fragment',
    'noise': 'noise',
    'artifact': 'noise',
    'non_structure': 'noise',
    'non structure': 'noise',
    'uncertain': 'uncertain',
    'unknown': 'uncertain',
    'ambiguous': 'uncertain',
}


def _normalize_structure_type(raw_type, is_complete_compound):
    """Harness robustness (): models legitimately answer with synonyms
    ('complete', 'compound'). Normalize instead of rejecting the call — a
    strict-contract retry loop only converts a right answer into a lost row."""
    text = str(raw_type or '').strip().lower()
    normalized = _STRUCTURE_TYPE_SYNONYMS.get(text, text)
    if normalized not in {'complete_compound', 'markush', 'fragment', 'noise', 'uncertain'}:
        normalized = 'complete_compound' if is_complete_compound else 'uncertain'
    return normalized


def parse_structure_classification_payload(response_text, schema_name, task_name):
    schema = VISION_MODEL_OUTPUT_SCHEMAS.get(schema_name, {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    require_object_contract(payload, schema, task_name, prefix='payload')
    structure_type = _normalize_structure_type(
        payload.get('structure_type'), payload.get('is_complete_compound'))
    if structure_type:
        is_complete_compound = structure_type == 'complete_compound'
    else:
        is_complete_compound = bool(payload.get('is_complete_compound'))
        if is_complete_compound:
            structure_type = 'complete_compound'
    return {
        'structure_type': structure_type,
        'is_complete_compound': is_complete_compound,
        'confidence': str(payload.get('confidence') or '').strip().lower(),
        'reason': str(payload.get('reason') or '').strip(),
        'largest_ring': payload.get('largest_ring'),
        'terminal_wavy_attachment': payload.get('terminal_wavy_attachment') is True,
    }


def parse_crop_check_payload(response_text):
    task_name = 'crop_check'
    schema = VISION_MODEL_OUTPUT_SCHEMAS.get('crop_check', {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    require_object_contract(payload, schema, task_name, prefix='payload')
    crop_status = str(payload.get('crop_status') or '').strip().lower()
    is_cropped = payload.get('is_cropped')
    if crop_status == 'fragment':
        is_cropped = True
    elif crop_status in ('not_cropped', 'uncertain'):
        is_cropped = False
    return {
        'crop_status': crop_status,
        'is_cropped': is_cropped,
        'confidence': str(payload.get('confidence') or '').strip().lower(),
        'reason': str(payload.get('reason') or '').strip(),
    }


def validate_rich_assay_value(value, expected_assay_name=None, requested_assay_names=None):
    schema = TEXT_MODEL_OUTPUT_SCHEMAS.get('rich_assay_value', {})
    if not validate_required_keys(value, schema):
        return False
    confidence = str((value or {}).get('confidence') or '').strip().lower()
    if confidence not in {'high', 'medium', 'low'}:
        return False
    match_schema = TEXT_MODEL_OUTPUT_SCHEMAS.get('rich_assay_value_match', {})
    assay_match = (value or {}).get('assay_match')
    if not validate_required_keys(assay_match, match_schema):
        return False
    if assay_match.get('compatible') is not True:
        return False
    if not str(assay_match.get('reason') or '').strip():
        return False
    best_requested_assay = str(assay_match.get('best_requested_assay') or '').strip()
    if not best_requested_assay:
        return False
    requested = [str(item).strip() for item in (requested_assay_names or []) if str(item).strip()]
    if requested and best_requested_assay not in requested:
        return False
    if expected_assay_name is not None and best_requested_assay != str(expected_assay_name or '').strip():
        return False
    return True


def _normalize_assay_match_object(value):
    raw_match = {}
    if isinstance(value, dict):
        raw_match = value.get('assay_match') or value.get('ASSAY_MATCH') or {}
    if not isinstance(raw_match, dict):
        raw_match = {}
    return {
        'target': str(raw_match.get('target') or raw_match.get('TARGET') or '').strip(),
        'candidate': str(raw_match.get('candidate') or raw_match.get('CANDIDATE') or '').strip(),
        'compatible': raw_match.get('compatible') if isinstance(raw_match.get('compatible'), bool) else raw_match.get('COMPATIBLE'),
        'best_requested_assay': str(
            raw_match.get('best_requested_assay') or raw_match.get('BEST_REQUESTED_ASSAY') or ''
        ).strip(),
        'reason': str(raw_match.get('reason') or raw_match.get('REASON') or '').strip(),
    }


def _extract_assay_value_text(value):
    """Accept legacy string values and rich value/confidence/reason objects."""
    if isinstance(value, dict):
        for key in ('value', 'VALUE', 'assay_value', 'ASSAY_VALUE'):
            if key in value:
                candidate = value.get(key)
                return '' if candidate is None else str(candidate).strip()
        return ''
    if value is None:
        return ''
    return str(value).strip()


def _normalize_assay_value_object(value, expected_assay_name=None, requested_assay_names=None):
    if isinstance(value, dict):
        raw_value = None
        for key in ('value', 'VALUE', 'assay_value', 'ASSAY_VALUE'):
            if key in value:
                raw_value = value.get(key)
                break
        assay_value = '' if raw_value is None else str(raw_value).strip()
        if not assay_value:
            return None
        normalized = {
            **{key: str(value.get(key) or '') for key in ('endpoint', 'target', 'source_kind')},
            'value': assay_value,
            'unit': str(value.get('unit') or value.get('UNIT') or '').strip(),
            'method': str(value.get('method') or value.get('METHOD') or '').strip(),
            'description': str(value.get('description') or value.get('DESCRIPTION') or '').strip(),
            'confidence': str(value.get('confidence') or value.get('CONFIDENCE') or '').strip(),
            'reason': str(value.get('reason') or value.get('REASON') or '').strip(),
            'assay_match': _normalize_assay_match_object(value),
        }
        if not validate_rich_assay_value(normalized, expected_assay_name, requested_assay_names):
            return None
        return normalized
    assay_value = _extract_assay_value_text(value)
    if not assay_value:
        return None
    normalized = {
        'value': assay_value,
        'unit': '',
        'method': '',
        'description': '',
        'confidence': '',
        'reason': '',
        'assay_match': {},
    }
    if not validate_rich_assay_value(normalized, expected_assay_name, requested_assay_names):
        return None
    return normalized


def normalize_single_assay_dict_payload(payload, expected_assay_name=None, requested_assay_names=None):
    if not isinstance(payload, dict):
        return {}
    normalized = {}
    for raw_key, raw_value in payload.items():
        compound_id = str(raw_key or '').strip()
        assay_value = _normalize_assay_value_object(raw_value, expected_assay_name, requested_assay_names)
        if compound_id and assay_value:
            normalized[compound_id] = assay_value
    return normalized


def normalize_multi_assay_dict_payload(payload, assay_names):
    assay_names = [str(name).strip() for name in (assay_names or []) if str(name).strip()]
    normalized = {assay_name: {} for assay_name in assay_names}
    if not isinstance(payload, dict):
        return normalized
    for assay_name in assay_names:
        assay_payload = payload.get(assay_name, {})
        normalized[assay_name] = normalize_single_assay_dict_payload(
            assay_payload,
            expected_assay_name=assay_name,
            requested_assay_names=assay_names,
        )
    return normalized


def require_multi_assay_top_level_keys(payload, assay_names, task_name='content_to_multi_assay_dict'):
    assay_names = [str(name).strip() for name in (assay_names or []) if str(name).strip()]
    if not isinstance(payload, dict):
        raise ModelContractError(f"{task_name} returned {type(payload).__name__}, expected object")
    missing = [assay_name for assay_name in assay_names if assay_name not in payload]
    if missing:
        raise ModelContractError(f"{task_name} payload missing requested assay keys: {', '.join(missing)}")


def verify_assay_match_assignments(
    content,
    assay_name,
    assay_context_names,
    assay_payload,
    retry=2,
    audit_path=None,
    metadata=None,
    timeout_seconds=None,
):
    if not perception_provider.resampling_enabled():
        return assay_payload
    requested_assays = [str(item).strip() for item in (assay_context_names or []) if str(item).strip()]
    if str(assay_name or '').strip() and str(assay_name).strip() not in requested_assays:
        requested_assays = [str(assay_name).strip(), *requested_assays]
    requested_assays = list(dict.fromkeys(requested_assays))
    if not isinstance(assay_payload, dict) or not assay_payload:
        return {}
    if len(requested_assays) <= 1:
        return assay_payload

    compound_ids = [str(key) for key in assay_payload.keys()]
    if len(compound_ids) > ASSAY_MATCH_VERIFIER_MAX_ITEMS:
        verified = {}
        batch_count = (len(compound_ids) + ASSAY_MATCH_VERIFIER_MAX_ITEMS - 1) // ASSAY_MATCH_VERIFIER_MAX_ITEMS
        for batch_index, start in enumerate(range(0, len(compound_ids), ASSAY_MATCH_VERIFIER_MAX_ITEMS), 1):
            batch_ids = compound_ids[start:start + ASSAY_MATCH_VERIFIER_MAX_ITEMS]
            batch_payload = {compound_id: assay_payload[compound_id] for compound_id in batch_ids}
            verified.update(verify_assay_match_assignments(
                content,
                assay_name,
                requested_assays,
                batch_payload,
                retry=retry,
                audit_path=audit_path,
                timeout_seconds=timeout_seconds,
                metadata={
                    **(metadata or {}),
                    'match_verifier_batch_index': batch_index,
                    'match_verifier_batch_count': batch_count,
                    'match_verifier_batch_size': len(batch_ids),
                },
            ))
        return verified

    requested_set = set(requested_assays)

    def _parser(response_text):
        payload = parse_validated_json_object(
            response_text,
            TEXT_MODEL_OUTPUT_SCHEMAS.get('verify_assay_match_assignments', {}),
            'verify_assay_match_assignments',
        )
        missing = [compound_id for compound_id in compound_ids if compound_id not in payload]
        if missing:
            raise ModelContractError(
                "verify_assay_match_assignments payload missing compound IDs: "
                + ", ".join(missing[:10])
            )
        verified = {}
        for compound_id in compound_ids:
            decision = payload.get(compound_id)
            if not isinstance(decision, dict):
                raise ModelContractError(f"verify_assay_match_assignments item {compound_id!r} is not an object")
            if not isinstance(decision.get('compatible_current'), bool):
                raise ModelContractError(f"verify_assay_match_assignments item {compound_id!r} has non-boolean compatible_current")
            best_assay = str(decision.get('best_requested_assay') or '').strip()
            if best_assay not in requested_set:
                raise ModelContractError(
                    f"verify_assay_match_assignments item {compound_id!r} has invalid best_requested_assay: {best_assay!r}"
                )
            confidence = require_confidence_value(
                decision.get('confidence'),
                'verify_assay_match_assignments',
                key=f'{compound_id}.confidence',
            )
            reason = str(decision.get('reason') or '').strip()
            if not reason:
                raise ModelContractError(f"verify_assay_match_assignments item {compound_id!r} has empty reason")
            if decision.get('compatible_current') is True and best_assay == str(assay_name or '').strip():
                next_value = dict(assay_payload[compound_id])
                next_match = dict(next_value.get('assay_match') or {})
                next_match['best_requested_assay'] = best_assay
                next_match['verified_by'] = 'verify_assay_match_assignments'
                next_match['verification_confidence'] = confidence
                next_match['verification_reason'] = reason
                next_value['assay_match'] = next_match
                verified[compound_id] = next_value
        return verified

    return run_text_json_task(
        task_name='verify_assay_match_assignments',
        prompt=build_verify_assay_match_assignments_prompt(content, assay_name, requested_assays, assay_payload),
        parser=_parser,
        retry=retry,
        audit_path=audit_path,
        timeout_seconds=timeout_seconds,
        metadata={
            'assay_name': assay_name,
            'assay_context_count': len(requested_assays),
            'compound_id_count': len(compound_ids),
            'content_chars': len(str(content or '')),
            **(metadata or {}),
        },
    )


def verify_compound_id_assignments(
    content,
    compound_id_list,
    assay_payload,
    retry=2,
    audit_path=None,
    metadata=None,
    timeout_seconds=None,
):
    if not perception_provider.resampling_enabled():
        return assay_payload
    allowlist = [str(item).strip() for item in (compound_id_list or []) if str(item).strip()]
    allowed = set(allowlist)
    if not isinstance(assay_payload, dict) or not assay_payload:
        return {}
    if not allowed:
        return assay_payload

    current_ids = [str(key) for key in assay_payload.keys()]
    if len(current_ids) > ASSAY_COMPOUND_ID_VERIFIER_MAX_ITEMS:
        verified = {}
        batch_count = (len(current_ids) + ASSAY_COMPOUND_ID_VERIFIER_MAX_ITEMS - 1) // ASSAY_COMPOUND_ID_VERIFIER_MAX_ITEMS
        for batch_index, start in enumerate(range(0, len(current_ids), ASSAY_COMPOUND_ID_VERIFIER_MAX_ITEMS), 1):
            batch_ids = current_ids[start:start + ASSAY_COMPOUND_ID_VERIFIER_MAX_ITEMS]
            batch_payload = {compound_id: assay_payload[compound_id] for compound_id in batch_ids}
            verified.update(verify_compound_id_assignments(
                content,
                allowlist,
                batch_payload,
                retry=retry,
                audit_path=audit_path,
                timeout_seconds=timeout_seconds,
                metadata={
                    **(metadata or {}),
                    'compound_id_verifier_batch_index': batch_index,
                    'compound_id_verifier_batch_count': batch_count,
                    'compound_id_verifier_batch_size': len(batch_ids),
                },
            ))
        return verified

    def _is_alias_compatible(current_id, canonical_id):
        current_token = canonicalize_alias_token(current_id)
        canonical_token = canonicalize_alias_token(canonical_id)
        if current_token and current_token == canonical_token:
            return True
        current_parts = parse_compound_id_parts(current_id)
        canonical_parts = parse_compound_id_parts(canonical_id)
        if current_parts and canonical_parts:
            current_core = canonicalize_alias_token(current_parts.get('core'))
            canonical_core = canonicalize_alias_token(canonical_parts.get('core'))
            return bool(current_core and current_core == canonical_core)
        return False

    def _parser(response_text):
        payload = parse_validated_json_object(
            response_text,
            TEXT_MODEL_OUTPUT_SCHEMAS.get('verify_compound_id_assignments', {}),
            'verify_compound_id_assignments',
        )
        missing = [compound_id for compound_id in current_ids if compound_id not in payload]
        if missing and not payload:
            raise ModelContractError(
                "verify_compound_id_assignments payload missing compound IDs: "
                + ", ".join(missing[:10])
            )
        verified = {}
        for current_id in current_ids:
            if current_id not in payload:
                continue
            decision = payload[current_id]
            if not isinstance(decision, dict):
                raise ModelContractError(f"verify_compound_id_assignments item {current_id!r} is not an object")
            if not isinstance(decision.get('valid_current_id'), bool):
                raise ModelContractError(f"verify_compound_id_assignments item {current_id!r} has non-boolean valid_current_id")
            canonical_id = str(decision.get('canonical_compound_id') or '').strip()
            if canonical_id.lower() == 'none':
                canonical_id = 'None'
            if canonical_id != 'None' and canonical_id not in allowed:
                raise ModelContractError(
                    f"verify_compound_id_assignments item {current_id!r} has canonical_compound_id outside allowlist: {canonical_id!r}"
                )
            confidence = require_confidence_value(
                decision.get('confidence'),
                'verify_compound_id_assignments',
                key=f'{current_id}.confidence',
            )
            reason = str(decision.get('reason') or '').strip()
            if not reason:
                raise ModelContractError(f"verify_compound_id_assignments item {current_id!r} has empty reason")
            if decision['valid_current_id'] is not True:
                continue
            linked = canonical_id != 'None' and _is_alias_compatible(current_id, canonical_id)
            if not linked:
                canonical_id = current_id
            next_value = dict(assay_payload[current_id])
            next_match = dict(next_value.get('assay_match') or {})
            next_match['compound_id_verified_by'] = 'verify_compound_id_assignments'
            next_match['structure_id_supported'] = linked
            next_match['compound_id_verification_confidence'] = confidence
            next_match['compound_id_verification_reason'] = reason
            next_value['assay_match'] = next_match
            if canonical_id not in verified:
                verified[canonical_id] = next_value
        return verified

    return run_text_json_task(
        task_name='verify_compound_id_assignments',
        prompt=build_verify_compound_id_assignments_prompt(content, allowlist, assay_payload),
        parser=_parser,
        retry=retry,
        audit_path=audit_path,
        timeout_seconds=timeout_seconds,
        metadata={
            'compound_id_count': len(current_ids),
            'allowlist_count': len(allowlist),
            'content_chars': len(str(content or '')),
            **(metadata or {}),
        },
    )


def route_assays_for_content(
    content,
    assay_names,
    retry=2,
    audit_path=None,
    metadata=None,
    timeout_seconds=None,
):
    assay_names = [str(name).strip() for name in (assay_names or []) if str(name).strip()]
    assay_names = list(dict.fromkeys(assay_names))
    if not assay_names:
        return {}
    if len(assay_names) == 1:
        return {assay_names[0]: True}
    assay_set = set(assay_names)

    def _parser(response_text):
        payload = parse_validated_json_object(
            response_text,
            TEXT_MODEL_OUTPUT_SCHEMAS.get('route_assays_for_content', {}),
            'route_assays_for_content',
        )
        decisions = payload.get('assays')
        if not isinstance(decisions, dict):
            raise ModelContractError("route_assays_for_content payload has invalid assays object")
        missing = [assay_name for assay_name in assay_names if assay_name not in decisions]
        if missing:
            raise ModelContractError(
                "route_assays_for_content payload missing requested assays: "
                + ", ".join(missing[:10])
            )
        routed = {}
        for assay_name in assay_names:
            decision = decisions.get(assay_name)
            if not isinstance(decision, dict):
                raise ModelContractError(f"route_assays_for_content item {assay_name!r} is not an object")
            if not isinstance(decision.get('extract'), bool):
                raise ModelContractError(f"route_assays_for_content item {assay_name!r} has non-boolean extract")
            confidence = require_confidence_value(
                decision.get('confidence'),
                'route_assays_for_content',
                key=f'{assay_name}.confidence',
            )
            reason = str(decision.get('reason') or '').strip()
            if not reason:
                raise ModelContractError(f"route_assays_for_content item {assay_name!r} has empty reason")
            if assay_name not in assay_set:
                raise ModelContractError(f"route_assays_for_content returned unexpected assay: {assay_name!r}")
            routed[assay_name] = decision['extract'] or confidence != 'high'
        return routed

    return run_text_json_task(
        task_name='route_assays_for_content',
        prompt=build_route_assays_for_content_prompt(content, assay_names),
        parser=_parser,
        retry=retry,
        audit_path=audit_path,
        timeout_seconds=timeout_seconds,
        metadata={
            'assay_context_count': len(assay_names),
            'content_chars': len(str(content or '')),
            **(metadata or {}),
        },
    )


def plan_assay_extraction_context(
    page_contexts,
    assay_names,
    retry=2,
    audit_path=None,
    metadata=None,
    timeout_seconds=None,
):
    page_contexts = [item for item in (page_contexts or []) if isinstance(item, dict)]
    assay_names = [str(name).strip() for name in (assay_names or []) if str(name).strip()]
    page_numbers = []
    for item in page_contexts:
        try:
            page_numbers.append(int(item.get('page')))
        except (TypeError, ValueError):
            continue
    page_numbers = list(dict.fromkeys(page_numbers))
    if not page_numbers:
        return {'pages': []}
    page_set = set(page_numbers)
    schema = TEXT_MODEL_OUTPUT_SCHEMAS.get('plan_assay_extraction_context', {})

    def _parser(response_text):
        payload = parse_validated_json_object(
            response_text,
            schema,
            'plan_assay_extraction_context',
        )
        decisions = payload.get('pages')
        if not isinstance(decisions, list):
            raise ModelContractError("plan_assay_extraction_context payload has invalid pages array")
        by_page = {}
        for decision in decisions:
            require_decision_contract(decision, schema, 'plan_assay_extraction_context')
            page = decision.get('page')
            if page not in page_set:
                raise ModelContractError(f"plan_assay_extraction_context returned unexpected page: {page}")
            role = str(decision.get('role') or '').strip().lower()
            use_prior_context = decision.get('use_prior_context')
            entity_anchor_strategy = str(decision.get('entity_anchor_strategy') or 'unknown').strip().lower()
            context_source = decision.get('context_source_page')
            if context_source is not None:
                if context_source not in page_set or context_source >= page:
                    raise ModelContractError(
                        f"plan_assay_extraction_context page {page} uses invalid context source: {context_source}"
                    )
            if use_prior_context is True and context_source is None:
                raise ModelContractError(
                    f"plan_assay_extraction_context page {page} requests prior context without source page"
                )
            reason = str(decision.get('reason') or '').strip()
            by_page[page] = {
                'page': page,
                'role': role,
                'use_prior_context': bool(use_prior_context),
                'context_source_page': context_source,
                'entity_anchor_strategy': entity_anchor_strategy,
                'confidence': str(decision.get('confidence') or '').strip().lower(),
                'reason': reason,
            }
        missing = [page for page in page_numbers if page not in by_page]
        if missing:
            raise ModelContractError(
                "plan_assay_extraction_context payload missing pages: "
                + ", ".join(str(page) for page in missing[:10])
            )
        return {'pages': [by_page[page] for page in page_numbers]}

    return run_text_json_task(
        task_name='plan_assay_extraction_context',
        prompt=build_plan_assay_extraction_context_prompt(page_contexts, assay_names),
        parser=_parser,
        retry=retry,
        audit_path=audit_path,
        timeout_seconds=timeout_seconds,
        metadata={
            'page_count': len(page_numbers),
            'assay_context_count': len(assay_names),
            **(metadata or {}),
        },
    )


def plan_markush_structure_context(
    page_contexts,
    structure_candidates,
    retry=2,
    audit_path=None,
    metadata=None,
    timeout_seconds=None,
):
    page_contexts = [item for item in (page_contexts or []) if isinstance(item, dict)]
    structure_candidates = [item for item in (structure_candidates or []) if isinstance(item, dict)]
    page_numbers = []
    for item in page_contexts:
        try:
            page_numbers.append(int(item.get('page')))
        except (TypeError, ValueError):
            continue
    page_numbers = list(dict.fromkeys(page_numbers))
    if not page_numbers:
        return {'pages': [], 'relationships': []}

    page_set = set(page_numbers)
    schema = TEXT_MODEL_OUTPUT_SCHEMAS.get('plan_markush_structure_context', {})

    def _normalize_source_pages(value):
        normalized = []
        for page in value:
            if page not in page_set:
                raise ModelContractError(
                    f"plan_markush_structure_context relationship returned unexpected source page: {page}"
                )
            if page not in normalized:
                normalized.append(page)
        return normalized

    def _parser(response_text):
        payload = parse_validated_json_object(
            response_text,
            schema,
            'plan_markush_structure_context',
        )
        decisions = payload.get('pages')
        if not isinstance(decisions, list):
            raise ModelContractError("plan_markush_structure_context payload has invalid pages array")
        by_page = {}
        for decision in decisions:
            require_object_contract(
                decision,
                schema,
                'plan_markush_structure_context',
                prefix='page_decision',
                label='page decision',
            )
            page = decision.get('page')
            if page not in page_set:
                raise ModelContractError(f"plan_markush_structure_context returned unexpected page: {page}")
            role = str(decision.get('role') or '').strip().lower()
            use_prior = decision.get('use_prior_markush_context')
            context_source = decision.get('context_source_page')
            if context_source is not None:
                if context_source not in page_set or context_source >= page:
                    raise ModelContractError(
                        f"plan_markush_structure_context page {page} uses invalid context source: {context_source}"
                    )
            if use_prior is True and context_source is None:
                raise ModelContractError(
                    f"plan_markush_structure_context page {page} requests prior context without source page"
                )
            reason = str(decision.get('reason') or '').strip()
            by_page[page] = {
                'page': page,
                'role': role,
                'use_prior_markush_context': bool(use_prior),
                'context_source_page': context_source,
                'confidence': str(decision.get('confidence') or '').strip().lower(),
                'reason': reason,
            }
        missing = [page for page in page_numbers if page not in by_page]
        if missing:
            raise ModelContractError(
                "plan_markush_structure_context payload missing pages: "
                + ", ".join(str(page) for page in missing[:10])
            )

        relationships = payload.get('relationships')
        if not isinstance(relationships, list):
            raise ModelContractError("plan_markush_structure_context payload has invalid relationships array")
        normalized_relationships = []
        seen_record_ids = set()
        for item in relationships:
            require_object_contract(
                item,
                schema,
                'plan_markush_structure_context',
                prefix='relationship',
                label='relationship',
            )
            record_id = str(item.get('record_id') or '').strip()
            if record_id in seen_record_ids:
                raise ModelContractError(
                    f"plan_markush_structure_context duplicate relationship record_id: {record_id}"
                )
            seen_record_ids.add(record_id)

            compound_id = str(item.get('compound_id') or 'None').strip() or 'None'
            compound_id_source = str(item.get('compound_id_source') or '').strip().lower()
            if compound_id != 'None' and compound_id_source in {'none', 'unknown'}:
                raise ModelContractError(
                    f"plan_markush_structure_context relationship {record_id} has compound_id without reliable source"
                )
            if compound_id == 'None' and compound_id_source not in {'none', 'unknown'}:
                raise ModelContractError(
                    f"plan_markush_structure_context relationship {record_id} has source but no compound_id"
                )

            source_pages = _normalize_source_pages(item.get('source_pages'))
            scaffold_ref = item.get('scaffold_ref')
            scaffold_ref = None if scaffold_ref is None else scaffold_ref.strip()
            fragment_refs = [ref.strip() for ref in item.get('fragment_refs')]
            variable_positions = [position.strip() for position in item.get('variable_positions')]
            assembly_status = str(item.get('assembly_status') or '').strip().lower()
            pose_consistency = str(item.get('pose_consistency') or '').strip().lower()
            confidence = str(item.get('confidence') or '').strip().lower()
            reason = str(item.get('reason') or '').strip()
            if assembly_status == 'ready':
                page_decisions = [by_page[page] for page in source_pages if page in by_page]
                has_inherited_markush_context = any(
                    decision.get('use_prior_markush_context')
                    and decision.get('context_source_page') is not None
                    for decision in page_decisions
                )
                has_markush_scaffold_page = any(
                    decision.get('role') == 'markush_scaffold'
                    for decision in page_decisions
                )
                missing_evidence = ""
                if not scaffold_ref and not has_inherited_markush_context and not has_markush_scaffold_page:
                    missing_evidence = "missing scaffold context"
                elif not any(variable_positions) or not any(fragment_refs):
                    missing_evidence = "missing variable or fragment evidence"
                elif pose_consistency not in {'consistent', 'unknown', 'not_applicable'}:
                    missing_evidence = "inconsistent pose"
                if missing_evidence:
                    assembly_status = 'uncertain'
                    reason = f"{reason} ({missing_evidence})"
            normalized_relationships.append({
                'record_id': record_id,
                'compound_id': compound_id,
                'compound_id_source': compound_id_source,
                'source_pages': source_pages,
                'scaffold_ref': scaffold_ref,
                'fragment_refs': fragment_refs,
                'variable_positions': variable_positions,
                'assembly_status': assembly_status,
                'pose_consistency': pose_consistency,
                'confidence': confidence,
                'reason': reason,
            })

        return {
            'pages': [by_page[page] for page in page_numbers],
            'relationships': normalized_relationships,
        }

    return run_text_json_task(
        task_name='plan_markush_structure_context',
        prompt=build_plan_markush_structure_context_prompt(page_contexts, structure_candidates),
        parser=_parser,
        retry=retry,
        audit_path=audit_path,
        timeout_seconds=timeout_seconds,
        metadata={
            'page_count': len(page_numbers),
            'structure_candidate_count': len(structure_candidates),
            **(metadata or {}),
        },
    )


def verify_assay_value_assignments(
    content,
    assay_name,
    assay_context_names,
    assay_payload,
    retry=2,
    audit_path=None,
    metadata=None,
    timeout_seconds=None,
):
    if not perception_provider.resampling_enabled():
        return assay_payload
    requested_assays = [str(item).strip() for item in (assay_context_names or []) if str(item).strip()]
    if str(assay_name or '').strip() and str(assay_name).strip() not in requested_assays:
        requested_assays = [str(assay_name).strip(), *requested_assays]
    requested_assays = list(dict.fromkeys(requested_assays))
    if not isinstance(assay_payload, dict) or not assay_payload:
        return {}

    compound_ids = [str(key) for key in assay_payload.keys()]
    if len(compound_ids) > ASSAY_VALUE_VERIFIER_MAX_ITEMS:
        verified = {}
        for batch_index, start in enumerate(range(0, len(compound_ids), ASSAY_VALUE_VERIFIER_MAX_ITEMS), 1):
            batch_ids = compound_ids[start:start + ASSAY_VALUE_VERIFIER_MAX_ITEMS]
            batch_payload = {compound_id: assay_payload[compound_id] for compound_id in batch_ids}
            verified.update(verify_assay_value_assignments(
                content,
                assay_name,
                requested_assays,
                batch_payload,
                retry=retry,
                audit_path=audit_path,
                timeout_seconds=timeout_seconds,
                metadata={
                    **(metadata or {}),
                    'value_verifier_batch_index': batch_index,
                    'value_verifier_batch_count': (len(compound_ids) + ASSAY_VALUE_VERIFIER_MAX_ITEMS - 1) // ASSAY_VALUE_VERIFIER_MAX_ITEMS,
                    'value_verifier_batch_size': len(batch_ids),
                },
            ))
        return verified

    fields = {
        'valid_assay_value': {'type': 'boolean'},
        'corrected_value': {'type': 'string'},
        'corrected_unit': {'type': 'string'},
        'confidence': {'type': 'string', 'enum': ['high', 'medium', 'low']},
        'reason': {'type': 'string'},
    }
    decision_schema = {
        'type': 'object',
        'properties': fields,
        'required': list(fields),
        'additionalProperties': False,
    }
    response_schema = {
        'type': 'object',
        'properties': {subject: decision_schema for subject in compound_ids},
        'required': compound_ids,
        'additionalProperties': False,
    }

    def _parser(response_text):
        payload = require_json_object(response_text, 'verify_assay_value_assignments', allow_wrapped=False)
        missing = [compound_id for compound_id in compound_ids if compound_id not in payload]
        if missing:
            raise ModelContractError(
                "verify_assay_value_assignments payload missing compound IDs: "
                + ", ".join(missing[:10])
            )

        verified = {}
        for compound_id in compound_ids:
            decision = payload.get(compound_id)
            if not isinstance(decision, dict):
                raise ModelContractError(f"verify_assay_value_assignments item {compound_id!r} is not an object")
            if not isinstance(decision.get('valid_assay_value'), bool):
                raise ModelContractError(f"verify_assay_value_assignments item {compound_id!r} has non-boolean valid_assay_value")
            corrected_value = str(decision.get('corrected_value') or '').strip()
            if corrected_value.lower() == 'none':
                corrected_value = 'None'
            corrected_unit = str(decision.get('corrected_unit') or '').strip()
            confidence = require_confidence_value(
                decision.get('confidence'),
                'verify_assay_value_assignments',
                key=f'{compound_id}.confidence',
            )
            reason = str(decision.get('reason') or '').strip()
            if not reason:
                raise ModelContractError(f"verify_assay_value_assignments item {compound_id!r} has empty reason")
            if decision.get('valid_assay_value') is not True or corrected_value == 'None':
                continue
            next_value = dict(assay_payload[compound_id])
            original_value = str(next_value.get('value') or '').strip()
            original_unit = str(next_value.get('unit') or '').strip()
            if corrected_value:
                next_value['value'] = corrected_value
            if corrected_unit:
                next_value['unit'] = corrected_unit
            next_match = dict(next_value.get('assay_match') or {})
            next_match['value_verified_by'] = 'verify_assay_value_assignments'
            next_match['value_verification_confidence'] = confidence
            next_match['value_verification_reason'] = reason
            if original_value and original_value != str(next_value.get('value') or '').strip():
                next_match['original_value'] = original_value
            if original_unit and original_unit != str(next_value.get('unit') or '').strip():
                next_match['original_unit'] = original_unit
            next_value['assay_match'] = next_match
            verified[compound_id] = next_value
        return verified

    try:
        return run_text_json_task(
            task_name='verify_assay_value_assignments',
            prompt=build_verify_assay_value_assignments_prompt(content, assay_name, requested_assays, assay_payload),
            parser=_parser,
            response_schema=response_schema,
            retry=retry,
            audit_path=audit_path,
            timeout_seconds=timeout_seconds,
            metadata={
                'assay_name': assay_name,
                'assay_context_count': len(requested_assays),
                'compound_id_count': len(compound_ids),
                'content_chars': len(str(content or '')),
                **(metadata or {}),
            },
        )
    except (ModelContractError, ModelOutputLimitError):
        if len(compound_ids) <= 4:
            raise
        midpoint = len(compound_ids) // 2
        verified = {}
        for batch_ids in (compound_ids[:midpoint], compound_ids[midpoint:]):
            verified.update(verify_assay_value_assignments(
                content,
                assay_name,
                requested_assays,
                {subject: assay_payload[subject] for subject in batch_ids},
                retry=retry,
                audit_path=audit_path,
                metadata={**(metadata or {}), 'value_verifier_split_from': len(compound_ids)},
                timeout_seconds=timeout_seconds,
            ))
        return verified



def _normalize_confidence_text(value, default='medium'):
    normalized = str(value or '').strip().lower()
    if normalized in {'high', 'medium', 'low'}:
        return normalized
    return default


def extract_confident_compound_id(payload, fallback=None, none_value=None):
    if not isinstance(payload, dict):
        return fallback
    confidence = _normalize_confidence_text(payload.get("CONFIDENCE"), default='medium')
    if confidence == 'low':
        return none_value
    compound_id = payload.get("COMPOUND_ID", fallback)
    if compound_id is None:
        return none_value
    compound_id_text = str(compound_id).strip()
    if not compound_id_text or compound_id_text.lower() == 'none':
        return none_value
    return compound_id_text


def parse_compound_id_payload(response_text, schema_name, task_name, allowed_ids=None, none_value=None):
    schema = TEXT_MODEL_OUTPUT_SCHEMAS.get(schema_name, {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    confidence = require_confidence_value(payload.get('CONFIDENCE'), task_name, key='CONFIDENCE')
    reason = str(payload.get('REASON') or '').strip()
    if not reason:
        raise ValueError(f"{task_name} payload has empty REASON")
    compound_id = payload.get('COMPOUND_ID')
    if compound_id is None:
        raise ValueError(f"{task_name} payload has null COMPOUND_ID")
    compound_id_text = str(compound_id).strip()
    if not compound_id_text:
        raise ValueError(f"{task_name} payload has empty COMPOUND_ID")
    if compound_id_text.lower() in {'none', 'null', 'unknown', 'n/a', 'na'}:
        return none_value
    if confidence == 'low':
        return none_value
    if allowed_ids is not None:
        allowed = {str(item).strip() for item in allowed_ids if str(item).strip()}
        if compound_id_text not in allowed:
            raise ValueError(f"{task_name} returned COMPOUND_ID outside allowlist: {compound_id_text!r}")
    return compound_id_text


def parse_visual_structure_id_payload(response_text):
    task_name = 'structure_to_id'
    schema = VISION_MODEL_OUTPUT_SCHEMAS.get('structure_to_id', {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    require_object_contract(payload, schema, task_name, prefix='payload')

    visual_role = str(payload.get('VISUAL_ROLE') or '').strip().lower()
    id_source = str(payload.get('ID_SOURCE') or '').strip().lower()

    compound_id_text = str(payload.get('COMPOUND_ID') or '').strip()
    if compound_id_text.lower() in {'null', 'unknown', 'n/a', 'na'}:
        raise ValueError(f"{task_name} payload must use string \"None\" for no identifier")

    evidence = str(payload.get('EVIDENCE') or '').strip()
    if compound_id_text.lower() == 'none' and id_source != 'none':
        raise ValueError(f"{task_name} payload COMPOUND_ID=None requires ID_SOURCE=none")

    return {
        'COMPOUND_ID': 'None' if compound_id_text.lower() == 'none' else compound_id_text,
        'VISUAL_ROLE': visual_role,
        'ID_SOURCE': id_source,
        'EVIDENCE': evidence,
        'CONFIDENCE': str(payload.get('CONFIDENCE') or '').strip().lower(),
    }


def parse_structure_box_completeness_payload(response_text):
    task_name = 'review_structure_box_completeness'
    schema = VISION_MODEL_OUTPUT_SCHEMAS.get(task_name, {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    require_object_contract(payload, schema, task_name, prefix='payload')

    box_status = str(payload.get('box_status') or '').strip().lower()
    is_single_structure = payload.get('is_single_structure')
    is_complete_box = payload.get('is_complete_box')
    confidence = str(payload.get('confidence') or '').strip().lower()
    evidence = str(payload.get('evidence') or '').strip()

    if box_status != 'complete_single_structure' and is_complete_box:
        raise ValueError(f"{task_name} payload non-complete box_status requires is_complete_box=false")
    if box_status in {'multiple_structures', 'non_structure'}:
        if is_single_structure:
            raise ValueError(f"{task_name} payload {box_status} requires is_single_structure=false")
    if confidence == 'low' and is_complete_box:
        raise ValueError(f"{task_name} payload low confidence cannot mark is_complete_box=true")

    return {
        'box_status': box_status,
        'is_single_structure': bool(is_single_structure),
        'is_complete_box': bool(is_complete_box),
        'confidence': confidence,
        'evidence': evidence,
    }


def parse_markush_fragment_pose_review_payload(response_text):
    task_name = 'review_markush_fragment_pose'
    schema = VISION_MODEL_OUTPUT_SCHEMAS.get(task_name, {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    require_object_contract(payload, schema, task_name, prefix='payload')

    visual_role = str(payload.get('visual_role') or '').strip().lower()
    molnextr_consistent = payload.get('molnextr_consistent')
    has_attachment_evidence = payload.get('has_attachment_evidence')
    variable_position_visible = payload.get('variable_position_visible')
    pose_consistency = str(payload.get('pose_consistency') or '').strip().lower()
    assembly_status = str(payload.get('assembly_status') or '').strip().lower()
    confidence = str(payload.get('confidence') or '').strip().lower()
    evidence = str(payload.get('evidence') or '').strip()

    if assembly_status == 'ready' and (
        not molnextr_consistent
        or not has_attachment_evidence
        or pose_consistency != 'consistent'
    ):
        raise ValueError(f"{task_name} payload ready requires consistent MolNexTR and attachment evidence")

    return {
        'visual_role': visual_role,
        'molnextr_consistent': bool(molnextr_consistent),
        'has_attachment_evidence': bool(has_attachment_evidence),
        'variable_position_visible': bool(variable_position_visible),
        'pose_consistency': pose_consistency,
        'assembly_status': assembly_status,
        'confidence': confidence,
        'evidence': evidence,
    }


def parse_markush_substituent_cell_review_payload(response_text):
    task_name = 'review_markush_substituent_cell'
    schema = VISION_MODEL_OUTPUT_SCHEMAS.get(task_name, {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    require_object_contract(payload, schema, task_name, prefix='payload')

    visual_role = str(payload.get('visual_role') or '').strip().lower()
    compound_id = str(payload.get('compound_id') or '').strip()
    if compound_id.lower() in {'null', 'unknown', 'n/a', 'na'}:
        compound_id = 'None'
    compound_id_source = str(payload.get('compound_id_source') or '').strip().lower()
    variable_position = str(payload.get('variable_position') or '').strip()
    substituent_text = str(payload.get('substituent_text') or '').strip()
    has_visual_structure = payload.get('has_visual_structure')
    has_attachment_evidence = payload.get('has_attachment_evidence')
    confidence = str(payload.get('confidence') or '').strip().lower()
    evidence = str(payload.get('evidence') or '').strip()
    if visual_role != 'substituent_cell' and confidence == 'high':
        raise ValueError(f"{task_name} payload high confidence requires visual_role=substituent_cell")

    return {
        'visual_role': visual_role,
        'compound_id': compound_id,
        'compound_id_source': compound_id_source,
        'variable_position': variable_position,
        'substituent_text': substituent_text,
        'has_visual_structure': bool(has_visual_structure),
        'has_attachment_evidence': bool(has_attachment_evidence),
        'confidence': confidence,
        'evidence': evidence,
    }


def parse_markush_fragment_candidate_review_payload(response_text):
    task_name = 'review_markush_fragment_candidate'
    schema = VISION_MODEL_OUTPUT_SCHEMAS.get(task_name, {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    require_object_contract(payload, schema, task_name, prefix='payload')

    visual_role = str(payload.get('visual_role') or '').strip().lower()
    compound_id = str(payload.get('compound_id') or '').strip()
    if compound_id.lower() in {'null', 'unknown', 'n/a', 'na'}:
        compound_id = 'None'
    compound_id_source = str(payload.get('compound_id_source') or '').strip().lower()
    variable_position = str(payload.get('variable_position') or '').strip()
    molnextr_consistent = payload.get('molnextr_consistent')
    has_attachment_evidence = payload.get('has_attachment_evidence')
    molnextr_has_attachment_atom = payload.get('molnextr_has_attachment_atom')
    attachment_site_consistent = payload.get('attachment_site_consistent')
    confidence = str(payload.get('confidence') or '').strip().lower()
    evidence = str(payload.get('evidence') or '').strip()
    if visual_role not in {'fragment', 'substituent'}:
        if confidence == 'high':
            raise ValueError(f"{task_name} payload high confidence requires fragment or substituent role")
        if molnextr_consistent or has_attachment_evidence or molnextr_has_attachment_atom or attachment_site_consistent:
            raise ValueError(f"{task_name} payload non-fragment role cannot claim fragment assembly evidence")
    if not molnextr_has_attachment_atom or not attachment_site_consistent:
        if confidence == 'high':
            raise ValueError(f"{task_name} payload high confidence requires attachment atom and site consistency")

    return {
        'visual_role': visual_role,
        'compound_id': compound_id,
        'compound_id_source': compound_id_source,
        'variable_position': variable_position,
        'molnextr_consistent': bool(molnextr_consistent),
        'has_attachment_evidence': bool(has_attachment_evidence),
        'molnextr_has_attachment_atom': bool(molnextr_has_attachment_atom),
        'attachment_site_consistent': bool(attachment_site_consistent),
        'confidence': confidence,
        'evidence': evidence,
    }


def parse_review_assay_values_payload(response_text):
    task_name = 'review_assay_values'
    schema = VISION_MODEL_OUTPUT_SCHEMAS.get(task_name, {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    corrections = payload.get('corrections')
    if not isinstance(corrections, list):
        raise ValueError(f"{task_name} payload corrections must be a list")
    normalized = []
    for index, item in enumerate(corrections):
        require_object_contract(
            item,
            schema,
            task_name,
            object_key=str(index),
            prefix='correction',
            label='correction',
        )
        action = str(item.get('action') or '').strip().lower()
        normalized.append({
            'assay_name': str(item.get('assay_name') or '').strip(),
            'compound_id': str(item.get('compound_id') or '').strip(),
            'current_value': str(item.get('current_value') or '').strip(),
            'visual_value': str(item.get('visual_value') or '').strip(),
            'unit': str(item.get('unit') or '').strip(),
            'description': str(item.get('description') or '').strip(),
            'action': action,
            'confidence': str(item.get('confidence') or '').strip().lower(),
            'evidence': str(item.get('evidence') or '').strip(),
        })
    return {'corrections': normalized}


def content_to_dict(
    content,
    assay_name,
    compound_id_list=None,
    assay_context_names=None,
    retry=3,
    audit_path=None,
    metadata=None,
    timeout_seconds=None,
):
    """
    Converts Markdown text to a dictionary using the configured OpenAI-compatible model.
    """
    _require_text_model()

    logger.info("Converting content to dict using OpenAI-compatible model.")
    prompt_compound_id_list = compound_id_list
    if (
        ASSAY_EXTRACTION_PROMPT_MAX_COMPOUND_IDS > 0
        and compound_id_list
        and len(compound_id_list) > ASSAY_EXTRACTION_PROMPT_MAX_COMPOUND_IDS
    ):
        prompt_compound_id_list = None

    def _parser(response_text):
        payload = parse_validated_json_object(
            response_text,
            TEXT_MODEL_OUTPUT_SCHEMAS.get('content_to_dict', {}),
            'content_to_dict',
        )
        requested_assays = assay_context_names or [assay_name]
        normalized = normalize_single_assay_dict_payload(
            payload,
            expected_assay_name=assay_name,
            requested_assay_names=requested_assays,
        )
        if compound_id_list:
            normalized = _tvc(verify_compound_id_assignments)(
                content,
                compound_id_list,
                normalized,
                retry=2,
                audit_path=audit_path,
                timeout_seconds=timeout_seconds,
                metadata={
                    'source_task': 'content_to_dict',
                    **(metadata or {}),
                },
            )
        normalized = _tvc(verify_assay_match_assignments)(
            content,
            assay_name,
            requested_assays,
            normalized,
            retry=2,
            audit_path=audit_path,
            timeout_seconds=timeout_seconds,
            metadata={
                'source_task': 'content_to_dict',
                **(metadata or {}),
            },
        )
        normalized = _tvc(verify_assay_value_assignments)(
            content,
            assay_name,
            requested_assays,
            normalized,
            retry=1,
            audit_path=audit_path,
            timeout_seconds=timeout_seconds,
            metadata={
                'source_task': 'content_to_dict',
                **(metadata or {}),
            },
        )
        return normalized

    return run_text_json_task(
        task_name='content_to_dict',
        prompt=build_content_to_dict_prompt(content, assay_name, prompt_compound_id_list, assay_context_names),
        parser=_parser,
        retry=retry,
        repair_contract=True,
        audit_path=audit_path,
        timeout_seconds=timeout_seconds,
        metadata={
            'assay_name': assay_name,
            'compound_id_count': len(compound_id_list or []),
            'prompt_compound_id_count': len(prompt_compound_id_list or []),
            'assay_context_count': len(assay_context_names or []),
            'content_chars': len(str(content or '')),
            **(metadata or {}),
        },
    )


def identify_assay_visual_review_requests(ocr_context, assay_dicts, parsed_tables=None, retry=2, audit_path=None, metadata=None):
    """
    Ask the text model to decide which extracted assay cells need visual reread.
    The decision is intentionally model-owned and context-based: the model sees
    the whole OCR chunk, parsed table grids, assay names, and extracted values.
    """
    if not isinstance(assay_dicts, dict) or not assay_dicts:
        return {}

    prompt = build_identify_assay_visual_review_requests_prompt(ocr_context, assay_dicts, parsed_tables)

    requested_assay_names = {
        str(name).strip()
        for name in (assay_dicts or {})
        if str(name or '').strip()
    }

    def _parser(response_text):
        payload = parse_validated_json_object(
            response_text,
            TEXT_MODEL_OUTPUT_SCHEMAS.get('identify_assay_visual_review_requests', {}),
            'identify_assay_visual_review_requests',
        )
        schema = TEXT_MODEL_OUTPUT_SCHEMAS.get('identify_assay_visual_review_requests', {})
        if requested_assay_names:
            unknown = [key for key in payload if str(key).strip() not in requested_assay_names]
            if unknown:
                raise ModelContractError(
                    "identify_assay_visual_review_requests returned assay names outside the request: "
                    + ", ".join(unknown[:5])
                )
        for assay_name, items in payload.items():
            if not isinstance(items, list):
                raise ModelContractError(
                    f"identify_assay_visual_review_requests entry for {assay_name!r} must be an array"
                )
            for item in items:
                require_object_contract(
                    item,
                    schema,
                    'identify_assay_visual_review_requests',
                    object_key=assay_name,
                    prefix='request',
                )
        return payload

    return run_text_json_task(
        task_name='identify_assay_visual_review_requests',
        prompt=prompt,
        parser=_parser,
        retry=retry,
        audit_path=audit_path,
        metadata={
            'assay_count': len(assay_dicts or {}),
            'ocr_context_chars': len(str(ocr_context or '')),
            **(metadata or {}),
        },
    )


def reconcile_assay_values_with_visual_report(ocr_context, assay_dicts, visual_report, retry=2, audit_path=None, metadata=None):
    """
    Let the text model reconcile the original OCR/text extraction with the
    visual audit report. The vision model reports observations; the text model
    owns the final structured assay dictionary.
    """
    if not isinstance(assay_dicts, dict) or not assay_dicts:
        return assay_dicts
    if not isinstance(visual_report, dict) or not visual_report:
        return assay_dicts

    prompt = build_reconcile_assay_values_with_visual_report_prompt(ocr_context, assay_dicts, visual_report)

    def _parser(response_text):
        payload = parse_validated_json_object(
            response_text,
            TEXT_MODEL_OUTPUT_SCHEMAS.get('reconcile_assay_values_with_visual_report', {}),
            'reconcile_assay_values_with_visual_report',
        )
        normalized = {}
        for assay_name, assay_payload in payload.items():
            normalized_assay_name = str(assay_name)
            normalized[normalized_assay_name] = normalize_single_assay_dict_payload(
                assay_payload,
                expected_assay_name=normalized_assay_name,
                requested_assay_names=list((assay_dicts or {}).keys()),
            )
        return normalized

    return run_text_json_task(
        task_name='reconcile_assay_values_with_visual_report',
        prompt=prompt,
        parser=_parser,
        retry=retry,
        audit_path=audit_path,
        metadata={
            'assay_count': len(assay_dicts or {}),
            'visual_correction_count': len((visual_report or {}).get('corrections') or []),
            'ocr_context_chars': len(str(ocr_context or '')),
            **(metadata or {}),
        },
    )


def content_to_multi_assay_dict(
    content,
    assay_names,
    compound_id_list=None,
    retry=3,
    audit_path=None,
    metadata=None,
    timeout_seconds=None,
):
    """
    Converts Markdown/OCR content into a nested dictionary for multiple requested assay names.
    """
    _require_text_model()

    logger.info("Converting content to multi-assay dict using OpenAI-compatible model.")
    prompt_compound_id_list = compound_id_list
    if (
        ASSAY_EXTRACTION_PROMPT_MAX_COMPOUND_IDS > 0
        and compound_id_list
        and len(compound_id_list) > ASSAY_EXTRACTION_PROMPT_MAX_COMPOUND_IDS
    ):
        prompt_compound_id_list = None

    def _parser(response_text):
        try:
            assay_dict = parse_validated_json_object(
                response_text,
                TEXT_MODEL_OUTPUT_SCHEMAS.get('content_to_multi_assay_dict', {}),
                'content_to_multi_assay_dict',
            )
        except Exception as exc:
            raise ModelContractError(f"content_to_multi_assay_dict invalid output contract: {exc}") from exc
        require_multi_assay_top_level_keys(
            assay_dict,
            assay_names,
            'content_to_multi_assay_dict',
        )
        normalized = normalize_multi_assay_dict_payload(assay_dict, assay_names)
        for assay_name, assay_payload in list(normalized.items()):
            if compound_id_list:
                assay_payload = _tvc(verify_compound_id_assignments)(
                    content,
                    compound_id_list,
                    assay_payload,
                    retry=2,
                    audit_path=audit_path,
                    timeout_seconds=timeout_seconds,
                    metadata={
                        'source_task': 'content_to_multi_assay_dict',
                        **(metadata or {}),
                    },
                )
            assay_payload = _tvc(verify_assay_match_assignments)(
                content,
                assay_name,
                assay_names,
                assay_payload,
                retry=2,
                audit_path=audit_path,
                timeout_seconds=timeout_seconds,
                metadata={
                    'source_task': 'content_to_multi_assay_dict',
                    **(metadata or {}),
                },
            )
            normalized[assay_name] = _tvc(verify_assay_value_assignments)(
                content,
                assay_name,
                assay_names,
                assay_payload,
                retry=1,
                audit_path=audit_path,
                timeout_seconds=timeout_seconds,
                metadata={
                    'source_task': 'content_to_multi_assay_dict',
                    **(metadata or {}),
                },
            )
        return normalized

    return run_text_json_task(
        task_name='content_to_multi_assay_dict',
        prompt=build_content_to_multi_assay_dict_prompt(content, assay_names, prompt_compound_id_list),
        parser=_parser,
        retry=retry,
        repair_contract=True,
        audit_path=audit_path,
        timeout_seconds=timeout_seconds,
        metadata={
            'assay_names': assay_names,
            'compound_id_count': len(compound_id_list or []),
            'prompt_compound_id_count': len(prompt_compound_id_list or []),
            'content_chars': len(str(content or '')),
            **(metadata or {}),
        },
    )


def encode_image_to_base64_data_uri(image_path):
    try:
        with open(image_path, 'rb') as image_file_obj:
            encoded_image_bytes = base64.b64encode(image_file_obj.read())
        encoded_image_text = encoded_image_bytes.decode("utf-8")

        ext = os.path.splitext(image_path)[1].lower()
        if ext == ".jpg" or ext == ".jpeg": mime_type = "image/jpeg"
        elif ext == ".png": mime_type = "image/png"
        elif ext == ".webp": mime_type = "image/webp"
        elif ext == ".gif": mime_type = "image/gif"
        else:
            mime_type = "application/octet-stream"
            logger.warning("Unknown MIME type for %s, using default %s.", image_path, mime_type)
        return f"data:{mime_type};base64,{encoded_image_text}"
    except FileNotFoundError: logger.error("Image file not found at %s", image_path); raise
    except Exception as e: logger.error("Error encoding image %s: %s", image_path, e); raise


LLM_TEXT_MODEL_CONCURRENCY = max(
    1, int(getattr(constants, "LLM_TEXT_MODEL_CONCURRENCY", 8))
)
_text_model_semaphore = threading.BoundedSemaphore(LLM_TEXT_MODEL_CONCURRENCY)


def _claim_model_slot(directory, count, deadline, label):
    import fcntl

    try:
        os.makedirs(directory, mode=0o700, exist_ok=True)
        while time.monotonic() < deadline:
            for index in range(count):
                path = os.path.join(directory, f"{index}.lock")
                slot = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    os.close(slot)
                except BaseException:
                    os.close(slot)
                    raise
                else:
                    return slot
            time.sleep(max(0.0, min(0.05, deadline - time.monotonic())))
    except OSError as exc:
        raise ModelCapacityError(f"{label} slot store unavailable: {exc}") from exc
    raise ModelCapacityError(f"Waiting for shared {label} capacity exceeded its deadline")


_model_call_deadline = ContextVar('model_call_deadline', default=None)
_thread_local_meter_provider = __import__('threading').local()


def _model_request_timeout(timeout, label):
    deadline = _model_call_deadline.get()
    if deadline is None:
        return timeout
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ModelTimeoutError(f"{label} call exceeded its deadline")
    return min(timeout, remaining)


def _start_model_transport(label):
    _model_request_timeout(float('inf'), label)
    timing = getattr(_thread_local_timing, 'value', None)
    if timing is not None:
        timing['transport_started'] = True


def _run_bounded_model_call(operation, *, semaphore, timeout_seconds, label, shared_slots=None):
    """Bound queue and execution time; retain slots until workers exit."""
    started = time.monotonic()
    deadline = started + timeout_seconds
    timing = {"transport_started": False}
    _thread_local_timing.value = timing
    acquired = False
    slot = None
    try:
        acquired = semaphore.acquire(timeout=max(0.0, deadline - time.monotonic()))
        if not acquired or time.monotonic() >= deadline:
            raise ModelCapacityError(f"Waiting for {label} slot exceeded {timeout_seconds}s")
        if shared_slots:
            slot = _claim_model_slot(*shared_slots, deadline, label)
        if time.monotonic() >= deadline:
            raise ModelCapacityError(f"Waiting for {label} slot exceeded {timeout_seconds}s")
    except BaseException:
        if slot is not None:
            os.close(slot)
        if acquired:
            semaphore.release()
        raise
    finally:
        queue_end = time.monotonic()
        timing["queue_ms"] = int((queue_end - started) * 1000)
    result = {}

    def worker():
        _thread_local_usage.value = {}
        _thread_local_timing.value = timing
        deadline_token = _model_call_deadline.set(deadline)
        try:
            result["value"] = operation()
        except BaseException as exc:
            result["error"] = exc
        finally:
            _model_call_deadline.reset(deadline_token)
            result['usage'] = _thread_local_usage.value
            if slot is not None:
                os.close(slot)
            semaphore.release()

    thread = threading.Thread(target=worker, daemon=True)
    try:
        thread.start()
    except BaseException:
        if slot is not None:
            os.close(slot)
        semaphore.release()
        raise
    thread.join(timeout=max(0.0, deadline - time.monotonic()))
    timing["request_ms"] = int((time.monotonic() - queue_end) * 1000)
    if thread.is_alive():
        raise TimeoutError(f"{label} call exceeded {timeout_seconds}s")
    _thread_local_usage.value = result.get("usage") or {}
    if time.monotonic() >= deadline:
        raise ModelTimeoutError(f"{label} call exceeded {timeout_seconds}s")
    if "error" in result:
        raise result["error"]
    return result.get("value")


def _close_model_client(client):
    if client is not None:
        try:
            client.close()
        except Exception as exc:
            logger.warning("Unable to close model client: %s", exc)


def _uses_vision_provider(url):
    return str(url).rstrip("/") == str(VISUAL_MODEL_URL).rstrip("/")


def text_model_capacity():
    if _uses_vision_provider(LLM_TEXT_MODEL_URL):
        return VISION_MODEL_CONCURRENCY
    return LLM_TEXT_MODEL_CONCURRENCY


def _shared_vision_provider_slots(url):
    directory = os.environ.get("VISION_MODEL_SLOT_DIR")
    endpoint = str(url).rstrip("/")
    if directory and _uses_vision_provider(url):
        provider = hashlib.sha256(endpoint.encode()).hexdigest()[:20]
        return os.path.join(directory, provider), VISION_MODEL_CONCURRENCY
    return None


def call_visual_model(image_file, prompt, retries=None, *, preserve_response=False,
                      image_files=None, response_schema=None,
                      task_name: str = 'vision', about=None, context=None, max_response_tokens=None):
    """Call the configured visual model with a hard outer timeout guard and retry.

    SDK-level timeout is unreliable, so the call runs in a daemon thread joined
    with a slightly larger timeout; failures retry, then re-raise.
    """
    if perception_provider.provider() == 'agent':
        primary = image_file or (image_files[0] if image_files else None)
        answer_text = perception_provider.visual_call(
            str(primary) if primary else None, prompt, task_name,
            image_paths=[str(path) for path in image_files] if image_files is not None else None,
            response_schema=response_schema, about=about, context=context)
        _thread_local_meter_provider.value = 'agent'
        return sanitize_model_response_text(answer_text)

    def operation():
        if image_files is not None or response_schema is not None or max_response_tokens is not None:
            return _call_visual_model_inner(
                image_file, prompt, preserve_response=preserve_response,
                image_files=image_files, response_schema=response_schema,
                **({"max_response_tokens": max_response_tokens} if max_response_tokens is not None else {}),
            )
        if preserve_response:
            return _call_visual_model_inner(image_file, prompt, preserve_response=True)
        return _call_visual_model_inner(image_file, prompt)

    shared_slots = _shared_vision_provider_slots(VISUAL_MODEL_URL)
    retries = VISION_MODEL_MAX_RETRIES if retries is None else max(1, int(retries))
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            return _run_bounded_model_call(
                operation,
                semaphore=_visual_model_semaphore,
                timeout_seconds=VISION_MODEL_TIMEOUT_SECONDS
                + VISION_MODEL_OUTER_TIMEOUT_PADDING_SECONDS,
                label="Visual model",
                shared_slots=shared_slots,
            )
        except Exception as exc:
            last_exc = exc
            if not is_retryable_exception(exc):
                break
            if attempt < retries:
                delay = max(min(5 * attempt, 15), retry_after_seconds(exc))
                if delay >= VISION_MODEL_TIMEOUT_SECONDS:
                    break
                time.sleep(delay)
    raise last_exc


def _call_visual_model_inner(image_file, prompt, *, preserve_response=False,
                             image_files=None, response_schema=None, max_response_tokens=None):
    response_text = None
    actual_model_name = VISUAL_MODEL_NAME
    json_system_prompt = get_system_prompt(
        VISION_MODEL_RUNTIME,
        "vision",
        "chemistry_vision",
        "You are a careful vision assistant.",
    )

    if not VISUAL_MODEL_KEY:
        raise ValueError("VISUAL_MODEL_KEY is not configured in constants.py.")
    if not actual_model_name:
        raise ValueError("VISUAL_MODEL_NAME is required.")

    logger.info("Using OpenAI-compatible visual model: %s", actual_model_name)
    client = None
    try:
        _vision_timeout = min(
            VISION_MODEL_TIMEOUT_SECONDS,
            getattr(constants, "VISION_MODEL_HARD_TIMEOUT_CEILING_SECONDS", 120),
        )
        paths = image_files if image_files is not None else [image_file]
        images = [encode_image_to_base64_data_uri(path) for path in paths]
        client = require_openai()(
            api_key=VISUAL_MODEL_KEY,
            base_url=VISUAL_MODEL_URL,
            timeout=_model_request_timeout(_vision_timeout, "Visual model"),
            max_retries=0,
        )
        task_name = "visual_id_extraction"
        lowered_prompt = prompt.lower() if isinstance(prompt, str) else ""
        if "structure_type" in lowered_prompt or "crop_status" in lowered_prompt:
            task_name = "visual_json_classification"
        temperature = get_task_temperature(
            VISION_MODEL_RUNTIME, task_name, channel="vision", default=0.0
        )
        messages = [
            {"role": "system", "content": json_system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    *[{"type": "image_url", "image_url": {"url": uri}} for uri in images],
                ],
            },
        ]
        logger.info(
            "Sending prompt and image to OpenAI-compatible model '%s'.",
            actual_model_name,
        )
        structured_options = {}
        if response_schema is not None:
            structured_options['response_format'] = {
                'type': 'json_schema',
                'json_schema': {
                    'name': 'visual_extraction', 'strict': True,
                    'schema': response_schema,
                },
            }
        _start_model_transport("Visual model")
        completion = client.chat.completions.create(
            model=actual_model_name, messages=messages, temperature=temperature,
            max_tokens=VISION_MAX_TOKENS if max_response_tokens is None else max_response_tokens, **structured_options,
        )
        response_text = completion.choices[0].message.content
        try:
            usage = getattr(completion, "usage", None)
            _thread_local_usage.value = usage.model_dump() if usage else {}
        except Exception:
            pass
        if getattr(completion.choices[0], 'finish_reason', None) == 'length':
            raise ModelOutputLimitError('Visual model reached its output token limit', response_text or '')
    except Exception as e:
        logger.error(
            "Error with OpenAI-compatible visual model '%s': %s", actual_model_name, e
        )
        raise
    finally:
        _close_model_client(client)

    if preserve_response:
        if not isinstance(response_text, str):
            raise ModelContractError('Visual model returned no text content')
        return response_text
    return sanitize_model_response_text(response_text)


_text_task_deadline = ContextVar('text_task_deadline', default=None)


def run_text_json_task(
    *,
    task_name,
    prompt,
    parser,
    retry=3,
    audit_path=None,
    metadata=None,
    timeout_seconds=None,
    response_schema=None,
    deadline=None,
    max_tokens=None,
    request_factory=None,
    repair_contract=False,
):
    if perception_provider.provider() == 'agent':
        return _agent_text_json_task(
            task_name=task_name, prompt=prompt, parser=parser,
            response_schema=response_schema, request_factory=request_factory, about=metadata)
    _require_text_model()

    retry_delays = get_retry_delays(TEXT_MODEL_RUNTIME, task_name, channel="text")
    json_system_prompt = get_system_prompt(
        TEXT_MODEL_RUNTIME,
        "text",
        "json_extraction",
        "You are a precise information extraction assistant. Return JSON only.",
    )
    temperature = get_task_temperature(
        TEXT_MODEL_RUNTIME, task_name, channel="text", default=0.0
    )
    request_timeout = LLM_MODEL_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    if type(request_timeout) not in (int, float) or not math.isfinite(request_timeout) or request_timeout <= 0:
        raise ValueError('timeout_seconds must be a positive finite number')
    token_limit = getattr(constants, 'TEXT_MAX_TOKENS', 8192) if max_tokens is None else max_tokens
    if type(token_limit) is not int or token_limit <= 0:
        raise ValueError('max_tokens must be a positive integer')
    _hard_ceiling = getattr(constants, "LLM_MODEL_HARD_TIMEOUT_CEILING_SECONDS", 240)
    if request_timeout > _hard_ceiling:
        logger.warning(
            "Capping text model timeout for %s from %ss to hard ceiling %ss.",
            task_name,
            request_timeout,
            _hard_ceiling,
        )
        request_timeout = _hard_ceiling

    inherited_deadline = _text_task_deadline.get()
    if inherited_deadline is not None:
        deadline = inherited_deadline if deadline is None else min(deadline, inherited_deadline)
    elif repair_contract and deadline is None:
        deadline = time.monotonic() + request_timeout

    repair_messages = []
    repair_temperatures = []
    call_metadata = {
        **(metadata or {}),
        'structured_output': response_schema is not None,
        'max_tokens': token_limit,
        'model': LLM_TEXT_MODEL_NAME,
        'url': LLM_TEXT_MODEL_URL,
        'prompt_sha256': hashlib.sha256(str(prompt).encode()).hexdigest()[:16],
        'prompt_chars': len(str(prompt)),
        'timeout_seconds': request_timeout,
        'outer_timeout_seconds': request_timeout + LLM_MODEL_OUTER_TIMEOUT_PADDING_SECONDS,
    }

    def _on_retry(exc, response_text, attempt):
        if classify_exception(exc) == "contract_error" and response_text:
            repair_temperatures.append(min(1.0, temperature + 0.4 * len(repair_temperatures)))
            repair_messages[:] = [
                {"role": "assistant", "content": response_text[:12000]},
                {
                    "role": "user",
                    "content": (
                        "The previous response failed output validation: "
                        + str(exc)[:2000]
                        + "\nReturn a complete corrected JSON object that satisfies the original "
                        "task and output contract. Use only source evidence; do not invent values."
                    ),
                },
            ]

    def _operation():
        current_prompt, current_schema = (prompt, response_schema) if request_factory is None else request_factory()
        if not isinstance(current_prompt, str) or not current_prompt.strip():
            raise ModelContractError('Model request requires a non-empty prompt')
        if current_schema is not None and not isinstance(current_schema, dict):
            raise ModelContractError('Model response schema must be an object')
        if response_schema is not None and current_schema is None:
            raise ModelContractError('Request factory cannot remove required structured output')
        call_metadata.update(
            prompt_sha256=hashlib.sha256(current_prompt.encode()).hexdigest()[:16],
            prompt_chars=len(current_prompt),
            structured_output=current_schema is not None,
        )
        logger.info(
            "Calling LLM '%s' at '%s' for %s.",
            LLM_TEXT_MODEL_NAME,
            LLM_TEXT_MODEL_URL,
            task_name,
        )

        def _run():
            client = None
            try:
                call_timeout = _model_request_timeout(request_timeout, task_name)
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ModelTimeoutError(f"{task_name} exceeded its deadline")
                    call_timeout = min(call_timeout, remaining)
                client = require_openai()(
                    api_key=LLM_TEXT_MODEL_KEY,
                    base_url=LLM_TEXT_MODEL_URL,
                    timeout=call_timeout,
                    max_retries=0,
                )
                structured_options = {}
                if current_schema is not None:
                    structured_options["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": task_name,
                            "strict": True,
                            "schema": current_schema,
                        },
                    }
                _start_model_transport(task_name)
                response = client.chat.completions.create(
                    model=LLM_TEXT_MODEL_NAME,
                    messages=[
                        {"role": "system", "content": json_system_prompt},
                        {"role": "user", "content": current_prompt},
                    ]
                    + repair_messages,
                    temperature=repair_temperatures[-1] if repair_messages else temperature,
                    max_tokens=token_limit,
                    **structured_options,
                )
                try:
                    usage = getattr(response, "usage", None)
                    _thread_local_usage.value = usage.model_dump() if usage else {}
                except Exception:
                    _thread_local_usage.value = {}
                content = response.choices[0].message.content
                if getattr(response.choices[0], 'finish_reason', None) == 'length':
                    raise ModelOutputLimitError(f'{task_name} reached its output token limit', content or '')
                if current_schema is not None:
                    if not isinstance(content, str):
                        raise ModelContractError(
                            f"{task_name} returned no text content"
                        )
                    return content
                return sanitize_model_response_text(content or "")
            finally:
                _close_model_client(client)

        outer_timeout = request_timeout + LLM_MODEL_OUTER_TIMEOUT_PADDING_SECONDS
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ModelTimeoutError(f"{task_name} exceeded its deadline")
            outer_timeout = min(outer_timeout, remaining)
        semaphore = (
            _visual_model_semaphore
            if _uses_vision_provider(LLM_TEXT_MODEL_URL)
            else _text_model_semaphore
        )
        return _run_bounded_model_call(
            _run,
            semaphore=semaphore,
            timeout_seconds=outer_timeout,
            label="Text model",
            shared_slots=_shared_vision_provider_slots(LLM_TEXT_MODEL_URL),
        )

    deadline_token = _text_task_deadline.set(deadline)
    try:
        return run_json_task(
            task_name=task_name,
            channel="text",
            operation=_operation,
            parser=parser,
            on_retry=_on_retry,
            repair_contract=repair_contract,
            deadline=deadline,
            retry=retry,
            retry_delays=retry_delays,
            audit_path=audit_path,
            metadata=call_metadata,
        )
    finally:
        _text_task_deadline.reset(deadline_token)


def _require_text_model():
    """The text model must be configured unless the answering agent takes
    every text question."""
    if perception_provider.provider() == 'agent':
        return
    if not LLM_TEXT_MODEL_KEY or not LLM_TEXT_MODEL_URL or not LLM_TEXT_MODEL_NAME:
        raise ValueError("OpenAI-compatible text model is not configured.")


def ask_agent(ask, reject, parse):
    """Get the answering agent's reply through the output contract. A reply
    that breaks the contract is rejected and asked again in place, up to
    REASK_LIMIT times; the last reply is parsed as is, so a hopeless one
    fails the call and stays on record instead of lingering as a pending
    request."""
    for attempt in range(perception_provider.REASK_LIMIT):
        answer = ask()
        if attempt == perception_provider.REASK_LIMIT - 1:
            return parse(answer)
        try:
            return reject(answer)
        except PerceptionPromptNeeded:
            continue


def _agent_text_json_task(*, task_name, prompt, parser, response_schema, request_factory, about):
    """One text question for the answering agent, in place of the text model."""
    from utils.perception_provider import reasking_parser, text_call
    question, schema = (prompt, response_schema) if request_factory is None else request_factory()
    if not isinstance(question, str) or not question.strip():
        raise ModelContractError('Model request requires a non-empty prompt')
    ask = lambda: sanitize_model_response_text(
        text_call(question, task_name, response_schema=schema, about=about))
    reject = reasking_parser(parser, prompt=question, image_path=None,
                             response_schema=schema, task_name=task_name)
    return ask_agent(ask, reject, parser)


def run_vision_json_task(
    *,
    task_name,
    image_file=None,
    prompt,
    parser,
    retry=None,
    audit_path=None,
    metadata=None,
    preserve_response=False,
    image_files=None,
    response_schema=None,
    context=None,
    max_response_tokens=None,
    on_retry=None,
):
    """``context`` names what the question refers to besides the image.
    The answering agent's answers are kept per request, and the prompt's
    text is not part of a request's identity: a list of names the answer
    has to fit belongs in ``context``."""
    if image_files is not None and image_file is not None:
        raise ValueError('Specify image_file or image_files, not both')
    paths = image_files if image_files is not None else [image_file]
    if not isinstance(paths, (list, tuple)) or not paths:
        raise ValueError('At least one image is required')
    for path in paths:
        if not isinstance(path, (str, os.PathLike)):
            raise ValueError('Image paths must be strings or path objects')
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Image file for {task_name} not found: {path}")

    if perception_provider.provider() == 'agent':
        from utils.perception_provider import reasking_parser
        ask = lambda: call_visual_model(
            image_file, prompt, retries=1,
            image_files=tuple(paths) if image_files is not None else None,
            response_schema=response_schema, task_name=task_name, about=metadata,
            context=context)
        if parser is None:
            return ask()
        reject = reasking_parser(
            parser, prompt=prompt, image_path=str(paths[0]),
            extra_image_paths=[str(p) for p in paths[1:]]
            if image_files is not None else None,
            response_schema=response_schema, task_name=task_name, context=context,
        )
        return ask_agent(ask, reject, parser)
    if image_files is not None:
        image_files = tuple(paths)

    refused = []

    def _ask(asked):
        if image_files is not None or response_schema is not None or max_response_tokens is not None:
            return call_visual_model(
                image_file, asked, retries=1, preserve_response=preserve_response,
                image_files=image_files, response_schema=response_schema,
                **({"max_response_tokens": max_response_tokens} if max_response_tokens is not None else {}),
            )
        if preserve_response:
            return call_visual_model(image_file, asked, retries=1, preserve_response=True)
        return call_visual_model(image_file, asked, retries=1)

    def _parse(response_text):
        try:
            return parser(response_text)
        except ValueError as exc:
            refused.append(str(exc))
            raise

    def _operation():
        return _ask(contract_correction(prompt, refused[-1]) if refused else prompt)

    return run_json_task(
        task_name=task_name,
        channel="vision",
        operation=_operation,
        parser=parser if parser is None else _parse,
        retry=VISION_MODEL_MAX_RETRIES if retry is None else retry,
        retry_delays=get_retry_delays(
            VISION_MODEL_RUNTIME, task_name, channel="vision"
        ),
        audit_path=audit_path,
        on_retry=on_retry,
        metadata={
            **(metadata or {}),
            "preserve_response": preserve_response,
            "model": VISUAL_MODEL_NAME,
            "url": VISUAL_MODEL_URL,
            "image_file": str(image_file),
            "image_files": [str(path) for path in paths],
            "structured_output": response_schema is not None,
            "prompt_chars": len(str(prompt or "")),
        },
    )


def normalize_structure_type(value):
    if not isinstance(value, str):
        return 'uncertain'

    normalized = value.strip().lower().replace('-', '_').replace(' ', '_')
    alias_map = {
        'complete': 'complete_compound',
        'complete_molecule': 'complete_compound',
        'complete_compound': 'complete_compound',
        'full_compound': 'complete_compound',
        'full_molecule': 'complete_compound',
        'molecule': 'complete_compound',
        'specific_molecule': 'complete_compound',
        'markush': 'markush',
        'markush_structure': 'markush',
        'fragment': 'fragment',
        'partial': 'fragment',
        'partial_structure': 'fragment',
        'noise': 'noise',
        'artifact': 'noise',
        'non_molecule': 'noise',
        'non_molecular': 'noise',
        'uncertain': 'uncertain',
        'unknown': 'uncertain',
        'ambiguous': 'uncertain',
    }
    if normalized in alias_map:
        return alias_map[normalized]
    if 'markush' in normalized or 'rgroup' in normalized or 'r_group' in normalized:
        return 'markush'
    if 'fragment' in normalized or 'partial' in normalized or 'substituent' in normalized:
        return 'fragment'
    if 'noise' in normalized or 'artifact' in normalized or 'reaction' in normalized or 'text' in normalized:
        return 'noise'
    if 'complete' in normalized or 'full' in normalized or 'specific' in normalized:
        return 'complete_compound'
    return 'uncertain'


def coerce_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {'true', 'yes', '1', 'y'}:
            return True
        if normalized in {'false', 'no', '0', 'n'}:
            return False
    return None


def analyze_border_contact(image_file, dark_threshold=245, band_width=4, ratio_threshold=0.035):
    """
    Detects whether non-white drawing content strongly touches the image border,
    which is a useful cue for cropped/partial structures.
    """
    if PIL is None:
        return {
            'suspicious': False,
            'sides': [],
            'ratios': {},
        }

    try:
        img = PIL.Image.open(image_file).convert('L')
        width, height = img.size
        if width <= 0 or height <= 0:
            return {'suspicious': False, 'sides': [], 'ratios': {}}

        band_width = max(1, min(band_width, width, height))
        pixels = img.load()

        def ratio_for_side(side):
            dark = 0
            total = 0
            if side == 'left':
                for x in range(band_width):
                    for y in range(height):
                        total += 1
                        if pixels[x, y] < dark_threshold:
                            dark += 1
            elif side == 'right':
                for x in range(max(0, width - band_width), width):
                    for y in range(height):
                        total += 1
                        if pixels[x, y] < dark_threshold:
                            dark += 1
            elif side == 'top':
                for y in range(band_width):
                    for x in range(width):
                        total += 1
                        if pixels[x, y] < dark_threshold:
                            dark += 1
            elif side == 'bottom':
                for y in range(max(0, height - band_width), height):
                    for x in range(width):
                        total += 1
                        if pixels[x, y] < dark_threshold:
                            dark += 1
            return dark / total if total else 0.0

        ratios = {
            'left': ratio_for_side('left'),
            'right': ratio_for_side('right'),
            'top': ratio_for_side('top'),
            'bottom': ratio_for_side('bottom'),
        }
        suspicious_sides = [side for side, ratio in ratios.items() if ratio >= ratio_threshold]
        return {
            'suspicious': bool(suspicious_sides),
            'sides': suspicious_sides,
            'ratios': ratios,
        }
    except Exception as e:
        logger.warning("Failed to analyze border contact for %s: %s", image_file, e)
        return {'suspicious': False, 'sides': [], 'ratios': {}}


def classify_structure_candidate(image_file, prompt=None, strictness=None, audit_path=None):
    """
    Classifies a candidate structure image so that only complete compounds proceed downstream.
    """
    if not os.path.exists(image_file):
        raise FileNotFoundError(f"Image file for classify_structure_candidate not found: {image_file}")

    strictness = normalize_filter_strictness(strictness or STRUCTURE_FILTER_STRICTNESS)
    if prompt is None:
        prompt = build_classify_structure_prompt(strictness=strictness)

    try:
        def _parse_candidate_response(text):
            parsed = parse_structure_classification_payload(
                text,
                'classify_structure_candidate',
                'classify_structure_candidate',
            )
            parsed['raw_response'] = text or ''
            return parsed

        payload = run_vision_json_task(
            task_name='classify_structure_candidate',
            image_file=image_file,
            prompt=prompt,
            parser=_parse_candidate_response,
            context={'classification_prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()},
            metadata={'strictness': strictness},
            audit_path=audit_path,
        )
    except PerceptionPromptNeeded:
        raise
    except Exception as e:
        logger.warning("classify_structure_candidate failed for %s: %s", image_file, e)
        return {
            'structure_type': 'uncertain',
            'is_complete_compound': False,
            'confidence': 'low',
            'reason': f'model_call_failed: {e}',
            'raw_response': '',
            'border_contact': {'suspicious': False, 'sides': [], 'ratios': {}},
            'strictness': strictness,
            'MODEL_CALL_OK': False,
            'ERROR_TYPE': classify_exception(e),
            'OUTPUT_CONTRACT_ERROR': str(e),
        }

    structure_type = payload['structure_type']
    is_complete_compound = payload['is_complete_compound']
    response_text = payload.get('raw_response', '')
    largest_ring = payload.get('largest_ring')

    border_contact = analyze_border_contact(image_file)
    first_answer_settles = (
        structure_type == 'complete_compound'
        and str(payload.get('confidence') or '').strip().lower() == 'high'
        and not perception_provider.resampling_enabled()
    )
    should_run_crop_check = (
        structure_type == 'complete_compound'
        and border_contact.get('suspicious')
        and perception_provider.resampling_enabled()
    )
    if strictness == 'permissive':
        should_run_crop_check = False

    crop_check_confirmed_not_cropped = first_answer_settles
    visual_review_errors = []
    if should_run_crop_check:
        crop_check_prompt = build_crop_check_prompt(', '.join(border_contact.get('sides', [])) or 'none', strictness=strictness)
        try:
            def _parse_crop_response(text):
                parsed = parse_crop_check_payload(text)
                parsed['raw_response'] = text or ''
                return parsed

            crop_check_payload = run_vision_json_task(
                task_name='crop_check',
                image_file=image_file,
                prompt=crop_check_prompt,
                parser=_parse_crop_response,
                metadata={'strictness': strictness, 'border_sides': border_contact.get('sides', [])},
                audit_path=audit_path,
            )
            crop_check_response_text = crop_check_payload.get('raw_response', '')
        except PerceptionPromptNeeded:
            raise
        except Exception as e:
            logger.warning("crop-check visual model failed for %s: %s", image_file, e)
            crop_check_response_text = ''
            visual_review_errors.append(f'crop-check model error: {e}')
        if crop_check_response_text:
            crop_status = crop_check_payload['crop_status']
            is_cropped = crop_check_payload['is_cropped']
            if is_cropped or crop_status == 'fragment':
                structure_type = 'fragment'
                is_complete_compound = False
                response_text = crop_check_response_text
                payload = {
                    'structure_type': 'fragment',
                    'is_complete_compound': False,
                    'confidence': crop_check_payload['confidence'],
                    'reason': crop_check_payload['reason'],
                }
            elif crop_status == 'not_cropped':
                crop_check_confirmed_not_cropped = True

    should_run_border_review = (
        structure_type == 'complete_compound'
        and border_contact.get('suspicious')
        and not first_answer_settles
    )
    if strictness == 'permissive':
        should_run_border_review = False

    border_review_confirmed_complete = False
    if should_run_border_review:
        review_prompt = build_border_review_prompt(', '.join(border_contact.get('sides', [])) or 'none', strictness=strictness)
        try:
            def _parse_border_response(text):
                parsed = parse_structure_classification_payload(
                    text,
                    'border_review',
                    'border_review',
                )
                parsed['raw_response'] = text or ''
                return parsed

            review_payload = run_vision_json_task(
                task_name='border_review',
                image_file=image_file,
                prompt=review_prompt,
                parser=_parse_border_response,
                metadata={'strictness': strictness, 'border_sides': border_contact.get('sides', [])},
                audit_path=audit_path,
            )
            review_response_text = review_payload.get('raw_response', '')
        except PerceptionPromptNeeded:
            raise
        except Exception as e:
            logger.warning("border-review visual model failed for %s: %s", image_file, e)
            review_response_text = ''
            visual_review_errors.append(f'border-review model error: {e}')
        if review_response_text:
            review_type = review_payload['structure_type']
            review_complete = review_payload['is_complete_compound']
            if review_type != 'complete_compound':
                structure_type = review_type
                is_complete_compound = bool(review_complete)
                response_text = review_response_text
                payload = review_payload
            else:
                border_review_confirmed_complete = True

    if (
        structure_type == 'complete_compound'
        and border_contact.get('suspicious')
        and visual_review_errors
        and not (crop_check_confirmed_not_cropped or border_review_confirmed_complete)
    ):
        structure_type = 'uncertain'
        is_complete_compound = False
        payload['confidence'] = 'low'
        payload['reason'] = '; '.join(visual_review_errors[:2])

    if strictness == 'strict' and structure_type == 'complete_compound' and border_contact.get('suspicious'):
        suspicious_sides = set(border_contact.get('sides') or [])
        visual_review_confirmed_complete = crop_check_confirmed_not_cropped or border_review_confirmed_complete
        if suspicious_sides.intersection({'left', 'right', 'top', 'bottom'}) and not visual_review_confirmed_complete:
            structure_type = 'uncertain'
            is_complete_compound = False
            if not isinstance(payload, dict):
                payload = {}
            payload['reason'] = (
                f"Border-contact review: drawing touches image border "
                f"on {', '.join(sorted(suspicious_sides))}, and visual completeness was not confirmed."
            )

    reason = payload.get('reason') if isinstance(payload.get('reason'), str) else ''
    confidence = payload.get('confidence') if isinstance(payload.get('confidence'), str) else ''
    return {
        'structure_type': structure_type,
        'is_complete_compound': bool(is_complete_compound),
        'confidence': confidence,
        'reason': (reason or '').strip(),
        'raw_response': response_text or '',
        'border_contact': border_contact,
        'strictness': strictness,
        'largest_ring': largest_ring,
        'terminal_wavy_attachment': structure_type == 'fragment' and payload.get('terminal_wavy_attachment', False),
        'MODEL_CALL_OK': True,
    }


def structure_to_id(image_file, prompt=None, audit_path=None, metadata=None):
    """
    Extracts the compound ID from a chemical structure image using the visual model
    configured by VISUAL_MODEL_NAME, VISUAL_MODEL_URL, and VISUAL_MODEL_KEY.
    """

    if not os.path.exists(image_file):
        raise FileNotFoundError(f"Image file for structure_to_id not found: {image_file}")

    if prompt is None:
        prompt = build_structure_to_id_prompt()
    response_text = ''
    try:
        def _parse_structure_to_id_response(text):
            parsed = parse_visual_structure_id_payload(text)
            parsed['RAW_RESPONSE'] = text or ''
            return parsed

        payload = run_vision_json_task(
            task_name='structure_to_id',
            image_file=image_file,
            prompt=prompt,
            parser=_parse_structure_to_id_response,
            audit_path=audit_path,
            metadata=metadata,
        )
        payload['MODEL_CALL_OK'] = True
        return payload
    except (PerceptionPromptNeeded, perception_provider._Deferred):
        raise
    except Exception as e:
        logger.warning("structure_to_id failed for %s: %s", image_file, e)
        return {
            'COMPOUND_ID': 'None',
            'VISUAL_ROLE': 'unknown',
            'ID_SOURCE': 'none',
            'EVIDENCE': f'model_call_failed: {e}',
            'CONFIDENCE': 'low',
            'RAW_RESPONSE': '',
            'MODEL_CALL_OK': False,
            'ERROR_TYPE': classify_exception(e),
            'OUTPUT_CONTRACT_ERROR': str(e),
        }


def review_structure_box_completeness(
    image_file,
    candidate,
    prompt=None,
    audit_path=None,
    metadata=None,
):
    if not os.path.exists(image_file):
        raise FileNotFoundError(f"Image file for review_structure_box_completeness not found: {image_file}")

    if prompt is None:
        prompt = build_review_structure_box_completeness_prompt(candidate)
    try:
        def _parse_box_response(text):
            parsed = parse_structure_box_completeness_payload(text)
            parsed['raw_response'] = text or ''
            return parsed

        payload = run_vision_json_task(
            task_name='review_structure_box_completeness',
            image_file=image_file,
            prompt=prompt,
            parser=_parse_box_response,
            audit_path=audit_path,
            metadata=metadata,
        )
        payload['model_call_ok'] = True
        return payload
    except Exception as e:
        logger.warning("review_structure_box_completeness failed for %s: %s", image_file, e)
        return {
            'box_status': 'uncertain',
            'is_single_structure': False,
            'is_complete_box': False,
            'confidence': 'low',
            'evidence': f'model_call_failed: {e}',
            'raw_response': '',
            'model_call_ok': False,
            'error_type': classify_exception(e),
            'output_contract_error': str(e),
        }


def review_markush_fragment_pose(
    image_file,
    relationship,
    fragment_candidate,
    page_context,
    scaffold_candidate=None,
    prompt=None,
    audit_path=None,
    metadata=None,
):
    if not os.path.exists(image_file):
        raise FileNotFoundError(f"Image file for review_markush_fragment_pose not found: {image_file}")

    if prompt is None:
        prompt = build_review_markush_fragment_pose_prompt(
            relationship,
            fragment_candidate,
            page_context,
            scaffold_candidate=scaffold_candidate,
        )
    try:
        def _parse_markush_pose_response(text):
            parsed = parse_markush_fragment_pose_review_payload(text)
            parsed['raw_response'] = text or ''
            return parsed

        payload = run_vision_json_task(
            task_name='review_markush_fragment_pose',
            image_file=image_file,
            prompt=prompt,
            parser=_parse_markush_pose_response,
            audit_path=audit_path,
            metadata=metadata,
        )
        payload['model_call_ok'] = True
        return payload
    except Exception as e:
        logger.warning("review_markush_fragment_pose failed for %s: %s", image_file, e)
        return {
            'visual_role': 'unknown',
            'molnextr_consistent': False,
            'has_attachment_evidence': False,
            'variable_position_visible': False,
            'pose_consistency': 'unknown',
            'assembly_status': 'uncertain',
            'confidence': 'low',
            'evidence': f'model_call_failed: {e}',
            'raw_response': '',
            'model_call_ok': False,
            'error_type': classify_exception(e),
            'output_contract_error': str(e),
        }


def review_markush_substituent_cell(
    image_file,
    candidate,
    page_context,
    prompt=None,
    audit_path=None,
    metadata=None,
):
    if not os.path.exists(image_file):
        raise FileNotFoundError(f"Image file for review_markush_substituent_cell not found: {image_file}")

    if prompt is None:
        prompt = build_review_markush_substituent_cell_prompt(candidate, page_context)
    try:
        def _parse_substituent_cell_response(text):
            parsed = parse_markush_substituent_cell_review_payload(text)
            parsed['raw_response'] = text or ''
            return parsed

        payload = run_vision_json_task(
            task_name='review_markush_substituent_cell',
            image_file=image_file,
            prompt=prompt,
            parser=_parse_substituent_cell_response,
            audit_path=audit_path,
            metadata=metadata,
        )
        payload['model_call_ok'] = True
        return payload
    except Exception as e:
        logger.warning("review_markush_substituent_cell failed for %s: %s", image_file, e)
        return {
            'visual_role': 'unknown',
            'compound_id': 'None',
            'compound_id_source': 'none',
            'variable_position': '',
            'substituent_text': '',
            'has_visual_structure': False,
            'has_attachment_evidence': False,
            'confidence': 'low',
            'evidence': f'model_call_failed: {e}',
            'raw_response': '',
            'model_call_ok': False,
            'error_type': classify_exception(e),
            'output_contract_error': str(e),
        }


def review_markush_fragment_candidate(
    image_file,
    fragment_candidate,
    page_context,
    relationship=None,
    prompt=None,
    audit_path=None,
    metadata=None,
):
    if not os.path.exists(image_file):
        raise FileNotFoundError(f"Image file for review_markush_fragment_candidate not found: {image_file}")

    if prompt is None:
        prompt = build_review_markush_fragment_candidate_prompt(fragment_candidate, page_context, relationship=relationship)
    fragment = fragment_candidate or {}
    relation = relationship or {}
    graph = fragment.get('molblock_full') or fragment.get('molblock') or ''
    review_context = {
        'fragment_smiles': fragment.get('smiles') or '',
        'fragment_graph_sha256': hashlib.sha256(graph.encode()).hexdigest(),
        'compound_id': relation.get('compound_id'),
        'variables': relation.get('variable_positions') or [],
        'scaffold_ref': relation.get('scaffold_ref'),
    }
    try:
        def _parse_fragment_candidate_response(text):
            parsed = parse_markush_fragment_candidate_review_payload(text)
            parsed['raw_response'] = text or ''
            return parsed

        payload = run_vision_json_task(
            task_name='review_markush_fragment_candidate',
            image_file=image_file,
            prompt=prompt,
            parser=_parse_fragment_candidate_response,
            audit_path=audit_path,
            metadata=metadata,
            context=review_context,
        )
        payload['model_call_ok'] = True
        return payload
    except Exception as e:
        logger.warning("review_markush_fragment_candidate failed for %s: %s", image_file, e)
        return {
            'visual_role': 'unknown',
            'compound_id': 'None',
            'compound_id_source': 'none',
            'variable_position': '',
            'molnextr_consistent': False,
            'has_attachment_evidence': False,
            'molnextr_has_attachment_atom': False,
            'attachment_site_consistent': False,
            'confidence': 'low',
            'evidence': f'model_call_failed: {e}',
            'raw_response': '',
            'model_call_ok': False,
            'error_type': classify_exception(e),
            'output_contract_error': str(e),
        }


def build_review_assembled_structure_prompt(assembly, scaffold_candidate, fragment_candidates):
    def project(item, keys):
        return {key: item[key] for key in keys if isinstance(item, dict) and key in item}
    return render_skill_reference(
        'biocheminsight-vision-models',
        'references/review_assembled_structure_prompt.md',
        {'ASSEMBLY_JSON': json.dumps(project(assembly, ('compound_id','variable_positions','substituent_assignments','source_pages','table_assignment_evidence','text_assignment_evidence','text_default_assignments')),ensure_ascii=False),
         'SCAFFOLD_JSON': json.dumps(project(scaffold_candidate, ('ref','page','structure_type')),ensure_ascii=False),
         'FRAGMENTS_JSON': json.dumps([project(item, ('ref','page','structure_type','candidate_source','text_evidence')) for item in fragment_candidates or []],ensure_ascii=False)})


def parse_assembled_structure_review_payload(response_text):
    task_name = 'review_assembled_structure'
    schema = VISION_MODEL_OUTPUT_SCHEMAS.get(task_name, {})
    payload = parse_validated_json_object(response_text, schema, task_name)
    require_object_contract(payload, schema, task_name, prefix='payload')
    consistent = bool(payload.get('consistent'))
    confidence = str(payload.get('confidence') or '').strip().lower()
    evidence = str(payload.get('evidence') or '').strip()
    issues = [str(item or '').strip() for item in payload.get('issues') or [] if str(item or '').strip()]
    if not consistent and confidence == 'high' and not issues:
        raise ModelContractError(f"{task_name} payload high-confidence rejection requires non-empty issues")
    return {
        'consistent': consistent,
        'confidence': confidence,
        'issues': issues,
        'evidence': evidence,
    }


def review_assembled_structure(
    assembled_image_file,
    assembly,
    scaffold_candidate,
    fragment_candidates,
    prompt=None,
    audit_path=None,
    metadata=None,
):
    """Post-assembly visual verification (A2)."""
    if not os.path.exists(assembled_image_file):
        raise FileNotFoundError(f"Image file for review_assembled_structure not found: {assembled_image_file}")

    if prompt is None:
        prompt = build_review_assembled_structure_prompt(assembly, scaffold_candidate, fragment_candidates)
    try:
        payload = run_vision_json_task(
            task_name='review_assembled_structure',
            image_file=assembled_image_file,
            prompt=prompt,
            parser=parse_assembled_structure_review_payload,
            audit_path=audit_path,
            metadata=metadata,
            context={'review_prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()},
        )
        payload['model_call_ok'] = True
        return payload
    except Exception as e:
        logger.warning("review_assembled_structure failed for %s: %s", assembled_image_file, e)
        return {
            'consistent': False,
            'confidence': 'low',
            'issues': [],
            'evidence': f'model_call_failed: {e}',
            'raw_response': '',
            'model_call_ok': False,
            'error_type': classify_exception(e),
            'output_contract_error': str(e),
        }


def get_compound_id_from_description(description, audit_path=None, metadata=None):
    """
    Extracts a compound ID from a description string using an OpenAI-compatible text model.
    """

    prompt = build_description_to_id_prompt(description)
    retry = 3

    def _parser(response_text):
        return parse_compound_id_payload(
            response_text,
            'get_compound_id_from_description',
            'get_compound_id_from_description',
            none_value="None",
        )

    return run_text_json_task(
        task_name='get_compound_id_from_description',
        prompt=prompt,
        parser=_parser,
        retry=retry,
        audit_path=audit_path,
        metadata={
            'description_chars': len(str(description or '')),
            **(metadata or {}),
        },
    )


def resolve_compound_id_alias(raw_id, compound_id_list, context='', audit_path=None, metadata=None):
    """
    Resolve a raw/aliased compound ID to one canonical ID from the provided allowlist.
    Returns None when resolution is ambiguous or unsupported.
    """
    prompt = build_resolve_compound_id_alias_prompt(raw_id, compound_id_list, context=context)
    retry = 3

    def _parser(response_text):
        return parse_compound_id_payload(
            response_text,
            'resolve_compound_id_alias',
            'resolve_compound_id_alias',
            allowed_ids=compound_id_list,
            none_value=None,
        )

    return run_text_json_task(
        task_name='resolve_compound_id_alias',
        prompt=prompt,
        parser=_parser,
        retry=retry,
        audit_path=audit_path,
        metadata={
            'raw_id': str(raw_id or ''),
            'compound_id_count': len(compound_id_list or []),
            'context_chars': len(str(context or '')),
            **(metadata or {}),
        },
    )


def build_translate_compound_name_prompt(compound_name):
    return render_skill_reference(
        'biocheminsight-text-models',
        'references/translate_compound_name_prompt.md',
        {
            'COMPOUND_NAME': str(compound_name or ''),
        },
    )


def translate_compound_name(compound_name, retry=2, audit_path=None, metadata=None, timeout_seconds=None):
    """
    Translate a non-English compound name into English for external database
    lookup. Translation only: never a structure source. Returns '' when the
    text does not name a definite compound.
    """
    prompt = build_translate_compound_name_prompt(compound_name)

    def _parser(response_text):
        payload = parse_validated_json_object(
            response_text,
            TEXT_MODEL_OUTPUT_SCHEMAS.get('translate_compound_name', {}),
            'translate_compound_name',
        )
        name = str(payload.get('name') or '').strip()
        return name

    return run_text_json_task(
        task_name='translate_compound_name',
        prompt=prompt,
        parser=_parser,
        retry=retry,
        audit_path=audit_path,
        timeout_seconds=timeout_seconds,
        metadata={
            'compound_name_chars': len(str(compound_name or '')),
            **(metadata or {}),
        },
    )


def build_extract_series_member_assignments_prompt(series_records, page_contexts):
    return render_skill_reference(
        'biocheminsight-text-models',
        'references/extract_series_member_assignments_prompt.md',
        {
            'SERIES_RECORDS_JSON': json.dumps(series_records or [], ensure_ascii=False, indent=2),
            'PAGE_CONTEXTS_JSON': json.dumps(page_contexts or [], ensure_ascii=False, indent=2),
        },
    )


SERIES_ASSIGNMENT_MAX_MEMBERS_PER_CALL = 8


def extract_series_member_assignments(
    series_records,
    page_contexts,
    retry=2,
    audit_path=None,
    metadata=None,
    timeout_seconds=None,
):
    """
    Extract per-member definitions (substituent text, full names) for series
    compounds directly from page text; evidence-driven, large series queried
    in member batches.
    """
    series_records = [item for item in (series_records or []) if isinstance(item, dict)]
    page_contexts = [item for item in (page_contexts or []) if isinstance(item, dict)]
    expected_series_ids = [
        str(item.get('series_id') or '').strip()
        for item in series_records
        if str(item.get('series_id') or '').strip()
    ]
    if not expected_series_ids:
        return {'series': []}
    largest = max(
        len(list(item.get('member_ids') or []))
        for item in series_records
    )
    if largest <= SERIES_ASSIGNMENT_MAX_MEMBERS_PER_CALL:
        return _extract_series_member_assignments_call(
            series_records,
            page_contexts,
            retry=retry,
            audit_path=audit_path,
            metadata=metadata,
            timeout_seconds=timeout_seconds,
        )
    merged = {'series': []}
    merged_by_id = {}
    for start in range(0, largest, SERIES_ASSIGNMENT_MAX_MEMBERS_PER_CALL):
        batch = []
        for item in series_records:
            member_ids = list(item.get('member_ids') or [])[start:start + SERIES_ASSIGNMENT_MAX_MEMBERS_PER_CALL]
            batch.append({**item, 'member_ids': member_ids})
        batch_result = _extract_series_member_assignments_call(
            batch,
            page_contexts,
            retry=retry,
            audit_path=audit_path,
            metadata={
                **(metadata or {}),
                'scope': 'series_member_synthesis_batch',
                'member_offset': start,
            },
            timeout_seconds=timeout_seconds,
            allowed_members_by_series={
                str(item.get('series_id') or '').strip(): list(item.get('member_ids') or [])
                for item in series_records
            },
        )
        for entry in batch_result.get('series') or []:
            series_id = str(entry.get('series_id') or '')
            target = merged_by_id.get(series_id)
            if target is None:
                target = {'series_id': series_id, 'members': []}
                merged_by_id[series_id] = target
                merged['series'].append(target)
            seen = {str(member.get('compound_id') or '') for member in target['members']}
            for member in entry.get('members') or []:
                compound_id = str(member.get('compound_id') or '')
                if compound_id in seen:
                    continue
                seen.add(compound_id)
                target['members'].append(member)
    return merged


def _extract_series_member_assignments_call(
    series_records,
    page_contexts,
    retry=2,
    audit_path=None,
    metadata=None,
    timeout_seconds=None,
    allowed_members_by_series=None,
):
    expected_series_ids = [
        str(item.get('series_id') or '').strip()
        for item in (series_records or [])
        if isinstance(item, dict) and str(item.get('series_id') or '').strip()
    ]
    expected_members_by_series = {
        str(item.get('series_id') or '').strip(): list(item.get('member_ids') or [])
        for item in (series_records or [])
        if isinstance(item, dict)
    }
    if isinstance(allowed_members_by_series, dict) and allowed_members_by_series:
        expected_members_by_series = {
            series_id: list(members or [])
            for series_id, members in allowed_members_by_series.items()
        }
    allowed_pages = set()
    for item in page_contexts or []:
        try:
            allowed_pages.add(int(item.get('page')))
        except (TypeError, ValueError):
            continue
    if not expected_series_ids or not allowed_pages:
        return {'series': []}
    prompt = build_extract_series_member_assignments_prompt(series_records, page_contexts)
    schema = TEXT_MODEL_OUTPUT_SCHEMAS.get('extract_series_member_assignments', {})

    def _parser(response_text):
        payload = parse_validated_json_object(
            response_text,
            schema,
            'extract_series_member_assignments',
        )
        series_list = payload.get('series')
        if not isinstance(series_list, list):
            raise ModelContractError("extract_series_member_assignments payload has invalid series array")
        seen_series = []
        normalized_series = []
        for series in series_list:
            if not isinstance(series, dict):
                raise ModelContractError("extract_series_member_assignments series entry must be an object")
            series_id = str(series.get('series_id') or '').strip()
            if series_id not in expected_series_ids:
                raise ModelContractError(
                    f"extract_series_member_assignments returned unexpected series_id: {series_id}"
                )
            if series_id in seen_series:
                raise ModelContractError(
                    f"extract_series_member_assignments returned duplicate series_id: {series_id}"
                )
            seen_series.append(series_id)
            allowed_members = set(expected_members_by_series.get(series_id) or [])
            members = []
            for member in series.get('members') or []:
                if not isinstance(member, dict):
                    raise ModelContractError("extract_series_member_assignments member entry must be an object")
                compound_id = str(member.get('compound_id') or '').strip()
                if allowed_members and compound_id not in allowed_members:
                    raise ModelContractError(
                        f"extract_series_member_assignments returned unexpected member {compound_id} for series {series_id}"
                    )
                evidence_pages = []
                for page in member.get('evidence_pages') or []:
                    try:
                        page_int = int(page)
                    except (TypeError, ValueError):
                        continue
                    if page_int in allowed_pages:
                        evidence_pages.append(page_int)
                substituent_text = str(member.get('substituent_text') or '').strip()
                full_name = str(member.get('full_name') or '').strip()
                if not substituent_text and not full_name:
                    continue
                members.append(
                    {
                        'compound_id': compound_id,
                        'variable_position': str(member.get('variable_position') or '').strip(),
                        'substituent_text': substituent_text,
                        'full_name': full_name,
                        'evidence_pages': list(dict.fromkeys(evidence_pages)),
                        'evidence_summary': str(member.get('evidence_summary') or '').strip(),
                    }
                )
            normalized_series.append({'series_id': series_id, 'members': members})
        missing = [series_id for series_id in expected_series_ids if series_id not in seen_series]
        if missing:
            raise ModelContractError(
                f"extract_series_member_assignments missing series results: {missing}"
            )
        payload['series'] = normalized_series
        return payload

    return run_text_json_task(
        task_name='extract_series_member_assignments',
        prompt=prompt,
        parser=_parser,
        retry=retry,
        audit_path=audit_path,
        timeout_seconds=timeout_seconds,
        metadata={
            'series_count': len(expected_series_ids),
            'page_context_count': len(page_contexts),
            **(metadata or {}),
        },
    )
