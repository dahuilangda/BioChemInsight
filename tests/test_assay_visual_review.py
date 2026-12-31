import json

import pytest

import activity_parser
from utils import llm_utils
from utils.model_harness import ModelCapacityError, ModelContractError, ModelRequestError

ASSAY = "PARP10 · IC50 (µM)"
ENTRY = {
    "value": "62.9", "unit": "µM", "method": ASSAY, "description": "", "confidence": "medium", "reason": "Read from Table 2",
    "assay_match": {"target": ASSAY, "candidate": "IC50 (µM)", "compatible": True, "best_requested_assay": ASSAY, "reason": "Header read"},
}
DRAFT = {ASSAY: {"22": ENTRY}}
REQUEST = {ASSAY: [{"compound_id": "22", "reason": "Dense table"}]}
REPLACEMENT = {
    "assay_name": ASSAY, "compound_id": "22", "current_value": "62.9", "visual_value": "2.7", "unit": "µM", "description": "",
    "action": "replace", "confidence": "high", "evidence": "Row 22 of Table 2 reads 2.7",
}


def visual_review(monkeypatch, *, identify=lambda **kwargs: REQUEST, vision=lambda *args, **kwargs: {"corrections": [REPLACEMENT]},
                  reconcile=lambda **kwargs: kwargs["assay_dicts"]):
    monkeypatch.setattr(activity_parser, "ASSAY_VISUAL_VALUE_REVIEW_ENABLED", True)
    monkeypatch.setattr(activity_parser, "_extract_ocr_tables", lambda text: [])
    monkeypatch.setattr(activity_parser, "identify_assay_visual_review_requests", identify)
    monkeypatch.setattr(activity_parser, "_review_assay_values_with_vision", vision)
    monkeypatch.setattr(activity_parser, "reconcile_assay_values_with_visual_report", reconcile)


def test_a_capacity_signal_from_the_visual_review_is_not_swallowed(monkeypatch):
    def identify(**kwargs):
        raise ModelCapacityError("Provider at capacity")
    visual_review(monkeypatch, identify=identify)
    warnings = []

    with pytest.raises(ModelCapacityError):
        activity_parser._apply_visual_value_review("doc.pdf", [18], DRAFT, "text", warnings=warnings)
    assert warnings == []


def test_a_failed_review_step_is_reported_and_leaves_the_values_as_read(monkeypatch):
    def vision(*args, **kwargs):
        raise ModelRequestError("bad gateway", status=502)
    visual_review(monkeypatch, vision=vision)
    warnings = []

    result = activity_parser._apply_visual_value_review("doc.pdf", [18, 19], DRAFT, "text", warnings=warnings)

    assert result is DRAFT
    assert warnings == [{"scope": "assay_table_review", "pages": [18, 19], "error_type": "provider_error", "error": "bad gateway"}]


def test_a_failed_reconciliation_keeps_the_corrections_the_vision_model_made(monkeypatch):
    failure = "reconcile_assay_values_with_visual_report dropped requested compound IDs: PARP10 · IC50 (µM) / 22"

    def reconcile(**kwargs):
        raise ModelContractError(failure)
    visual_review(monkeypatch, reconcile=reconcile)
    warnings = []

    result = activity_parser._apply_visual_value_review("doc.pdf", [18], DRAFT, "text", warnings=warnings)

    assert result[ASSAY]["22"]["value"] == "2.7" and result[ASSAY]["22"]["confidence"] == "high"
    assert DRAFT[ASSAY]["22"]["value"] == "62.9"
    assert warnings == [{"scope": "assay_table_review", "pages": [18], "error_type": "contract_error", "error": failure}]


def test_a_review_that_keeps_every_value_ends_without_a_reconciliation(monkeypatch):
    asked = []
    visual_review(monkeypatch, vision=lambda *args, **kwargs: {"corrections": [{**REPLACEMENT, "action": "keep"}]},
                  reconcile=lambda **kwargs: asked.append(kwargs) or kwargs["assay_dicts"])

    assert activity_parser._apply_visual_value_review("doc.pdf", [18], DRAFT, "text") is DRAFT
    assert asked == []


def reconciling(monkeypatch):
    seen = {}

    def run(*, parser, **kwargs):
        seen["parse"] = parser
        return {}

    monkeypatch.setattr(llm_utils, "run_text_json_task", run)
    monkeypatch.setattr(llm_utils, "build_reconcile_assay_values_with_visual_report_prompt", lambda *args: "Reconcile")
    llm_utils.reconcile_assay_values_with_visual_report("text", DRAFT, {"corrections": [REPLACEMENT]})
    return seen["parse"]


def test_reconciliation_must_return_every_requested_entry(monkeypatch):
    parse = reconciling(monkeypatch)

    with pytest.raises(ModelContractError, match=r"missing requested assay keys: PARP10 · IC50 \(µM\)"):
        parse(json.dumps({}))
    with pytest.raises(ModelContractError, match=r"dropped requested compound IDs: PARP10 · IC50 \(µM\) / 22"):
        parse(json.dumps({ASSAY: {}}))
    with pytest.raises(ModelContractError, match="outside the request: EC50"):
        parse(json.dumps({ASSAY: {"22": ENTRY}, "EC50": {"22": ENTRY}}))
    assert parse(json.dumps({ASSAY: {"22": ENTRY}})) == {ASSAY: {"22": {**ENTRY, "endpoint": "", "target": "", "source_kind": ""}}}
