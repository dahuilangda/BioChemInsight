import pytest

import pipeline


def _cached_detection(monkeypatch, tmp_path, discover):
    (tmp_path / "doc.pdf").write_bytes(b"pdf")
    monkeypatch.setattr(pipeline, "DOCUMENT_AUTO_DETECT_CACHE_ENABLED", True)
    monkeypatch.setattr(pipeline, "DOCUMENT_AUTO_DETECT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(pipeline, "get_total_pages", lambda pdf_file: 3)
    calls = []

    def contact_sheets(pdf_file, page_numbers, **kwargs):
        calls.append((list(page_numbers), kwargs.get("sequence_scope")))
        return discover(list(page_numbers))
    monkeypatch.setattr(pipeline, "detect_structure_pages_with_vision_contact_sheets", contact_sheets)
    return tmp_path / "doc.pdf", calls


def _found(pages):
    return [pages[1]], {page: {"has_sequence": page == pages[1]} for page in pages}


def test_sequence_pages_are_detected_once_per_document(tmp_path, monkeypatch):
    pdf, calls = _cached_detection(monkeypatch, tmp_path, _found)

    assert pipeline.detect_sequence_pages_cached(str(pdf)) == [2]
    assert pipeline.detect_sequence_pages_cached(str(pdf), audit_path="calls.jsonl") == [2]
    assert calls == [([1, 2, 3], True)]


def test_a_disabled_cache_asks_again(tmp_path, monkeypatch):
    pdf, calls = _cached_detection(monkeypatch, tmp_path, _found)
    monkeypatch.setattr(pipeline, "DOCUMENT_AUTO_DETECT_CACHE_ENABLED", False)

    assert pipeline.detect_sequence_pages_cached(str(pdf)) == [2]
    assert pipeline.detect_sequence_pages_cached(str(pdf)) == [2]
    assert len(calls) == 2


def test_sequence_pages_keep_their_own_cache_entry(tmp_path, monkeypatch):
    pdf, calls = _cached_detection(monkeypatch, tmp_path, _found)
    structure_calls = []
    monkeypatch.setattr(pipeline, "auto_detect_structure_pages", lambda *args, **kwargs: (structure_calls.append(1), ([3], []))[1])

    pipeline.detect_sequence_pages_cached(str(pdf))
    assert pipeline.auto_detect_structure_pages_cached(str(pdf)) == ([3], [])
    assert calls == [([1, 2, 3], True)] and structure_calls == [1]
    assert pipeline._get_document_auto_detect_cache_path(str(pdf), stage="sequence") != pipeline._get_document_auto_detect_cache_path(str(pdf), stage="structure")


def test_a_canceled_detection_leaves_no_cache_entry(tmp_path, monkeypatch):
    pdf, calls = _cached_detection(monkeypatch, tmp_path, _found)

    def cancel():
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        pipeline.detect_sequence_pages_cached(str(pdf), check_cancel=cancel)
    assert calls == [] and list(tmp_path.glob("*.json")) == []


def _sheet_detection(monkeypatch, tmp_path, answer):
    from utils import perception_provider

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.setattr(pipeline, "DOCUMENT_AUTO_DETECT_CACHE_ENABLED", True)
    monkeypatch.setattr(pipeline, "DOCUMENT_AUTO_DETECT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(perception_provider, "provider", lambda: "agent")
    monkeypatch.setattr(perception_provider, "sheet_layout", lambda batch, columns: (3, 2))
    monkeypatch.setattr(pipeline, "get_total_pages", lambda pdf_file: 6)
    monkeypatch.setattr(pipeline, "_build_structure_page_contact_sheet", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "_build_sequence_page_detection_prompt", lambda pdf_file, pages: "prompt")
    monkeypatch.setattr(pipeline, "_run_in_rounds", lambda step, items: [step(item) for item in items])
    asked = []

    def decide(task_name, contact_sheet, prompt, batch_pages, **kwargs):
        asked.append(list(batch_pages))
        return answer(list(batch_pages))
    monkeypatch.setattr(pipeline, "_ask_page_decisions", decide)
    return pdf, asked


def test_a_paused_detection_asks_only_for_the_pages_left(tmp_path, monkeypatch):
    from utils.perception_provider import PerceptionPromptNeeded

    paused = {"now": True}

    def answer(pages):
        if paused["now"] and pages[0] > 3:
            raise PerceptionPromptNeeded("awaiting", {"request_id": "r"})
        return [pages[0]], {page: {"has_structure": page == pages[0], "confidence": "high"} for page in pages}
    pdf, asked = _sheet_detection(monkeypatch, tmp_path, answer)

    with pytest.raises(PerceptionPromptNeeded):
        pipeline.detect_sequence_pages(str(pdf))
    paused["now"] = False
    assert pipeline.detect_sequence_pages(str(pdf)) == [1, 4]
    assert asked == [[1, 2, 3], [4, 5, 6], [4, 5, 6]]
    saved = sorted(path.name for path in (tmp_path / "cache").glob("*.pages/*.json"))
    assert saved == ["1.json", "2.json", "3.json", "4.json", "5.json", "6.json"]


def test_an_unreviewed_page_is_asked_again_on_resume(tmp_path, monkeypatch):
    from utils.model_harness import PerceptionAnswerLimitError

    state = {"limited": True}

    def answer(pages):
        if state["limited"]:
            raise PerceptionAnswerLimitError("answer limit")
        return [pages[0]], {page: {"has_structure": page == pages[0], "confidence": "high"} for page in pages}
    pdf, asked = _sheet_detection(monkeypatch, tmp_path, answer)
    monkeypatch.setattr(pipeline, "STRUCTURE_AUTO_DETECT_VISION_REVIEW_THUMB_WIDTH", 400)
    monkeypatch.setattr(pipeline, "_build_structure_page_review_prompt", lambda pages: "prompt")

    assert pipeline.review_structure_pages_with_vision_contact_sheets(str(pdf), [1, 2, 3], checkpoint_dir=tmp_path / "review") == ([], {1: {"status": "unreviewed", "reason": "answer limit"}, 2: {"status": "unreviewed", "reason": "answer limit"}, 3: {"status": "unreviewed", "reason": "answer limit"}})
    state["limited"] = False
    assert pipeline.review_structure_pages_with_vision_contact_sheets(str(pdf), [1, 2, 3], checkpoint_dir=tmp_path / "review") == ([1], {1: {"has_structure": True, "confidence": "high"}, 2: {"has_structure": False, "confidence": "high"}, 3: {"has_structure": False, "confidence": "high"}})
    assert asked == [[1, 2, 3], [1, 2, 3]]
