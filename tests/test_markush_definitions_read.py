import fitz
import numpy as np

import pipeline
from utils import llm_utils


def _read_once(monkeypatch, tmp_path, answer):
    pdf = tmp_path / "doc.pdf"
    with fitz.open() as document:
        document.new_page()
        document.new_page()
        document.new_page()
        document.save(pdf)
    calls = []
    monkeypatch.setattr(pipeline, "DOCUMENT_AUTO_DETECT_CACHE_ENABLED", False)
    monkeypatch.setattr(pipeline, "_DEFINITIONS_READ", {})
    monkeypatch.setattr(pipeline, "_DEFINITIONS_READ_LOCKS", {})
    monkeypatch.setattr(pipeline, "_render_pdf_page_to_array", lambda doc, index, scale: np.zeros((4, 4, 3), "uint8"))
    monkeypatch.setattr(pipeline, "page_words", lambda page: [])
    monkeypatch.setattr(pipeline, "_markush_page_scope_features", lambda context, candidates: {"has_markush_evidence": True, "variables": ["R1"]})
    monkeypatch.setattr(pipeline, "_augment_merge_definitions", lambda context, existing, assignments: len(assignments))

    def read(path, *, known_variables, words, audit_path, metadata):
        calls.append(metadata["page"])
        return answer()
    monkeypatch.setattr(llm_utils, "read_markush_definitions_from_page", read)
    return calls, str(pdf), [{"page": 3, "text_assignments": []}], [{"page": 3, "structure_type": "markush"}]


def test_a_definitions_page_is_read_once_per_process(monkeypatch, tmp_path):
    calls, pdf, contexts, candidates = _read_once(monkeypatch, tmp_path, lambda: {"assignments": [{"variable_position": "R1", "substituent_text": "Me"}]})

    first = pipeline._augment_text_assignments_from_page_image([dict(contexts[0])], pdf, candidates)
    second = pipeline._augment_text_assignments_from_page_image([dict(contexts[0])], pdf, candidates)

    assert calls == [3] and first == second


def test_a_failed_definitions_read_is_asked_again(monkeypatch, tmp_path, capsys):
    state = {"fail": True}

    def answer():
        if state["fail"]:
            raise RuntimeError("model down")
        return {"assignments": [{"variable_position": "R1", "substituent_text": "Me"}]}
    calls, pdf, contexts, candidates = _read_once(monkeypatch, tmp_path, answer)

    assert pipeline._augment_text_assignments_from_page_image(contexts, pdf, candidates) == contexts
    state["fail"] = False
    assert pipeline._augment_text_assignments_from_page_image(contexts, pdf, candidates) == contexts
    assert calls == [3, 3]
    assert "R-definition vision read failed for page 3" in capsys.readouterr().out
