import pytest

from utils import compound_linking
from utils.subject_identity import SUBJECT


def _records():
    structures = [{"RECORD_ID": "s1", "COMPOUND_ID": "4", "SUBJECT_ID": "a", "PAGE_NUM": "43"},
                  {"RECORD_ID": "s2", "COMPOUND_ID": "B-21", "SUBJECT_ID": "b", "PAGE_NUM": "44"},
                  {"RECORD_ID": "s3", "COMPOUND_ID": "B-9", "SUBJECT_ID": "c", "PAGE_NUM": "45"}]
    assays = [{"COMPOUND_ID": "Example four", "SUBJECT_ID": "x", "EC50 (nM)": "c", "EC50 (nM)__source_page": "97"},
              {"COMPOUND_ID": "8", "SUBJECT_ID": "y", "EC50 (nM)": "d", "EC50 (nM)__source_page": "97", "EC50 (nM)__structure_id_supported": "false"}]
    return structures, assays


def test_unlinked_compounds_are_reported_on_both_sides():
    structures, assays = _records()
    structures[0]["COMPOUND_ID"] = "Example four"

    loose, bare = compound_linking.unlinked_compounds(structures, assays)

    assert [row["COMPOUND_ID"] for row in loose] == ["8"]
    assert [row["COMPOUND_ID"] for row in bare] == ["B-21", "B-9"]


def test_matching_applies_the_harness_decision_and_rebinds(monkeypatch, tmp_path):
    from utils import llm_utils

    structures, assays = _records()
    seen = {}

    def verify(content, allowlist, payload, **kwargs):
        seen.update(content=content, allowlist=allowlist, payload=payload)
        return {
            "B-21": {"values": {"EC50 (nM)": "c"}, "assay_match": {"printed_compound_id": "Example four", "structure_id_supported": True}},
            "8": {"values": {"EC50 (nM)": "d"}, "assay_match": {"printed_compound_id": "8", "structure_id_supported": False}},
        }

    monkeypatch.setattr(llm_utils, "verify_compound_id_assignments", verify)
    (tmp_path / "assay_page_contents.json").write_text('{"97": "Table 1 Example four EC50 c", "43": "structure 4", "44": "B-21", "45": "B-9"}')

    summary = compound_linking.match_unlinked_compounds("doc.pdf", tmp_path, structures, assays, "en")

    assert seen["allowlist"] == ["4", "B-21", "B-9"]
    assert set(seen["payload"]) == {"Example four", "8"} and seen["payload"]["Example four"]["values"] == {"EC50 (nM)": "c"}
    assert "[PDF page 97]" in seen["content"] and "[PDF page 45]" in seen["content"]
    assert summary == {"matched": ["B-21"], "unmatched": ["8"], "structures_without_assay": ["4", "B-9"]}
    assert assays[0]["COMPOUND_ID"] == "B-21" and assays[0][SUBJECT] == structures[1][SUBJECT]
    assert assays[1]["COMPOUND_ID"] == "8" and assays[1]["EC50 (nM)__structure_id_supported"] == "false"


def test_nothing_to_match_skips_the_model(monkeypatch, tmp_path):
    from utils import llm_utils

    structures, assays = _records()
    assays[0]["COMPOUND_ID"] = "4"
    assays[1]["COMPOUND_ID"] = "B-21"
    monkeypatch.setattr(llm_utils, "verify_compound_id_assignments", lambda *args, **kwargs: pytest.fail("no model call without unlinked assays"))

    summary = compound_linking.match_unlinked_compounds("doc.pdf", tmp_path, structures, assays, "en")

    assert summary == {"matched": [], "unmatched": [], "structures_without_assay": ["B-9"]}
    assert [row[SUBJECT] for row in assays] == [structures[0][SUBJECT], structures[1][SUBJECT]]


def test_missing_page_text_is_read_from_the_document(monkeypatch, tmp_path):
    import pipeline
    from utils import llm_utils

    structures, assays = _records()
    seen = {}
    monkeypatch.setattr(llm_utils, "verify_compound_id_assignments", lambda content, *args, **kwargs: seen.setdefault("content", content) and {})
    monkeypatch.setattr(pipeline, "load_assay_name_sources", lambda pdf, pages, output_dir, lang, **kwargs: {page: f"page {page}" for page in pages})

    compound_linking.match_unlinked_compounds("doc.pdf", tmp_path, structures, assays, "en")

    assert "page 97" in seen["content"] and "page 45" in seen["content"]


def test_the_review_endpoint_persists_the_match(tmp_path, monkeypatch):
    import csv
    from frontend.backend import main
    from utils import llm_utils

    path = tmp_path / "structures.csv"
    path.write_text("COMPOUND_ID,SUBJECT_ID\n4,s1\n")
    with (tmp_path / "assays.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["COMPOUND_ID", "SUBJECT_ID", "EC50 (nM)", "EC50 (nM)__source_page"])
        writer.writeheader()
        writer.writerow({"COMPOUND_ID": "Example four", "SUBJECT_ID": "x", "EC50 (nM)": "c", "EC50 (nM)__source_page": "97"})
    (tmp_path / "assay_page_contents.json").write_text('{"97": "Example four (compound 4) EC50 c"}')
    task = main.Task(id="match", type="full_pipeline", status="completed", result_path=str(path), pdf_id="pdf", data=[], params={}, metadata={})
    monkeypatch.setattr(main, "_require_editable_task", lambda task_id: task)
    monkeypatch.setattr(main, "_ensure_pdf_or_404", lambda pdf_id: type("Pdf", (), {"stored_path": "doc.pdf"})())
    monkeypatch.setattr(llm_utils, "verify_compound_id_assignments", lambda content, allowlist, payload, **kwargs: {
        "4": {"values": payload["Example four"]["values"], "assay_match": {"printed_compound_id": "Example four", "structure_id_supported": True}}})

    response = main.match_task_compounds(task.id)

    assert response.pending is False and response.matched == ["4"] and response.unmatched == []
    rows = main._load_csv_records(tmp_path / "assays.csv", tmp_path)
    assert [(row["COMPOUND_ID"], row["SUBJECT_ID"]) for row in rows] == [("4", "s1")]


def test_the_review_endpoint_reports_unreadable_pages(tmp_path, monkeypatch):
    import pipeline
    from fastapi import HTTPException
    from frontend.backend import main

    path = tmp_path / "structures.csv"
    path.write_text("COMPOUND_ID,SUBJECT_ID\n4,s1\n")
    (tmp_path / "assays.csv").write_text("COMPOUND_ID,SUBJECT_ID,EC50 (nM),EC50 (nM)__source_page\nExample four,x,c,97\n")
    task = main.Task(id="match", type="full_pipeline", status="completed", result_path=str(path), pdf_id="pdf", data=[], params={}, metadata={})
    monkeypatch.setattr(main, "_require_editable_task", lambda task_id: task)
    monkeypatch.setattr(main, "_ensure_pdf_or_404", lambda pdf_id: type("Pdf", (), {"stored_path": "doc.pdf"})())

    def unreadable(*args, **kwargs):
        raise main.AssayOCRPageError("PaddleOCR could not read pages [97]", failed_pages={97: "ConnectionError"})

    monkeypatch.setattr(pipeline, "load_assay_name_sources", unreadable)

    with pytest.raises(HTTPException) as caught:
        main.match_task_compounds(task.id)

    assert caught.value.status_code == 502 and caught.value.detail == "Page OCR failed for pages [97]"
