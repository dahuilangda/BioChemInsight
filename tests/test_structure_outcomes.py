import fitz
import pandas as pd
import pytest

import pipeline
import structure_parser


@pytest.fixture()
def no_detections(tmp_path, monkeypatch):
    monkeypatch.setattr(structure_parser, "extract_structures_from_pdf", lambda *args, **kwargs: ([], []))
    monkeypatch.setattr(structure_parser, "read_structure_page_warnings", lambda output: [])
    monkeypatch.setattr(pipeline, "detect_sequence_pages", lambda *args, **kwargs: [])
    monkeypatch.setattr(pipeline, "load_auto_detect_page_markdowns", lambda *args, **kwargs: {})
    monkeypatch.setattr(pipeline, "resolve_compound_id_alias_with_llm", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "synthesize_series_members_stage", lambda *args, **kwargs: (None, {"series": []}))
    monkeypatch.setattr(pipeline, "plan_markush_relationships_for_group", lambda *args, **kwargs: {})
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    return pdf, tmp_path / "out"


def test_pages_without_any_structure_finish_cleanly(no_detections):
    pdf, output = no_detections

    result = pipeline.extract_structures(str(pdf), [3], str(output), sequence_pages=())

    assert result is None
    assert not (output / "structures.csv").exists()


def test_pages_whose_structures_are_all_rejected_keep_their_filtered_rows(no_detections, monkeypatch):
    pdf, output = no_detections
    rejected = {"COMPOUND_ID": "1", "PAGE_NUM": 3, "SMILES": "", "STRUCTURE_TYPE": "fragment",
                "FILTERED_OUT": True, "MOLNEXTR_RAW_MOLBLOCK": "raw"}
    monkeypatch.setattr(structure_parser, "extract_structures_from_pdf", lambda *args, **kwargs: ([], [rejected]))

    result = pipeline.extract_structures(str(pdf), [3], str(output), sequence_pages=())

    assert result is None
    filtered = pd.read_csv(output / "filtered_structures.csv", dtype=str, keep_default_na=False)
    assert filtered["COMPOUND_ID"].tolist() == ["1"] and "MOLNEXTR_RAW_MOLBLOCK" not in filtered.columns
