import json

import pytest

from utils import measurement_evidence

from utils.measurement_evidence import (
    observation_values,
    parse_measurement_table,
    parse_page_evidence,
    structure_result_fields,
)
from utils.sar_harness import attach_result_tables


@pytest.mark.parametrize("endpoint", ["0.71", "6.15 ± 0.03", "1H NMR chemical shift", "µM", "S.E.M."])
def test_invalid_endpoint_never_creates_a_measurement_column(endpoint):
    table = {
        "columns": [{"endpoint": endpoint, "header_evidence": endpoint, "source_kind": "experimental"}],
        "rows": [],
    }
    with pytest.raises(ValueError, match="Invalid scientific result endpoint"):
        parse_measurement_table(json.dumps({"tables": [table], "gaps": []}))


def test_result_page_with_unreadable_header_remains_selected():
    decision = {
        "decision": "results",
        "confidence": "high",
        "protocol": False,
        "protocol_evidence": "",
        "evidence": "Continuation with result rows",
        "endpoints": [],
        "gap": "Original headings missing",
    }
    assert parse_page_evidence(json.dumps(decision))["has_result_records"]


def test_structure_results_read_table_by_page_and_preserve_distinct_endpoints(monkeypatch):
    rows = [
        {"COMPOUND_ID": "C1", "SMILES": "CCO"},
        {"COMPOUND_ID": "C2", "SMILES": "[1*]C", "STRUCTURE_TYPE": "fragment"},
    ]
    page_entities = [
        {"page_num": 1, "compounds": [{"evidence_kind": "text_name"}]},
        {"page_num": 2, "compounds": [{"evidence_kind": "result_row"}]},
    ]
    table = {
        "columns": [
            {"endpoint": "IC₅₀", "target": target, "unit": "µM",
             "header_evidence": f"{target} IC₅₀ (µM)", "source_kind": "experimental"}
            for target in ("Target A", "Target B")
        ],
        "rows": [],
    }
    columns = parse_measurement_table(json.dumps({"tables": [table], "gaps": []}))["tables"][0]["columns"]

    def read_measurement_page(pdf, page, *, audit_path=None):
        assert page == 2
        return {
            "gaps": [],
            "records": [
                {"compound_id": subject, "page": page, "table_index": 0, "observations": [
                    {**column, "subject_id": subject, "page": page, "table_index": 0, "value": value}
                    for column, value in zip(columns, values)
                ]}
                for subject, values in (("C1", ("0.71", "12.0")), ("C2", ("1.1", "4.2")))
            ],
        }

    monkeypatch.setattr("utils.measurement_evidence.read_reviewed_measurement_page", read_measurement_page)
    assert attach_result_tables(rows, "source.pdf", page_entities) == ([2], [])
    assert observation_values(rows[0]) == {"Target A · IC50 (µM)": "0.71", "Target B · IC50 (µM)": "12.0"}
    assert observation_values(rows[1]) == {}
    assert rows[2]["RESULT_ONLY"] == "true"
    assert observation_values(rows[2])["Target A · IC50 (µM)"] == "1.1"


def test_legacy_result_fields_filter_flattened_and_embedded_columns():
    records = {
        "COMPOUND_ID": "C1",
        "0.71": "0.71",
        "1H NMR chemical shift__source_kind": "experimental",
        "Target A · IC50 (µM)": "0.71",
        "BIOACTIVITY_OBSERVATIONS": json.dumps([
            {"column": "0.71", "endpoint": "0.71"},
            {"column": "Target A · IC50 (µM)", "endpoint": "IC50"},
        ]),
    }
    visible = structure_result_fields(records)
    assert "0.71" not in visible
    assert "1H NMR chemical shift__source_kind" not in visible
    assert visible["Target A · IC50 (µM)"] == "0.71"
    assert len(json.loads(visible["BIOACTIVITY_OBSERVATIONS"])) == 1
    assert "0.71" in records


def test_partial_result_page_reports_only_missing_printed_subjects():
    import json

    from utils.sar_harness import assess_sar, plan_recovery

    records = [{
        'COMPOUND_ID': 'Canonical A',
        'BIOACTIVITY_OBSERVATIONS': json.dumps([
            {'page': 5, 'value': '8', 'subject_id': 'A'},
        ]),
        'RESULT_ONLY': True,
    }]
    inventory = [{
        'page_num': 5,
        'compounds': [
            {'evidence_kind': kind, 'label_in_page': label, 'result_value_evidence': evidence}
            for kind, label, evidence in [
                ('result_row', 'A', '8'), ('template_member', 'B', '10'), ('result_row', 'Control', ''),
            ]
        ],
    }]
    report = assess_sar(records, page_entities=inventory, result_pages=[5])
    gaps = [gap for gap in report['gaps'] if gap['field'] == 'result_records']
    assert [gap['expected_subject'] for gap in gaps] == ['B']
    assert any(action['operation'] == 'read_result_table' and action['page'] == 5 for action in plan_recovery(report))


def test_measurement_page_review_uses_source_purpose():
    review = parse_page_evidence(json.dumps({
        "decision": "no_results", "confidence": "high", "endpoints": [], "gap": "",
        "protocol": False, "protocol_evidence": "",
        "evidence": "The page reports analytical characterization to establish molecular identity.",
    }))
    assert review["has_result_records"] is False
    assert review["endpoints"] == []


def test_unresolved_review_preserves_unknown_result_presence():
    review = parse_page_evidence(json.dumps({
        "decision": "unresolved", "confidence": "low", "endpoints": [], "evidence": "",
        "protocol": False, "protocol_evidence": "",
        "gap": "Source lacks the heading needed to determine the purpose of the table.",
    }))
    assert review["has_result_records"] is None
    assert review["gap"]


def test_measurement_page_review_requires_source_evidence():
    payload = {"decision": "no_results", "confidence": "high", "endpoints": [], "gap": "", "evidence": "",
               "protocol": False, "protocol_evidence": ""}
    with pytest.raises(ValueError, match="negative review requires evidence"):
        parse_page_evidence(json.dumps(payload))


@pytest.fixture
def source_pdf(tmp_path):
    import fitz

    path = tmp_path / "source.pdf"
    with fitz.open() as document:
        for _ in range(3):
            document.new_page()
        document.save(path)
    return path


def _read_page(image, task, *, metadata, **kwargs):
    return {"has_result_records": False, "confidence": "high", "endpoints": [], "evidence": ""}


@pytest.mark.parametrize("provider", ["agent", "deployment"])
def test_retry_reuses_reviewed_pages(monkeypatch, source_pdf, tmp_path, provider):
    from utils.model_harness import ModelOutputLimitError

    monkeypatch.setenv("PERCEPTION_PROVIDER", provider)
    checkpoint_dir = tmp_path / "reviews"

    def fail(image, task, *, metadata, **kwargs):
        if metadata["page"] == 2:
            raise ModelOutputLimitError("Truncated answer")
        return _read_page(image, task, metadata=metadata)

    monkeypatch.setattr(measurement_evidence, "read_evidence", fail)
    with pytest.raises(measurement_evidence.MeasurementDiscoveryIncompleteError) as failure:
        measurement_evidence.discover_pdf_measurements(
            source_pdf, [1, 2, 3], checkpoint_dir=checkpoint_dir,
        )
    assert failure.value.failures == {2: "output_limit"}

    def review(image, task, *, metadata, **kwargs):
        assert metadata["page"] == 2
        return _read_page(image, task, metadata=metadata)

    monkeypatch.setattr(measurement_evidence, "read_evidence", review)
    _, _, decisions, _ = measurement_evidence.discover_pdf_measurements(
        source_pdf, [1, 2, 3], checkpoint_dir=checkpoint_dir,
    )
    assert list(decisions) == [1, 2, 3]
