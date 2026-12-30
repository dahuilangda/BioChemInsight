"""A page whose review was refused or timed out is read once more; a capacity
failure is not."""
import fitz
import pytest

from utils import measurement_evidence, perception_provider
from utils.model_harness import ModelCapacityError


@pytest.fixture
def document(tmp_path):
    path = str(tmp_path / "source.pdf")
    with fitz.open() as doc:
        for index in range(3):
            doc.new_page().insert_text((50, 50), f"Page {index + 1}")
        doc.save(path)
    return path


@pytest.fixture
def model(monkeypatch):
    import constants
    monkeypatch.setattr(constants, "VISION_MODEL_CONCURRENCY", 3)
    monkeypatch.setattr(perception_provider, "resampling_enabled", lambda: True)


def _reading(page):
    return {"has_result_records": page == 3, "confidence": "high", "endpoints": [], "evidence": "read"}


def test_a_refused_page_is_not_read_a_second_time(model, document, monkeypatch):
    calls = []

    def read(image, task, *, metadata, **kwargs):
        page = metadata["page"]
        calls.append(page)
        if page == 2:
            raise ValueError("Measurement page review returned no JSON object")
        return _reading(page)

    monkeypatch.setattr(measurement_evidence, "read_evidence", read)
    with pytest.raises(measurement_evidence.MeasurementDiscoveryIncompleteError) as incomplete:
        measurement_evidence.discover_pdf_measurements(document, [1, 2, 3])
    assert incomplete.value.failures == {2: "contract_error"}
    assert calls.count(2) == 1 and sorted(set(calls)) == [1, 2, 3]


def test_a_timed_out_page_is_read_again_once(model, document, monkeypatch):
    calls = []

    def read(image, task, *, metadata, **kwargs):
        page = metadata["page"]
        calls.append(page)
        if page == 3 and calls.count(page) == 1:
            raise TimeoutError("transport")
        return _reading(page)

    monkeypatch.setattr(measurement_evidence, "read_evidence", read)
    pages, _, decisions, _ = measurement_evidence.discover_pdf_measurements(document, [1, 2, 3])
    assert pages == [3]
    assert sorted(decisions) == [1, 2, 3]
    assert sorted(calls) == [1, 2, 3, 3]



def test_detected_names_come_from_the_discovery_checkpoints(tmp_path, monkeypatch):
    import json
    import pipeline

    pdf = str(tmp_path / "source.pdf")
    with fitz.open() as doc:
        doc.new_page().insert_text((50, 50), "Page 1")
        doc.save(pdf)
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    (checkpoints / "1.json").write_text(json.dumps({"decision": {
        "has_assay_data": True, "has_protocol": False, "protocol_evidence": "", "confidence": "high",
        "assay_names": ["IC50"], "reason": "read", "endpoint_descriptors": [], "gap": "", "status": "reviewed"},
        "text": ""}))
    monkeypatch.setattr(pipeline, "assay_discovery_checkpoint_dir", lambda pdf_file, assay_names=None: checkpoints)
    monkeypatch.setattr(perception_provider, "resampling_enabled", lambda: True)
    monkeypatch.setattr(measurement_evidence, "read_evidence",
                        lambda *args, **kwargs: pytest.fail("a checkpointed page was read again"))
    assert pipeline.auto_detect_assay_names(pdf, assay_pages=[1]) == ["IC50"]
