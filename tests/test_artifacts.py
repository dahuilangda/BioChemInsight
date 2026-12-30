import json
import base64
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from frontend.backend import main as backend
from frontend.backend.task_database import TaskDatabase
from frontend.backend.task_manager import TaskManager


@pytest.fixture()
def client(tmp_path, monkeypatch):
    task_root = tmp_path / "tasks"
    pdf_storage = tmp_path / "pdfs"
    task_root.mkdir()
    (pdf_storage / ("a" * 32) / "manual_regions" / "evidence").mkdir(parents=True)
    (pdf_storage / ("a" * 32) / "source.pdf").write_bytes(b"private document")
    (pdf_storage / ("a" * 32) / "manual_regions" / "evidence" / "segment.png").write_bytes(b"\x89PNG segment")
    (pdf_storage / ("a" * 32) / "manual_regions" / "evidence" / "box.json").write_text("{}", encoding="utf-8")
    (task_root / ("b" * 32)).mkdir()
    (task_root / ("b" * 32) / "highlight_1_0.png").write_bytes(b"\x89PNG page")
    monkeypatch.setattr(backend, "TASK_OUTPUT_ROOT", task_root)
    monkeypatch.setattr(backend, "PDF_STORAGE", pdf_storage)
    monkeypatch.setattr(backend, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(backend, "task_manager", TaskManager(TaskDatabase.initialize(tmp_path / "state.sqlite3")))
    task = backend.task_manager.create("structure_extraction")
    task.id = "b" * 32
    task.status = "completed"
    task.result_path = str(task_root / ("b" * 32) / "structures.csv")
    with backend.task_manager.database.transaction() as db:
        backend.task_manager.save(task, db, create=True)
    http_token = backend.http_request.set(None)
    yield TestClient(backend.app), task_root, pdf_storage
    backend.http_request.reset(http_token)


def _get(client, path):
    return client.get("/api/artifacts", params={"path": str(path)})


def test_a_task_artifact_is_served(client):
    response, task_root, _ = client

    served = _get(response, task_root / ("b" * 32) / "highlight_1_0.png")

    assert served.status_code == 200
    assert base64.b64decode(served.json()["content"]) == b"\x89PNG page"
    assert served.json()["mime_type"] == "image/png"


def test_manual_region_evidence_is_served(client):
    response, _, pdf_storage = client

    served = _get(response, pdf_storage / ("a" * 32) / "manual_regions" / "evidence" / "box.json")

    assert served.status_code == 200 and base64.b64decode(served.json()["content"]) == b"{}"


@pytest.mark.parametrize("relative", [
    "state/tasks.sqlite3",
    "pdfs/" + "a" * 32 + "/source.pdf",
    "pdfs/" + "a" * 32 + "/metadata.json",
    "state/backups/tasks-20260101.sqlite3",
    "annotations/all.jsonl",
])
def test_everything_outside_task_outputs_and_region_evidence_is_refused(client, tmp_path, relative):
    response, _, _ = client
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"secret")

    refused = _get(response, target)

    assert refused.status_code == 403 and "secret" not in refused.text


def test_a_missing_artifact_is_not_found_and_a_traversal_is_refused(client, tmp_path):
    response, task_root, _ = client
    outside = tmp_path.parent / "bci-outside-artifact.txt"
    outside.write_text("outside")
    try:
        assert _get(response, task_root / "missing.png").status_code == 404
        assert _get(response, Path(task_root / ".." / "state" / "tasks.sqlite3")).status_code == 403
    finally:
        outside.unlink()


def test_an_oversized_artifact_is_refused(client, monkeypatch):
    response, task_root, _ = client
    monkeypatch.setattr(backend, "_ARTIFACT_MAX_BYTES", 8)

    assert _get(response, task_root / ("b" * 32) / "highlight_1_0.png").status_code == 413


@pytest.mark.parametrize("identifier", ["../../etc", "a/b", "..", "x\\y", "pdf%2f..%2f", "a" * 129, "pdf id"])
def test_identifiers_that_could_build_a_path_are_refused(client, identifier):
    response, _, _ = client

    for route in (f"/api/pdfs/{identifier}/file", f"/api/tasks/{identifier}/structures"):
        refused = response.get(route)
        assert refused.status_code in {400, 403, 404}, (route, refused.status_code)


def test_the_structures_response_leaves_out_the_relationship_plans(client, tmp_path):
    response, task_root, _ = client
    folder = task_root / ("b" * 32)
    (folder / "markush_relationships.json").write_text(json.dumps([{"structure_candidates": [{"molblock": "x" * 1000}] * 50}]), encoding="utf-8")
    backend.task_manager.update("b" * 32, data=[{"COMPOUND_ID": "1", "SMILES": "CCO", "PAGE_NUM": 1}])

    boxes = patch.object(backend, "_complete_measurement_boxes", lambda task, records: None)
    boxes.start()
    try:
        served = response.get(f"/api/tasks/{'b' * 32}/structures")
    finally:
        boxes.stop()

    assert served.status_code == 200
    assert "markush_relationships" not in served.json()
    assert [row["COMPOUND_ID"] for row in served.json()["records"]] == ["1"]
