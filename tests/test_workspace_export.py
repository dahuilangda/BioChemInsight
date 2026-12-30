import json
import threading
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

from frontend.backend import main as backend
from frontend.backend.task_database import TaskDatabase
from frontend.backend.task_manager import TaskManager
from frontend.backend.task_connection import http_request


ROWS = "COMPOUND_ID,SMILES\n1,CCO\n2,CCN\n"


@pytest.fixture()
def pipeline_task(tmp_path, monkeypatch):
    task_root = tmp_path / "tasks"
    folder = task_root / "2026-12-01" / ("c" * 32)
    folder.mkdir(parents=True)
    (folder / "structures.csv").write_text(ROWS, encoding="utf-8")
    (folder / "assays.csv").write_text("COMPOUND_ID,IC50 (nM)\n1,5\n2,7\n", encoding="utf-8")
    pdf_storage = tmp_path / "pdfs"
    pdf_storage.mkdir()
    source = tmp_path / "doc.pdf"
    with fitz.open() as document:
        document.new_page()
        document.save(str(source))
    pdf_manager = backend.PDFManager(pdf_storage)
    document = pdf_manager.register(source, "doc.pdf")
    manager = TaskManager(TaskDatabase.initialize(tmp_path / "state.sqlite3"))
    task = manager.create("full_pipeline", pdf_id=document.id)
    task.id = "c" * 32
    task.status = "completed"
    task.pdf_id = document.id
    task.result_path = str(folder / "structures.csv")
    with manager.database.transaction() as db:
        manager.save(task, db, create=True)
    monkeypatch.setattr(backend, "task_manager", manager)
    monkeypatch.setattr(backend, "TASK_OUTPUT_ROOT", task_root)
    monkeypatch.setattr(backend, "PDF_STORAGE", pdf_storage)
    monkeypatch.setattr(backend, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(backend, "pdf_manager", pdf_manager)
    monkeypatch.setattr(backend, "_task_output_dir", lambda current: Path(current.result_path).parent)
    token = http_request.set(None)
    yield TestClient(backend.app), task.id
    http_request.reset(token)


def test_the_review_reads_never_block_on_the_export_lock(pipeline_task):
    client, task_id = pipeline_task

    structures = client.get(f"/api/tasks/{task_id}/structures")
    assays = client.get(f"/api/tasks/{task_id}/assays")

    assert structures.status_code == 200 and [row["COMPOUND_ID"] for row in structures.json()["records"]] == ["1", "2"]
    assert assays.status_code == 200 and len(assays.json()["records"]) == 2


def test_exporting_a_full_pipeline_workspace_finishes(pipeline_task):
    client, task_id = pipeline_task
    outcome = {}

    def export():
        try:
            outcome["status"] = client.post(f"/api/tasks/{task_id}/workspace", json={}).status_code
        except Exception as exc:
            outcome["error"] = repr(exc)

    worker = threading.Thread(target=export, daemon=True)
    worker.start()
    worker.join(timeout=60)

    assert not worker.is_alive(), "workspace export blocked on the review lock it holds"
    assert outcome == {"status": 200}
