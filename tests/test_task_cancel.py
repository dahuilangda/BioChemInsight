import pytest
from fastapi import Request

from frontend.backend import main as backend
from frontend.backend.task_connection import credential_digest, http_request, issue_connection, issue_workbench_session
from frontend.backend.task_database import TaskDatabase
from frontend.backend.task_manager import TaskManager


@pytest.fixture
def manager(tmp_path, monkeypatch):
    token = http_request.set(None)
    monkeypatch.setattr(backend, "task_manager", TaskManager(TaskDatabase.initialize(tmp_path / "cancel.db")))
    yield backend.task_manager
    http_request.reset(token)


def visit(key=None, browser=None):
    headers = []
    if key:
        headers.append((b"authorization", f"Bearer {key}".encode()))
    if browser:
        headers.append((b"cookie", f"bci_workbench={browser}".encode()))
    http_request.set(Request({"type": "http", "headers": headers, "path": "/api/tasks", "method": "POST"}))


def add(manager, connection=None, browser_owner=None):
    task = manager.create("full_pipeline", metadata={"connection": credential_digest(connection) if connection else None,
                                                     "browser_owner": browser_owner})
    with manager.database.transaction() as db:
        manager.save(task, db, create=True)
    return task


def test_the_creating_agent_cancels_its_own_task(manager):
    key = issue_connection(manager)
    task = add(manager, key)
    visit(key=key)
    assert backend.cancel_task(task.id).status == "canceled"
    assert manager.get(task.id).status == "canceled"


def test_another_agent_cannot_even_see_it(manager):
    task = add(manager, issue_connection(manager))
    visit(key=issue_connection(manager))
    with pytest.raises(Exception) as error:
        backend.cancel_task(task.id)
    assert getattr(error.value, "status_code", None) == 404
    assert manager.get(task.id).status == "pending"


def test_a_browser_session_cannot_even_see_an_agent_task(manager):
    task = add(manager, issue_connection(manager))
    visit(browser=issue_workbench_session(manager))
    with pytest.raises(Exception) as error:
        backend.cancel_task(task.id)
    assert getattr(error.value, "status_code", None) == 404
    assert manager.get(task.id).status == "pending"


def test_a_browser_session_cancels_its_own_task(manager):
    browser = issue_workbench_session(manager)
    task = add(manager, browser_owner=credential_digest(browser))
    visit(browser=browser)
    assert backend.cancel_task(task.id).status == "canceled"


def test_canceling_a_finished_task_is_a_no_op(manager):
    key = issue_connection(manager)
    task = add(manager, key)
    manager.update(task.id, status="completed")
    visit(key=key)
    assert backend.cancel_task(task.id).status == "completed"


def test_the_agent_can_resubmit_the_same_pdf_after_canceling(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    manager = TaskManager(TaskDatabase.initialize(tmp_path / "resubmit.db"))
    monkeypatch.setattr(backend, "task_manager", manager)
    monkeypatch.setattr(backend, "_ensure_pdf_or_404", lambda pdf_id: SimpleNamespace(id=pdf_id, content_sha256="abc", stored_path="x.pdf", total_pages=1, filename="x.pdf"))
    monkeypatch.setattr(backend, "enqueue_task", lambda *args, **kwargs: None)
    monkeypatch.setattr(backend.task_mail, "register", lambda *args, **kwargs: None)
    monkeypatch.setattr(backend, "email_address", lambda value: value)
    key = issue_connection(manager)
    client = TestClient(backend.app)
    headers = {"Authorization": f"Bearer {key}"}
    body = {"pdf_id": "pdf-1", "notification_email": "user@example.com", "perception_provider": "agent"}

    first = client.post("/api/tasks/full-pipeline", json=body, headers=headers).json()
    assert first["status"] in {"pending", "running"}
    again = client.post("/api/tasks/full-pipeline", json=body, headers=headers).json()
    assert again["task_id"] == first["task_id"]

    canceled = client.post(f"/api/tasks/{first['task_id']}/cancel", headers=headers).json()
    assert canceled["status"] == "canceled"

    replacement = client.post("/api/tasks/full-pipeline", json={**body, "previous_task_id": first["task_id"]}, headers=headers).json()
    assert replacement["task_id"] != first["task_id"]
    assert replacement["status"] in {"pending", "running"}
    assert manager.get(first["task_id"]).status == "canceled"


def _pending_request(base, task_id):
    import json

    (base / "requests").mkdir(parents=True)
    (base / "requests" / "a1.png").write_bytes(b"page image")
    (base / "requests" / "a1.json").write_text(json.dumps(
        {"request_id": "a1", "task_name": "read_page", "task_id": task_id, "prompt": "read", "sheet": "a1.png"}))


def test_canceling_a_task_drops_its_pending_perception_requests(manager, tmp_path, monkeypatch):
    base = tmp_path / "perception"
    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(base))
    task = add(manager)
    _pending_request(base, task.id)

    visit(browser=issue_workbench_session(manager))
    assert backend.cancel_task(task.id).status == "canceled"
    assert list((base / "requests").iterdir()) == []


def test_deleting_a_task_releases_its_extraction_identity(manager):
    task = add(manager)
    manager.update(task.id, status="canceled")
    with manager.database.transaction() as db:
        db.execute("INSERT INTO extraction_identities VALUES (?, ?)", ("agent:sha", task.id))

    visit(browser=issue_workbench_session(manager))
    assert backend.delete_task(task.id).status == "deleted"
    with manager.database.transaction() as db:
        assert db.execute("SELECT count(*) FROM extraction_identities WHERE task_id = ?", (task.id,)).fetchone()[0] == 0
