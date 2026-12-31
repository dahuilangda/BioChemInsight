import pytest
from fastapi import Request

from frontend.backend import main as backend
from frontend.backend import work_queue
from frontend.backend.task_connection import credential_digest, http_request, issue_workbench_session
from frontend.backend.task_database import TaskDatabase
from frontend.backend.task_manager import TaskManager


@pytest.fixture
def manager(tmp_path, monkeypatch):
    token = http_request.set(None)
    monkeypatch.setattr(backend, "task_manager", TaskManager(TaskDatabase.initialize(tmp_path / "resume.db")))
    monkeypatch.setattr(backend, "_work_partition", lambda task: "pdf:doc")
    monkeypatch.setattr(work_queue, "task_database", lambda: backend.task_manager.database)
    monkeypatch.setattr(backend, "get_queue_positions", lambda **kwargs: {})
    yield backend.task_manager
    http_request.reset(token)


def visit(browser=None, key=None):
    headers = []
    if key:
        headers.append((b"authorization", f"Bearer {key}".encode()))
    if browser:
        headers.append((b"cookie", f"bci_workbench={browser}".encode()))
    http_request.set(Request({"type": "http", "headers": headers, "path": "/api/tasks", "method": "POST"}))


def add(manager, *, status="failed", browser_owner=None, connection=None, params=None):
    task = manager.create("full_pipeline", pdf_id="pdf", metadata={
        "browser_owner": credential_digest(browser_owner) if browser_owner else None, "connection": connection,
    }, params={"perception_provider": "agent" if connection else "deployment", **(params or {})})
    task.status, task.progress, task.error = status, 0.6, "Extracting structures failed"
    with manager.database.transaction() as db:
        manager.save(task, db, create=True)
    return task


def test_the_owning_browser_resumes_a_failed_job_in_place(manager):
    owner = issue_workbench_session(manager)
    task = add(manager, browser_owner=owner, params={"measurement_review_failures": [97], "retry_of": "older"})
    visit(browser=owner)

    response = backend.resume_task(task.id)

    resumed = manager.get(task.id)
    assert response.task_id == task.id and response.status == "pending"
    assert resumed.progress == 0.0 and resumed.error is None
    assert "measurement_review_failures" not in resumed.params and "retry_of" not in resumed.params
    job = work_queue.get_job(task.id)
    assert job["task_name"] == "full_pipeline" and job["kwargs"] == {
        "pdf_id": "pdf", "structure_filter_strictness": "strict", "lang": backend.DEFAULT_OCR_LANG, "assay_names": []}


def test_a_canceled_job_resumes_the_same_way(manager):
    owner = issue_workbench_session(manager)
    task = add(manager, status="canceled", browser_owner=owner)
    visit(browser=owner)

    assert backend.resume_task(task.id).status == "pending"


@pytest.mark.parametrize("status", ["pending", "running", "completed"])
def test_active_and_finished_jobs_are_returned_untouched(manager, status):
    owner = issue_workbench_session(manager)
    task = add(manager, status=status, browser_owner=owner)
    visit(browser=owner)

    assert backend.resume_task(task.id).status == status
    assert work_queue.get_job(task.id) is None


def test_another_browser_cannot_resume_someone_elses_job(manager):
    task = add(manager, browser_owner=issue_workbench_session(manager))
    visit(browser=issue_workbench_session(manager))

    with pytest.raises(Exception) as error:
        backend.resume_task(task.id)
    assert getattr(error.value, "status_code", None) == 404
    assert manager.get(task.id).status == "failed" and work_queue.get_job(task.id) is None


def test_agent_jobs_still_need_their_private_connection(manager):
    task = add(manager, params={"perception_provider": "agent"})
    visit()

    with pytest.raises(Exception) as error:
        backend.resume_task(task.id)
    assert getattr(error.value, "status_code", None) == 409


def test_a_still_released_execution_is_reported(manager, monkeypatch):
    owner = issue_workbench_session(manager)
    task = add(manager, browser_owner=owner)
    visit(browser=owner)
    monkeypatch.setattr(backend, "enqueue_resume", lambda task, **kwargs: False)

    with pytest.raises(Exception) as error:
        backend.resume_task(task.id)
    assert getattr(error.value, "status_code", None) == 409
