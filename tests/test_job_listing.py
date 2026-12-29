import pytest


def _summary(task_id, task_type, status, pdf_id=None, **extra):
    return {"task_id": task_id, "type": task_type, "status": status, "pdf_id": pdf_id, "message": "", "progress": 1.0,
            "result_path": None, "error": None, "params": {}, "created_at": "2026-12-29T00:00:00", "updated_at": "2026-12-29T00:00:00", **extra}


@pytest.fixture
def listed(monkeypatch):
    def run(summaries):
        from fastapi.testclient import TestClient

        from frontend.backend import main as backend

        monkeypatch.setattr(backend.task_manager, "user_summaries", lambda *args, **kwargs: iter(summaries))
        monkeypatch.setattr(backend.agent_jobs, "linked_connections", lambda manager: {})
        monkeypatch.setattr(backend, "_access_fields", lambda *args, **kwargs: {"can_manage": True})
        monkeypatch.setattr(backend, "get_queue_positions", lambda: {})
        monkeypatch.setattr(backend, "_resolve_task_filename", lambda task: None)
        response = TestClient(backend.app).get("/api/tasks")
        assert response.status_code == 200, response.text
        return [task["task_id"] for task in response.json()["tasks"]]

    return run


def test_failed_patent_imports_are_not_listed(listed):
    assert listed([
        _summary("import-ok", "patent_import", "completed", "pdf-1"),
        _summary("import-failed", "patent_import", "failed"),
        _summary("import-undefined", "patent_import", "failed", "undefined"),
    ]) == ["import-ok"]


def test_other_failures_stay_listed(listed):
    assert listed([
        _summary("pipeline-failed", "full_pipeline", "failed", "pdf-1"),
        _summary("extraction-running", "structure_extraction", "running", "pdf-1"),
    ]) == ["pipeline-failed", "extraction-running"]
