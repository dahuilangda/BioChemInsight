import fitz
import pytest

import pipeline
from frontend.backend.schemas import TaskStatusResponse
from utils import measurement_evidence, model_harness, perception_provider


def test_structure_review_splits_batches_that_exceed_output_limit(monkeypatch):
    calls = []

    def run_task(**kwargs):
        pages = kwargs["metadata"]["pages"]
        calls.append(pages)
        if len(pages) > 1:
            raise model_harness.ModelOutputLimitError("Output limit")
        return pages, {pages[0]: {"has_structure": True}}

    monkeypatch.setattr(pipeline, "STRUCTURE_AUTO_DETECT_VISION_REVIEW_BATCH_SIZE", 4)
    monkeypatch.setattr(pipeline, "_build_structure_page_contact_sheet", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "run_json_task", run_task)
    monkeypatch.setattr(perception_provider, "resampling_enabled", lambda: True)

    pages, decisions = pipeline.review_structure_pages_with_vision_contact_sheets("unused.pdf", [1, 2, 3])

    assert pages == sorted(decisions) == [1, 2, 3]
    assert calls == [[1, 2, 3], [1], [2, 3], [2], [3]]


def test_measurement_discovery_reuses_validated_pages_after_timeout(tmp_path, monkeypatch):
    source = tmp_path / "source.pdf"
    with fitz.open() as document:
        document.new_page()
        document.new_page()
        document.save(source)
    checkpoint_dir = tmp_path / "pages"
    calls = []

    def read(_image, _task, *, audit_path, metadata):
        page = metadata["page"]
        calls.append(page)
        if page == 2 and calls.count(2) == 1:
            raise model_harness.ModelTimeoutError("Provider timed out")
        return {"endpoints": [], "has_result_records": False, "confidence": "high", "evidence": ""}

    progress = []
    monkeypatch.setattr(measurement_evidence, "read_evidence", read)
    monkeypatch.setattr(perception_provider, "resampling_enabled", lambda: False)

    with pytest.raises(RuntimeError, match=r"pages \[2\]"):
        measurement_evidence.discover_pdf_measurements(
            source, [1, 2], checkpoint_dir=checkpoint_dir, progress_callback=progress.append,
        )
    assert calls == [1, 2]
    assert [event["current"] for event in progress] == [1]

    _, _, decisions, _ = measurement_evidence.discover_pdf_measurements(
        source, [1, 2], checkpoint_dir=checkpoint_dir,
    )
    assert sorted(decisions) == [1, 2]
    assert calls == [1, 2, 2]


def test_task_api_declares_utc_for_legacy_timestamps():
    response = TaskStatusResponse(
        task_id="task", type="full_pipeline", status="running", progress=0.5,
        message="", pdf_id=None, result_path=None, error=None, params={},
        created_at="2026-12-01T03:17:34", updated_at="2026-12-01T11:43:54+08:00",
        last_progress_at="2026-12-01T03:42:01",
    )

    assert response.created_at == "2026-12-01T03:17:34+00:00"
    assert response.updated_at == "2026-12-01T03:43:54+00:00"
    assert response.last_progress_at == "2026-12-01T03:42:01+00:00"


def test_task_status_reports_live_perception_count(monkeypatch):
    from frontend.backend import main
    from frontend.backend.task_manager import Task

    task = Task("job", "full_pipeline", status="awaiting_perception",
                progress=0.02, message="115 perception requests pending")
    pending = [{}, {}]
    monkeypatch.setattr(main, "_task_pending_requests", lambda task_id: pending)

    status = main._task_status_response(task)
    assert status.perception_pending == 2
    assert status.progress == 0.02
    assert status.message == "Waiting for agent perception (2 pending)"

    pending.clear()
    status = main._task_status_response(task)
    assert status.perception_pending == 0
    assert status.message == "Perception answers received. Waiting to resume."


def test_execution_status_reports_steps_results_and_measured_usage(tmp_path, monkeypatch):
    import json

    from frontend.backend.task_execution import execution_status
    from frontend.backend.task_manager import Task
    from utils import metering

    monkeypatch.setattr(metering, "METER_DIR", str(tmp_path / "usage"))
    task = Task("task", "full_pipeline", status="running", params={"structure_records_count": 4})
    log = tmp_path / "task_steps.jsonl"
    log.write_text("\n".join(json.dumps(row) for row in [
        {"step": "Review measurements", "status": "running", "started_at_ms": 1000},
        {"step": "Review measurements", "status": "awaiting_perception", "started_at_ms": 1000, "elapsed_ms": 1000},
        {"step": "Review measurements", "status": "completed", "started_at_ms": 3000, "elapsed_ms": 700},
    ]))
    for _ in range(2):
        metering.record_model("review", "perception", True, 1, 100, provider="agent", task_id=task.id, request_id="same")
    metering.record_model("review", "vision", True, 1, 100, usage={"total_tokens": 28}, task_id=task.id)
    snapshot = execution_status(task, tmp_path)
    assert snapshot["plan"]
    assert snapshot["steps"] == [
        {"name": "Review measurements", "status": "completed", "elapsed_ms": 1700, "attempts": 2},
    ]
    assert snapshot["result_counts"] == {"structures": 4}
    assert snapshot["usage"]["answered_requests"] == 1
    assert snapshot["usage"]["agent_tokens"] is None
    assert snapshot["usage"]["deployment_tokens"] == 28


def test_perception_answer_replay_preserves_recorded_evidence(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(tmp_path))
    requests = tmp_path / "requests"
    requests.mkdir()
    (requests / "record.json").write_text(json.dumps({
        "request_id": "record",
        "task_id": "source-task",
        "task_name": "review",
    }))

    assert perception_provider.store_answer("record", '{"seen":true}', contract=True, task_id="source-task")["ok"]
    assert perception_provider.store_answer("record", '{"seen": true}', contract=True, task_id="source-task")["ok"]
    conflict = perception_provider.store_answer("record", '{"seen":false}', contract=True, task_id="source-task")
    assert conflict["status"] == 409
    assert (tmp_path / "answers" / "record.json").read_text() == '{"seen":true}'


def test_jobs_with_pending_perception_support_conditional_requests(monkeypatch):
    from fastapi.testclient import TestClient

    from frontend.backend import main
    from frontend.backend.task_manager import Task

    task = Task("waiting-job", "full_pipeline", status="awaiting_perception")
    monkeypatch.setattr(main.task_manager, "list_summaries", lambda: [task.to_dict()])
    monkeypatch.setattr(main, "get_queue_positions", lambda: {})
    monkeypatch.setattr(perception_provider, "pending_requests", lambda: [{"task_id": task.id}])

    client = TestClient(main.app)
    response = client.get("/api/tasks", params={"sort_by": "status", "sort_dir": "asc"})
    assert response.status_code == 200
    assert response.json()["tasks"][0]["perception_pending"] == 1
    checked = client.get("/api/tasks", params={"sort_by": "status", "sort_dir": "asc"},
                         headers={"If-None-Match": response.headers["ETag"]})
    assert checked.status_code == 304


def test_jobs_allow_read_only_access_without_task_ownership(monkeypatch):
    from fastapi.testclient import TestClient

    from frontend.backend import main
    from frontend.backend.task_manager import Task, _task_summary_payload

    task = Task("agent-job", "full_pipeline", pdf_id="document", status="running",
                progress=0.4, message="Source detail", metadata={"connection": "owner"})
    monkeypatch.setattr(main.task_manager, "list_summaries", lambda: [_task_summary_payload(task)])
    monkeypatch.setattr(main.task_manager, "get", lambda task_id: task if task_id == task.id else None)
    monkeypatch.setattr(main, "get_queue_positions", lambda: {})

    client = TestClient(main.app)
    job, = client.get("/api/tasks").json()["tasks"]
    assert (job["task_id"], job["progress"]) == (task.id, 0.4)
    assert job["can_view_details"] and not job["can_manage"]
    assert job["pdf_id"] == "document"
    assert client.get(f"/api/tasks/{task.id}").status_code == 200
    assert client.get(f"/api/tasks/{task.id}/perception/requests").status_code == 404
    assert client.post(f"/api/tasks/{task.id}/cancel").status_code == 404


def test_jobs_hide_archived_records_and_keep_homepage_examples(monkeypatch):
    from fastapi.testclient import TestClient

    from frontend.backend import main
    from frontend.backend.task_manager import Task, _task_summary_payload

    archived = "2026-12-01T00:00:00+00:00"
    homepage = next(iter(main.PROTECTED_EXAMPLE_TASKS))
    tasks = [
        Task("archived-job", "full_pipeline", status="failed", archived_at=archived),
        Task(homepage, "structure_extraction", status="completed", archived_at=archived),
        Task("running-job", "full_pipeline", status="running"),
    ]
    monkeypatch.setattr(main.task_manager, "list_summaries", lambda: [_task_summary_payload(t) for t in tasks])
    monkeypatch.setattr(main, "get_queue_positions", lambda: {})
    result = TestClient(main.app).get("/api/tasks").json()
    assert {task["task_id"] for task in result["tasks"]} == {homepage, "running-job"}


def test_agent_page_review_bounds_raster_and_batch_size(tmp_path, monkeypatch):
    source = tmp_path / "source.pdf"
    with fitz.open() as document:
        for index in range(9):
            page = document.new_page(width=500, height=2400)
            page.insert_text((24, 48), f"Page {index + 1}")
        document.save(source)
    monkeypatch.setattr(perception_provider, "bounded_page_review", lambda: True)
    monkeypatch.setattr(perception_provider, "resampling_enabled", lambda: True)
    batches = []

    def run(**kwargs):
        pages = kwargs["metadata"]["pages"]
        batches.append(pages)
        return pages, {page: {"has_structure": True} for page in pages}

    render = pipeline._build_structure_page_contact_sheet

    def check_sheet(path, pages, output, **options):
        from pathlib import Path
        from PIL import Image

        render(path, pages, output, **options)
        with Image.open(output) as image:
            assert image.width <= 1648 and image.height <= 2416
        assert Path(output).stat().st_size <= 2 * 1024 * 1024

    monkeypatch.setattr(pipeline, "_build_structure_page_contact_sheet", check_sheet)
    monkeypatch.setattr(pipeline, "run_json_task", run)
    assert pipeline.review_structure_pages_with_vision_contact_sheets(source, range(1, 10))[0] == list(range(1, 10))
    assert batches == [[1, 2, 3, 4], [5, 6, 7, 8], [9]]


def test_exhausted_review_marks_pages_unreviewed_and_keeps_other_batches(monkeypatch):
    monkeypatch.setattr(perception_provider, "bounded_page_review", lambda: True)
    monkeypatch.setattr(perception_provider, "resampling_enabled", lambda: True)
    monkeypatch.setattr(pipeline, "_build_structure_page_contact_sheet", lambda *args, **kwargs: None)

    def run(**kwargs):
        pages = kwargs["metadata"]["pages"]
        if pages == [1, 2, 3, 4]:
            raise model_harness.PerceptionAnswerLimit("Missing decisions")
        return pages, {page: {"has_structure": True} for page in pages}

    monkeypatch.setattr(pipeline, "run_json_task", run)
    pages, decisions = pipeline.review_structure_pages_with_vision_contact_sheets("source.pdf", range(1, 6))
    assert pages == [5]
    assert all(decisions[page]["status"] == "unreviewed" for page in range(1, 5))
    assert all("has_structure" not in decisions[page] for page in range(1, 5))


def test_review_rejection_limit_survives_replay_without_counting_storage_errors(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(tmp_path))
    monkeypatch.setattr(perception_provider, "provider", lambda: "agent")
    request_id = perception_provider._digest("review", None, task_name="structure_page_review")
    requests = tmp_path / "requests"
    answers = tmp_path / "answers"
    requests.mkdir()
    answers.mkdir()
    record_path = requests / f"{request_id}.json"
    answer_path = answers / f"{request_id}.json"
    record_path.write_text("{}")

    def parse(text):
        if text == "storage error":
            raise OSError("Input unavailable")
        raise ValueError("Pages missing")

    retry = perception_provider.reasking_parser(
        parse, prompt="review", image_path=None, task_name="structure_page_review", max_rejections=3,
    )
    with pytest.raises(OSError):
        retry("storage error")
    assert json.loads(record_path.read_text()) == {}
    for number in (1, 2):
        answer_path.write_text("{}")
        with pytest.raises(perception_provider.PerceptionPromptNeeded):
            retry("{}")
        assert not answer_path.exists()
        assert json.loads(record_path.read_text())["invalid_answer_count"] == number
    answer_path.write_text("{}")
    for _ in range(2):
        with pytest.raises(model_harness.PerceptionAnswerLimit):
            retry("{}")
    record = json.loads(record_path.read_text())
    assert record["invalid_answer_count"] == 3
    assert record["answer_limit_reached"]
    assert answer_path.exists()
