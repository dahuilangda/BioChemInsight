import json

from utils import metering, model_harness, perception_provider


def test_api_calls_are_counted_in_memory_per_endpoint(monkeypatch):
    monkeypatch.setattr(metering, "_API", {"since": 1000.0, "calls": 0, "errors": 0})
    monkeypatch.setattr(metering, "_API_ENDPOINTS", {})

    for _ in range(3):
        metering.record_api("/api/jobs", "GET", 200, 10)
    metering.record_api("/api/jobs", "GET", 500, 90)
    metering.record_api("/api/tasks", "POST", 201, 30)

    api = metering.api_summary()
    assert (api["since"], api["calls"], api["errors"]) == (1000.0, 5, 1)
    assert api["by_endpoint"] == {
        "GET /api/jobs": {"calls": 4, "errors": 1, "total_ms": 120, "max_ms": 90, "avg_ms": 30.0},
        "POST /api/tasks": {"calls": 1, "errors": 0, "total_ms": 30, "max_ms": 30, "avg_ms": 30.0},
    }


def test_the_summary_reports_the_api_counters_next_to_the_model_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(metering, "METER_DIR", str(tmp_path))
    monkeypatch.setattr(metering, "_API", {"since": 1000.0, "calls": 0, "errors": 0})
    monkeypatch.setattr(metering, "_API_ENDPOINTS", {})
    metering.record_api("/api/jobs", "GET", 200, 5)
    metering.record_api("/api/jobs", "GET", 200, 5)
    metering.record_model("review", "vision", True, 1, 40, usage={"total_tokens": 50}, provider="gemma4-31b")

    summary = metering.summary()

    assert summary["totals"] == {"api_calls": 2, "api_errors": 0, "api_since": 1000.0, "model_calls": 1,
                                 "model_ok": 1, "model_tokens": 50, "model_ms": 40}
    assert summary["api_by_endpoint"]["GET /api/jobs"]["avg_ms"] == 5.0


def test_an_agent_answer_is_metered_once_per_turn_and_by_its_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(metering, "METER_DIR", str(tmp_path))
    turn = {"batch_id": "turn-1", "usage": {"total_tokens": 1000}, "model": "model-x"}
    metering.record_perception("answered", "r1", "roles", task_id="task1", **turn)
    metering.record_perception("answered", "r2", "roles", task_id="task1", **turn)
    metering.record_perception("answered", "r3", "roles", task_id="task2", batch_id="turn-2", usage={"total_tokens": 7})
    metering.record_model("roles", "perception", True, 1, 5, provider="agent", task_id="task1", request_id="old")

    assert metering.task_usage("task1") == {"answered_requests": 3, "agent_tokens": 1000, "deployment_calls": 0,
                                            "deployment_tokens": None, "deployment_token_calls": 0}
    assert metering.task_usage("task2")["agent_tokens"] == 7
    assert metering.task_usage("task3") == {"answered_requests": None, "agent_tokens": None, "deployment_calls": 0,
                                            "deployment_tokens": None, "deployment_token_calls": 0}


def test_forgetting_a_task_drops_its_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(metering, "METER_DIR", str(tmp_path))
    metering.record_model("review", "vision", True, 1, 40, usage={"total_tokens": 50}, task_id="task1")
    ledger = tmp_path / "tasks" / "task1.jsonl"
    assert ledger.exists() and metering.task_usage("task1")["deployment_calls"] == 1

    metering.forget_task("task1")

    assert not ledger.exists() and metering.task_usage("task1")["deployment_calls"] == 0
    metering.forget_task("../task1")


def test_an_agent_call_leaves_no_row_in_the_model_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(metering, "METER_DIR", str(tmp_path))
    monkeypatch.setattr(perception_provider, "provider", lambda: "agent")

    model_harness.run_json_task(task_name="roles", channel="perception", operation=lambda: "{}",
                                parser=lambda text: json.loads(text), retry=1)

    assert metering._read_ledger(metering._MODEL_LEDGER) == []
    monkeypatch.setattr(perception_provider, "provider", lambda: "")
    model_harness.run_json_task(task_name="roles", channel="vision", operation=lambda: "{}",
                                parser=lambda text: json.loads(text), retry=1,
                                metadata={"model": "gemma4-31b", "task_id": "task1"})
    rows = metering._read_ledger(metering._MODEL_LEDGER)
    assert [(row["provider"], row["task_id"]) for row in rows] == [("gemma4-31b", "task1")]
