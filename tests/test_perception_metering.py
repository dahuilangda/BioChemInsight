import json
import time

import pytest
from fastapi.testclient import TestClient

from utils import metering, perception_provider as pp
from utils.perception_provider import PerceptionPromptNeeded

CLASSIFY = json.dumps({"structure_type": "fragment", "confidence": "high", "is_complete_compound": False,
                       "reason": "wavy bond attaches to the scaffold"})


@pytest.fixture()
def agent(tmp_path, monkeypatch):
    base = tmp_path / "perception"
    meter_dir = tmp_path / "metering"
    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(base))
    monkeypatch.setenv("METER_DIR", str(meter_dir))
    monkeypatch.setattr(metering, "METER_DIR", str(meter_dir))
    monkeypatch.setattr(metering, "read_jsonl", __import__("utils.file_utils", fromlist=["read_jsonl"]).read_jsonl)
    monkeypatch.setenv("PERCEPTION_PROVIDER", "agent")
    monkeypatch.setenv("PERCEPTION_WAIT_SECONDS", "0")
    import frontend.backend.main as backend

    task = backend.task_manager.create("structure_extraction")
    task.status = "running"
    with backend.task_manager.database.transaction() as db:
        backend.task_manager.save(task, db, create=True)
    pp.set_task_id(task.id)
    pp.abort_waits()
    sheet = tmp_path / "sheet.png"
    sheet.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 24)
    yield base, str(sheet), task.id
    pp.set_task_id("")


def _events():
    path = metering._ledger_path(metering._PERCEPTION_LEDGER)
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _summary():
    return metering.perception_summary()


def test_a_call_is_counted_once_from_issue_to_answer(agent):
    base, sheet, task_id = agent
    with pytest.raises(PerceptionPromptNeeded) as waiting:
        pp.visual_call(sheet, "read the table", "read_measurement_table")
    request_id = waiting.value.request_id
    with pytest.raises(PerceptionPromptNeeded):
        pp.visual_call(sheet, "read the table", "read_measurement_table")
    time.sleep(0.02)
    pp.store_answer(request_id, json.dumps({"rows": []}), contract=True, task_id=task_id)

    kinds = [e["event"] for e in _events()]
    assert kinds == ["issued", "answered"]
    summary = _summary()["by_task_name"]["read_measurement_table"]
    assert (summary["calls"], summary["answered"], summary["unanswered"]) == (1, 1, 0)
    assert summary["latency"]["count"] == 1 and summary["latency"]["median_ms"] >= 20


def test_a_cached_answer_is_a_cache_hit_not_a_call(agent):
    base, sheet, task_id = agent
    with pytest.raises(PerceptionPromptNeeded) as waiting:
        pp.visual_call(sheet, "read the table", "read_measurement_table")
    (base / "answers" / f"{waiting.value.request_id}.json").write_text("{}", encoding="utf-8")

    assert pp.visual_call(sheet, "read the table", "read_measurement_table") == "{}"
    assert [e["event"] for e in _events()] == ["issued", "served"]
    summary = _summary()["by_task_name"]["read_measurement_table"]
    assert (summary["calls"], summary["answered"], summary["cache_hits"]) == (1, 0, 1)


def test_a_rejected_answer_is_a_reask(agent):
    base, sheet, task_id = agent
    with pytest.raises(PerceptionPromptNeeded) as waiting:
        pp.visual_call(sheet, "classify", "classify_structure_candidate", response_schema={"type": "object"})
    request_id = waiting.value.request_id
    pp.store_answer(request_id, CLASSIFY, contract=True, task_id=task_id)

    def strict(text):
        raise ValueError("structure_type must be one of the known kinds")

    parse = pp.reasking_parser(strict, prompt="classify", image_path=sheet,
                               response_schema={"type": "object"}, task_name="classify_structure_candidate")
    with pytest.raises(PerceptionPromptNeeded) as again:
        parse((base / "answers" / f"{request_id}.json").read_text(encoding="utf-8"))
    assert again.value.request_id == request_id
    assert not (base / "answers" / f"{request_id}.json").exists()
    pp.store_answer(request_id, CLASSIFY, contract=True, task_id=task_id)

    assert [e["event"] for e in _events()] == ["issued", "answered", "reasked", "answered"]
    summary = _summary()["by_task_name"]["classify_structure_candidate"]
    assert (summary["calls"], summary["answered"], summary["reasked"], summary["reask_rate"]) == (1, 1, 1, 1.0)


def test_tokens_are_counted_once_per_model_turn(agent):
    base, sheet, task_id = agent
    ids = []
    for prompt in ("read the header", "read the footer"):
        with pytest.raises(PerceptionPromptNeeded) as waiting:
            pp.visual_call(sheet, prompt, "read_measurement_table")
        ids.append(waiting.value.request_id)
    usage = {"prompt_tokens": 900, "completion_tokens": 100, "total_tokens": 1000}
    for request_id in ids:
        pp.store_answer(request_id, "{}", contract=True, task_id=task_id, usage=usage, model="model-x", batch_id="turn-1")

    summary = _summary()
    assert (summary["totals"]["calls"], summary["totals"]["token_batches"]) == (2, 1)
    assert (summary["totals"]["prompt_tokens"], summary["totals"]["completion_tokens"], summary["totals"]["total_tokens"]) == (900, 100, 1000)
    assert summary["totals"]["models"] == {"model-x": 1}
    assert summary["by_document"][task_id]["answered"] == 2


def test_a_merged_sheet_records_its_members(agent):
    from PIL import Image

    base, _, task_id = agent
    sheet = base.parent / "wide.png"
    Image.new("RGB", (600, 1500), "white").save(sheet)
    pp._WAIT_ABORTED.clear()
    with pp.CollectRequests() as collector:
        for prompt in ("classify one", "classify two"):
            with pytest.raises(pp._Deferred):
                pp.visual_call(str(sheet), prompt, "classify_structure_candidate")
        members = [request_id for request_id, *_ in collector._requests]
    with pytest.raises(PerceptionPromptNeeded):
        collector.flush()
    assert sorted(e["request_id"] for e in _events() if e["event"] == "merged") == sorted(members)
    parent, = [json.loads(path.read_text(encoding="utf-8")) for path in (base / "requests").glob("*.json")
               if json.loads(path.read_text(encoding="utf-8")).get("members")]
    pp.store_answer(parent["request_id"], json.dumps({str(number): json.loads(CLASSIFY) for number in (1, 2)}),
                    contract=True, task_id=task_id)

    summary = _summary()["by_task_name"]["classify_structure_candidate"]
    assert (summary["calls"], summary["merged"], summary["answered"]) == (2, 2, 2)
    assert summary["latency"]["count"] == 2


def test_the_summary_filters_by_task_and_time(agent):
    base, sheet, task_id = agent
    with pytest.raises(PerceptionPromptNeeded):
        pp.visual_call(sheet, "read the table", "read_measurement_table")
    pp.set_task_id(task_id + "-2")
    with pytest.raises(PerceptionPromptNeeded):
        pp.visual_call(sheet, "read the chart", "read_assay_chart")

    assert set(_summary()["by_document"]) == {task_id, task_id + "-2"}
    assert set(metering.perception_summary(task_id=task_id + "-2")["by_document"]) == {task_id + "-2"}
    assert metering.perception_summary(since_ts=time.time() + 60)["totals"]["calls"] == 0


def test_members_kept_pointing_nowhere_when_their_sheet_is_dropped(agent):
    from PIL import Image

    base, _, task_id = agent
    sheet = base.parent / "wide.png"
    Image.new("RGB", (600, 1500), "white").save(sheet)
    pp._WAIT_ABORTED.clear()
    with pp.CollectRequests() as collector:
        for prompt in ("classify one", "classify two", "classify three"):
            with pytest.raises(pp._Deferred):
                pp.visual_call(str(sheet), prompt, "classify_structure_candidate")
        members = [request_id for request_id, *_ in collector._requests]
    with pytest.raises(PerceptionPromptNeeded):
        collector.flush()
    parent = next(r for r in (json.loads(p.read_text(encoding="utf-8")) for p in (base / "requests").glob("*.json")) if r.get("members"))
    pp._drop_sheet(str(base), parent["request_id"])

    for request_id in members:
        record = json.loads((base / "requests" / f"{request_id}.json").read_text(encoding="utf-8"))
        assert "merged_into" not in record
    assert not (base / "requests" / f"{parent['request_id']}.json").exists()

def test_submitted_answers_carry_their_usage_and_share_a_batch_id(agent):
    import frontend.backend.main as backend

    base, sheet, task_id = agent
    ids = []
    for prompt in ("classify one", "classify two"):
        with pytest.raises(PerceptionPromptNeeded) as waiting:
            pp.visual_call(sheet, prompt, "classify_structure_candidate", response_schema={"type": "object"})
        ids.append(waiting.value.request_id)
    usage = {"prompt_tokens": 4321, "completion_tokens": 57, "total_tokens": 4378}

    submitted = TestClient(backend.app).post(f"/api/tasks/{task_id}/perception/answers", json={"answers": [
        {"request_id": request_id, "answer": CLASSIFY, "usage": usage, "model": "model-x"} for request_id in ids]})

    assert submitted.status_code == 200 and all(r["ok"] for r in submitted.json()["results"]), submitted.text
    events = [e for e in _events() if e["event"] == "answered" and e["batch_id"]]
    assert len(events) == 2 and len({e["batch_id"] for e in events}) == 1
    assert {e["total_tokens"] for e in events} == {4378} and {e["model"] for e in events} == {"model-x"}
