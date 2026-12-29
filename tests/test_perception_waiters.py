"""A request belongs to every task waiting on it."""
import json

import pytest

from utils import perception_provider
from utils.perception_provider import (
    PerceptionPromptNeeded,
    answer_request,
    pending_requests,
    visual_call,
    waits_for,
)

_PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
        b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82")


@pytest.fixture()
def agent(tmp_path, monkeypatch):
    base = tmp_path / "perception"
    (base / "requests").mkdir(parents=True)
    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(base))
    monkeypatch.setenv("PERCEPTION_PROVIDER", "agent")
    monkeypatch.setenv("PERCEPTION_WAIT_SECONDS", "0")
    sheet = tmp_path / "sheet.png"
    sheet.write_bytes(_PNG)
    perception_provider.set_task_id("task-old")
    yield base, str(sheet)
    perception_provider.set_task_id("")


def _task_requests(task_id):
    return [record for record in pending_requests() if waits_for(record, task_id)]


def test_a_request_left_by_another_task_becomes_visible_to_the_next_one(agent):
    base, sheet = agent

    with pytest.raises(PerceptionPromptNeeded) as first:
        visual_call(sheet, "p", "task_x", lambda: "")
    assert len(_task_requests("task-old")) == 1
    assert _task_requests("task-new") == []

    perception_provider.set_task_id("task-new")
    with pytest.raises(PerceptionPromptNeeded) as second:
        visual_call(sheet, "p", "task_x", lambda: "")

    assert second.value.request_id == first.value.request_id
    assert len(_task_requests("task-new")) == 1
    record = json.loads((base / "requests" / f"{first.value.request_id}.json").read_text())
    assert (record["task_id"], record["waiting_task_ids"]) == ("task-old", ["task-new"])


def test_waiting_twice_on_the_same_request_is_recorded_once(agent):
    base, sheet = agent

    with pytest.raises(PerceptionPromptNeeded) as first:
        visual_call(sheet, "p", "task_x", lambda: "")
    perception_provider.set_task_id("task-new")
    for _ in range(2):
        with pytest.raises(PerceptionPromptNeeded):
            visual_call(sheet, "p", "task_x", lambda: "")

    record = json.loads((base / "requests" / f"{first.value.request_id}.json").read_text())
    assert record["waiting_task_ids"] == ["task-new"]


def test_answering_counts_the_tasks_still_waiting(agent):
    base, sheet = agent
    with pytest.raises(PerceptionPromptNeeded) as first:
        visual_call(sheet, "p", "task_x", lambda: "")
    with pytest.raises(PerceptionPromptNeeded) as second:
        visual_call(sheet, "q", "task_x", lambda: "")
    perception_provider.set_task_id("task-new")
    with pytest.raises(PerceptionPromptNeeded):
        visual_call(sheet, "p", "task_x", lambda: "")

    assert second.value.request_id != first.value.request_id
    assert answer_request(first.value.request_id, '{"ok": true}')["pending"] == 1
    assert answer_request(second.value.request_id, '{"ok": true}')["pending"] == 0
    assert _task_requests("task-new") == []
