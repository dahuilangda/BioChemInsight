import json

import pytest

from utils import perception_provider


def test_direct_scope_overrides_the_declared_provider_only_while_open():
    perception_provider.set_provider("agent")
    assert perception_provider.provider() == "agent"
    with perception_provider.direct_model_scope():
        assert perception_provider.provider() == "deployment"
        with perception_provider.direct_model_scope():
            assert perception_provider.provider() == "deployment"
        assert perception_provider.provider() == "deployment"
    assert perception_provider.provider() == "agent"
    perception_provider.set_provider("")


def test_direct_scope_closes_after_an_error():
    perception_provider.set_provider("agent")
    try:
        with perception_provider.direct_model_scope():
            raise RuntimeError("model call failed")
    except RuntimeError:
        pass
    assert perception_provider.provider() == "agent"
    perception_provider.set_provider("")


def test_an_image_request_is_keyed_by_its_prompt(tmp_path):
    from utils import perception_provider as pp

    image = tmp_path / "sheet.png"
    image.write_bytes(b"image")

    assert pp._digest("read the table", str(image)) == pp._digest("read the table", str(image))
    assert pp._digest("read the table", str(image)) != pp._digest("read the header", str(image))


def test_a_deferred_image_request_copies_its_sheet_completely(monkeypatch, tmp_path):
    import json
    from utils import perception_provider as pp
    from utils.perception_provider import PerceptionPromptNeeded

    base = tmp_path / "perception"
    image = tmp_path / "page.png"
    image.write_bytes(b"page image")
    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(base))
    pp.set_provider("agent")
    pp.set_task_id("task-1")
    pp.abort_waits()
    try:
        with pytest.raises(PerceptionPromptNeeded) as raised:
            pp.visual_call(str(image), "read the page", "read_page")
    finally:
        pp.set_provider("")
        pp.set_task_id("")

    record = json.loads((base / "requests" / f"{raised.value.request_id}.json").read_text(encoding="utf-8"))
    assert record["sheet"] == f"{raised.value.request_id}.png"
    assert (base / "requests" / record["sheet"]).read_bytes() == b"page image"
    assert [path.name for path in (base / "requests").iterdir()] == [f"{raised.value.request_id}.json", f"{raised.value.request_id}.png"]


def test_an_accepted_answer_releases_its_request(monkeypatch, tmp_path):
    import json
    from utils import perception_provider as pp
    from utils.perception_provider import PerceptionPromptNeeded

    base = tmp_path / "perception"
    image = tmp_path / "page.png"
    image.write_bytes(b"page image")
    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(base))
    pp.set_provider("agent")
    pp.set_task_id("task-1")
    pp.abort_waits()
    try:
        with pytest.raises(PerceptionPromptNeeded) as raised:
            pp.visual_call(str(image), "read the page", "read_page", response_schema={"type": "object"})
        request_id = raised.value.request_id
        assert (base / "requests" / f"{request_id}.json").exists() and (base / "requests" / f"{request_id}.png").exists()

        pp.store_answer(request_id, json.dumps({"page": 1}), contract=True)
        parse = pp.reasking_parser(json.loads, prompt="read the page", image_path=str(image),
                                   response_schema={"type": "object"}, task_name="read_page")
        assert parse((base / "answers" / f"{request_id}.json").read_text(encoding="utf-8")) == {"page": 1}
    finally:
        pp.set_provider("")
        pp.set_task_id("")

    assert (base / "answers" / f"{request_id}.json").exists()
    assert [path.name for path in (base / "requests").iterdir()] == [f"{request_id}.json"]


def _request(base, request_id, task_id, *, sheet=True, waiters=()):
    import json

    (base / "requests").mkdir(parents=True, exist_ok=True)
    (base / "answers").mkdir(parents=True, exist_ok=True)
    if sheet:
        (base / "requests" / f"{request_id}.png").write_bytes(b"page image")
    (base / "requests" / f"{request_id}.json").write_text(json.dumps(
        {"request_id": request_id, "task_name": "read_page", "task_id": task_id,
         "prompt": "read the page", "sheet": f"{request_id}.png" if sheet else None,
         "waiting_task_ids": list(waiters)}))


def test_forgetting_a_task_drops_its_requests_and_leaves_other_tasks_alone(monkeypatch, tmp_path):
    base = tmp_path / "perception"
    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(base))
    _request(base, "a1", "taskone")
    (base / "answers" / "a1.json").write_text("{}")
    _request(base, "b1", "tasktwo", waiters=["taskone"])

    assert perception_provider.forget_task("taskone") == 1
    assert sorted(path.name for path in (base / "requests").iterdir()) == ["b1.json", "b1.png"]
    assert not (base / "answers" / "a1.json").exists()
    assert json.loads((base / "requests" / "b1.json").read_text())["waiting_task_ids"] == []


def test_forgetting_a_task_keeps_a_request_another_task_still_waits_for(monkeypatch, tmp_path):
    base = tmp_path / "perception"
    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(base))
    _request(base, "a1", "taskone", waiters=["tasktwo"])

    assert perception_provider.forget_task("taskone") == 0
    record = json.loads((base / "requests" / "a1.json").read_text())
    assert record["task_id"] == "taskone" and record["waiting_task_ids"] == ["tasktwo"]
    assert perception_provider.forget_task("../escape") == 0


def test_an_answer_withdrawn_before_it_is_read_asks_again(monkeypatch, tmp_path):
    from utils.perception_provider import PerceptionPromptNeeded

    base = tmp_path / "perception"
    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(base))
    monkeypatch.setenv("PERCEPTION_WAIT_SECONDS", "0")
    _request(base, "a1", "taskone", sheet=False)
    monkeypatch.setattr(perception_provider, "_answered", lambda *args: True)

    with pytest.raises(PerceptionPromptNeeded) as raised:
        perception_provider.wait_for_answer("a1", str(base))
    assert raised.value.request_id == "a1"


def test_an_aborted_wait_stops_before_its_deadline(monkeypatch, tmp_path):
    import time
    from utils.perception_provider import PerceptionPromptNeeded

    base = tmp_path / "perception"
    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(base))
    monkeypatch.setenv("PERCEPTION_WAIT_SECONDS", "30")
    _request(base, "a1", "taskone", sheet=False)
    perception_provider.abort_waits()
    started = time.monotonic()
    try:
        with pytest.raises(PerceptionPromptNeeded):
            perception_provider.wait_for_answer("a1", str(base))
        assert time.monotonic() - started < 5
    finally:
        perception_provider._WAIT_ABORTED.clear()
