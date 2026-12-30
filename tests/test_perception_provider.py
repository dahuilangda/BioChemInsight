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
