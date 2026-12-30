import json

from fastapi.testclient import TestClient

import frontend.backend.main as backend


def _task(task_type="structure_extraction"):
    task = backend.task_manager.create(task_type)
    task.status = "awaiting_perception"
    with backend.task_manager.database.transaction() as db:
        backend.task_manager.save(task, db, create=True)
    return task.id


def test_a_request_whose_image_is_gone_is_reported_and_the_rest_is_served(tmp_path, monkeypatch):
    sheets = tmp_path / "perception" / "requests"
    sheets.mkdir(parents=True)
    (sheets / "kept.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(sheets.parent))
    requests = [
        {"request_id": "gone", "task_name": "a_first", "sheet": "gone.png"},
        {"request_id": "kept", "task_name": "b_second", "sheet": "kept.png", "connection": "secret",
         "extra_sheets": ["one.png", "two.png"]},
        {"request_id": "text", "task_name": "c_third", "prompt": "Which assays?"},
    ]
    task_id = _task()
    monkeypatch.setattr(backend, "_task_pending_requests", lambda task_id: requests)

    payload = TestClient(backend.app).get(f"/api/tasks/{task_id}/perception/requests").json()

    assert [r["request_id"] for r in payload["requests"]] == ["kept", "text"]
    assert payload["unavailable"] == [{"request_id": "gone", "task_name": "a_first"}]
    assert payload["pending"] == 3
    served = payload["requests"][0]
    assert (served["extra_panel_count"], "connection" in served) == (2, False)
    assert served["sheet_url"] == f"/api/tasks/{task_id}/perception/requests/kept/sheet"


def test_a_missing_image_does_not_consume_a_slot_of_the_batch(monkeypatch):
    requests = [{"request_id": f"gone{index}", "task_name": "a", "sheet": f"/nowhere/{index}.png"}
                for index in range(10)]
    requests.append({"request_id": "text", "task_name": "b", "prompt": "Which assays?"})
    monkeypatch.setenv("PERCEPTION_BATCH_SIZE", "2")

    selected, missing = backend._perception_batch(requests)

    assert [r["request_id"] for r in selected] == ["text"]
    assert [r["request_id"] for r in missing] == [f"gone{index}" for index in range(10)]


def test_a_sheet_is_served_and_released_by_its_name_wherever_the_record_says_it_was(tmp_path, monkeypatch):
    from utils import perception_provider

    base = tmp_path / "perception"
    (base / "requests").mkdir(parents=True)
    (base / "requests" / "r1.png").write_bytes(b"\x89PNG" * 100)
    (base / "requests" / "r1_extra0.png").write_bytes(b"\x89PNG" * 10)
    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(base))
    moved = {"request_id": "r1", "task_name": "a", "sheet": "/elsewhere/requests/r1.png",
             "extra_sheets": ["/elsewhere/requests/r1_extra0.png"]}

    selected, missing = backend._perception_batch([moved])

    assert (len(selected), missing) == (1, [])
    (base / "requests" / "r1.json").write_text(json.dumps(moved))
    perception_provider._release_request("r1")
    assert sorted(path.name for path in (base / "requests").iterdir()) == ["r1.json"]
