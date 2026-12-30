import contextlib
import json
import threading

import cv2
import numpy as np
import pytest

import structure_parser
from utils import perception_provider
from utils.perception_provider import PerceptionPromptNeeded

_REAL_SLEEP = perception_provider.time.sleep


class _Item:
    def __init__(self, bbox, mark):
        self.image = np.full((20, 20, 3), 255, dtype=np.uint8)
        self.image[8:12, 8:12] = mark
        self.bbox = bbox
        self.score = 0.9


class _Detected:
    structures = [_Item((2, 2, 22, 22), 40), _Item((30, 2, 50, 22), 90), _Item((2, 30, 22, 50), 140)]
    masks = None


class _Recognizer:
    def detect_segments(self, page):
        return _Detected()


@pytest.fixture()
def agent(tmp_path, monkeypatch):
    base = tmp_path / "perception"
    (base / "requests").mkdir(parents=True)
    (base / "answers").mkdir()
    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(base))
    monkeypatch.setenv("PERCEPTION_PROVIDER", "agent")
    monkeypatch.setenv("PERCEPTION_WAIT_SECONDS", "30")
    perception_provider.set_provider("agent")
    perception_provider.set_task_id("task-1")
    monkeypatch.setattr(perception_provider, "set_wait_hooks", lambda *hooks: None)
    yield base
    perception_provider.set_provider("")
    perception_provider.set_task_id("")


def _answer_in_the_background(on_answer, monkeypatch, request):
    stop = threading.Event()

    def run():
        while not stop.is_set():
            pending = perception_provider.pending_requests()
            if pending:
                stop.wait(0.05)
                pending = perception_provider.pending_requests()
                if stop.is_set():
                    break
                on_answer(sorted(
                    f"sheet of {len(record['members'])}" if record.get("members")
                    else record["prompt"] for record in pending))
                for record in pending:
                    images = record.get("members")
                    perception_provider.store_answer(
                        record["request_id"],
                        json.dumps({str(member["number"]): "ok" for member in images})
                        if images else "ok")
            stop.wait(0.01)

    monkeypatch.setattr(perception_provider.time, "sleep", lambda seconds: stop.wait(min(seconds, 0.05)))
    worker = threading.Thread(target=run, daemon=True)

    def finish():
        stop.set()
        worker.join(2)

    request.addfinalizer(finish)
    worker.start()
    stop.wait(0.05)


def _page(tmp_path, monkeypatch, request, on_answer):
    scanned = tmp_path / "page_3.png"
    cv2.imwrite(str(scanned), np.full((64, 64, 3), 255, dtype=np.uint8))
    segmented = tmp_path / "segment"
    segmented.mkdir(exist_ok=True)
    monkeypatch.setattr(structure_parser, "write_highlight", lambda *args, **kwargs: None)
    monkeypatch.setattr(structure_parser, "_box_gate_short_circuit", lambda *args, **kwargs: (False, None))

    def segment(recognizer, idx, page, segmented_dir, output_name, *, segment_name=None, **kwargs):
        for task in ("classify_structure_candidate", "review_structure_box_completeness"):
            perception_provider.visual_call(segment_name, f"{task} {idx}", task, lambda: "")
        return {"PAGE_NUM": page, "SMILES": "C", "FILTERED_OUT": False}

    monkeypatch.setattr(structure_parser, "process_segment", segment)
    _answer_in_the_background(on_answer, monkeypatch, request)
    return structure_parser.process_page(
        _Recognizer(), 3, str(scanned), str(segmented), str(tmp_path), timeout_page_log={})


_CLASSIFY = [f"classify_structure_candidate {n}" for n in range(3)]
_GATE = [f"review_structure_box_completeness {n}" for n in range(3)]


def test_the_first_round_asks_every_structure_before_any_answer_lands(tmp_path, monkeypatch, request, agent):
    seen = []

    rows, *_ = _page(tmp_path, monkeypatch, request, seen.append)

    assert len(rows) == 3
    assert seen == [["sheet of 3"], _GATE]


def test_a_page_whose_answers_are_all_cached_runs_once(tmp_path, monkeypatch, request, agent):
    _page(tmp_path, monkeypatch, request, lambda pending: None)

    seen = []
    monkeypatch.setattr(perception_provider.time, "sleep",
                        lambda seconds: (_ for _ in ()).throw(AssertionError("nothing should be waited for")))
    rows, *_ = _page(tmp_path, monkeypatch, request, seen.append)

    assert len(rows) == 3
    assert seen == []


def test_a_page_nobody_answers_stops_waiting(tmp_path, monkeypatch, request, agent):
    monkeypatch.setattr(perception_provider.time, "sleep", lambda _seconds: _REAL_SLEEP(0.005))
    monkeypatch.setenv("PERCEPTION_WAIT_SECONDS", "0")

    with pytest.raises(PerceptionPromptNeeded):
        _page(tmp_path, monkeypatch, request, lambda pending: None)


def test_a_wait_for_answers_is_not_swallowed_as_a_failure(tmp_path, monkeypatch, agent):
    monkeypatch.setenv("PERCEPTION_WAIT_SECONDS", "0")
    monkeypatch.setattr(perception_provider.time, "sleep", lambda _seconds: _REAL_SLEEP(0.005))

    def handler():
        try:
            perception_provider.visual_call(str(tmp_path / "s.png"), "q", "task_x", lambda: "")
        except Exception as exc:  # the pipeline's usual failure reporting
            return f"failed: {exc}"

    (tmp_path / "s.png").write_bytes(b"not-a-real-png-but-distinct")
    with pytest.raises(PerceptionPromptNeeded):
        handler()


def test_work_in_threads_joins_the_collection(tmp_path, monkeypatch, request, agent):
    from concurrent.futures import ThreadPoolExecutor

    (tmp_path / "s.png").write_bytes(b"drawing")
    asked = []

    def work(n):
        try:
            perception_provider.visual_call(str(tmp_path / "s.png"), f"q{n}", "task_x", lambda: "")
            asked.append((n, "hit"))
        except perception_provider._Deferred:
            asked.append((n, "deferred"))
            raise

    with perception_provider.CollectRequests() as batch:
        with ThreadPoolExecutor(max_workers=3) as pool:
            for future in [pool.submit(perception_provider.propagate(work), n) for n in range(3)]:
                with contextlib.suppress(perception_provider._Deferred):
                    future.result()
        assert sorted(n for n, how in asked if how == "deferred") == [0, 1, 2]
        assert len(batch._requests) == 3


def test_a_round_is_waited_for_once_whatever_its_number_of_requests(tmp_path, monkeypatch, request, agent):
    status = []
    monkeypatch.setattr(perception_provider, "_BLOCK_HOOK", lambda task: status.append("waiting"))
    monkeypatch.setattr(perception_provider, "_UNBLOCK_HOOK", lambda task: status.append("running"))

    _page(tmp_path, monkeypatch, request, lambda pending: None)

    assert status == ["waiting", "running", "waiting", "running"]


def test_an_answer_is_counted_once_whatever_the_rounds_that_read_it_again(tmp_path, monkeypatch, request, agent):
    from utils import metering
    issued = []
    monkeypatch.setattr(metering, "record_perception",
                        lambda event, request_id, name, **fields: issued.append((event, request_id, name)))

    _page(tmp_path, monkeypatch, request, lambda pending: None)

    tasks = ["classify_structure_candidate"] * 3 + ["review_structure_box_completeness"] * 3
    first = [entry for entry in issued if entry[0] == "issued"]
    assert sorted(name for _, _, name in first) == sorted(tasks)
    assert len({request_id for _, request_id, _ in first}) == len(tasks)


def test_a_stage_asks_for_every_item_before_waiting(tmp_path, monkeypatch, agent):
    sheets = tmp_path / "sheets"
    sheets.mkdir()
    seen = []

    def answering_sleep(_seconds):
        _REAL_SLEEP(0.005)
        requests, answers = tmp_path / "perception" / "requests", tmp_path / "perception" / "answers"
        seen.append(len([path for path in requests.glob("*.json") if not (answers / path.name).exists()]))
        for request in requests.glob("*.json"):
            if not (answers / request.name).exists():
                (answers / request.name).write_text("ok")

    monkeypatch.setenv("PERCEPTION_WAIT_SECONDS", "30")
    monkeypatch.setattr(perception_provider.time, "sleep", answering_sleep)

    def stage(question):
        for n in range(3):
            try:
                perception_provider.visual_call(str(sheets / f"{question}{n}.png"), question, question, lambda: "")
            except perception_provider._Deferred:
                continue

    for question in ("roles", "label", "id"):
        for n in range(3):
            (sheets / f"{question}{n}.png").write_bytes(f"{question} {n}".encode())

    with perception_provider.CollectRequests() as batch:
        for question in ("roles", "label", "id"):
            stage(question)
            batch.flush()

    assert seen == [3, 3, 3], seen


def test_an_id_is_asked_only_for_a_structure_the_labels_leave_unnamed(tmp_path, monkeypatch, request, agent):
    from utils import measurement_evidence
    jobs = [{"page": 1, "name": ""}, {"page": 1, "name": ""}]
    seen = []

    def ask(task, mark):
        image = np.full((20, 20, 3), 255, dtype=np.uint8)
        image[8:12, 8:12] = (sum(map(ord, mark)) % 200, 0, 0)
        path = str(tmp_path / f"{task}_{mark}.png")
        cv2.imwrite(path, image)
        return perception_provider.visual_call(path, task, task, lambda: "")

    def evidence(id_jobs, audit_path=None):
        for n, job in enumerate(id_jobs):
            if not job["name"]:
                with contextlib.suppress(perception_provider._Deferred):
                    ask("roles", "page_1")
                with contextlib.suppress(perception_provider._Deferred):
                    ask("evidence", str(n))
                    job["name"] = "Compound 1" if n == 0 else ""

    def remaining(id_jobs, batch_size, audit_path):
        unnamed = [n for n, job in enumerate(id_jobs) if not job["name"]]
        for n in unnamed:
            with contextlib.suppress(perception_provider._Deferred):
                ask("id", str(n))
        return len(unnamed)

    monkeypatch.setattr(measurement_evidence, "review_structure_regions", evidence)
    monkeypatch.setattr(structure_parser, "_resolve_remaining_ids", remaining)
    _answer_in_the_background(seen.append, monkeypatch, request)

    assert structure_parser.resolve_structure_id_jobs(jobs) == 1
    assert seen == [["evidence", "evidence", "roles"], ["id"]]
