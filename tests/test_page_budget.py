import threading
import time

import cv2
import numpy as np

import structure_parser
from utils import perception_provider

_REAL_SLEEP = time.sleep


class _Detected:
    structures = [type("Item", (), {"image": np.full((20, 20, 3), 255, dtype=np.uint8),
                                    "bbox": (2, 2, 22, 22), "score": 0.9})()]
    masks = None


class _Recognizer:
    def detect_segments(self, page):
        return _Detected()


def _run_page(tmp_path, monkeypatch, budget, segment, per_segment=0):
    scanned = tmp_path / "page_3.png"
    cv2.imwrite(str(scanned), np.full((64, 64, 3), 255, dtype=np.uint8))
    segmented = tmp_path / "segment"
    segmented.mkdir()
    monkeypatch.setattr(structure_parser, "PAGE_PROCESSING_TIMEOUT", budget)
    monkeypatch.setattr(structure_parser, "PAGE_PER_SEGMENT_TIMEOUT", per_segment)
    monkeypatch.setattr(structure_parser, "write_highlight", lambda *args, **kwargs: None)
    monkeypatch.setattr(structure_parser, "process_segment", segment)
    failures = {}
    result = structure_parser.process_page(
        _Recognizer(), 3, str(scanned), str(segmented), str(tmp_path),
        timeout_page_log=failures)
    return result, failures


def test_page_budget_leaves_out_the_time_spent_waiting_for_an_answer(tmp_path, monkeypatch):
    def segment(*args, **kwargs):
        perception_provider._wait_started()
        try:
            _REAL_SLEEP(2.0)
        finally:
            perception_provider._wait_ended()
        return {"PAGE_NUM": 3, "SMILES": "C", "FILTERED_OUT": False}

    rows, filtered, _images, _info = _run_page(tmp_path, monkeypatch, 0.6, segment)[0]

    assert [row["SMILES"] for row in rows] == ["C"]
    assert filtered == []


def test_page_budget_grows_with_the_number_of_structures(tmp_path, monkeypatch):
    def segment(*args, **kwargs):
        _REAL_SLEEP(1.0)
        return {"PAGE_NUM": 3, "SMILES": "C", "FILTERED_OUT": False}

    result, failures = _run_page(tmp_path, monkeypatch, 0.6, segment, per_segment=15)

    assert [row["SMILES"] for row in result[0]] == ["C"]
    assert failures == {}


def test_page_budget_still_bounds_the_page_own_work(tmp_path, monkeypatch):
    def segment(*args, **kwargs):
        _REAL_SLEEP(1.0)
        return {"PAGE_NUM": 3, "SMILES": "C", "FILTERED_OUT": False}

    result, failures = _run_page(tmp_path, monkeypatch, 0.6, segment, per_segment=0)

    assert result == ([], [], [], [])
    assert failures == {3: {"page": 3, "error_type": "page_processing_timeout",
                            "structures_kept": 0, "structures_unreached": 1}}


def test_a_page_that_times_out_keeps_its_finished_structures(tmp_path, monkeypatch):
    structures = [type("Item", (), {"image": np.full((20, 20, 3), 255, dtype=np.uint8),
                                    "bbox": (2, 2, 22, 22), "score": 0.9}) for _ in range(3)]
    monkeypatch.setattr(_Detected, "structures", structures)
    done = []

    def segment(*args, **kwargs):
        if len(done) == 2:
            _REAL_SLEEP(3.0)
        done.append(1)
        return {"PAGE_NUM": 3, "SMILES": f"C{len(done)}", "FILTERED_OUT": False}

    result, failures = _run_page(tmp_path, monkeypatch, 0.3, segment, per_segment=0)

    assert [row["SMILES"] for row in result[0]] == ["C1", "C2"]
    assert len(result[2]) == 2 and [item[2] for item in result[3]] == [0, 1]
    assert failures == {3: {"page": 3, "error_type": "page_processing_timeout",
                            "structures_kept": 2, "structures_unreached": 1}}


def test_a_stop_is_not_counted_against_the_model_provider():
    from utils.model_harness import classify_exception

    assert classify_exception(structure_parser.PageProcessingStopped()) == "perception_wait"


def test_wait_clock_counts_finished_waits_and_the_open_one():
    seen = {}

    def worker():
        perception_provider.reset_wait_clock()
        perception_provider._wait_started()
        _REAL_SLEEP(0.05)
        perception_provider._wait_ended()
        seen["closed"] = perception_provider.waited_seconds(threading.get_ident())
        perception_provider._wait_started()
        seen["open"] = perception_provider.waited_seconds(threading.get_ident())
        perception_provider._wait_ended()
        perception_provider.reset_wait_clock()
        seen["reset"] = perception_provider.waited_seconds(threading.get_ident())

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()

    assert 0.04 <= seen["closed"] < 0.2
    assert seen["open"] >= seen["closed"]
    assert seen["reset"] == 0.0
