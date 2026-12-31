import pytest
import requests

from utils import paddleocr_client
from utils.paddleocr_client import consecutive_batches, read_page_batches


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    delays = []
    monkeypatch.setattr(paddleocr_client, "wait_for_ocr_retry", lambda seconds, check_cancel=None: delays.append(seconds))
    return delays


def test_consecutive_batches_keep_order_and_split_on_gaps():
    assert consecutive_batches([1, 2, 3, 5, 6, 4], 3) == [[1, 2, 3], [5, 6], [4]]
    assert consecutive_batches([7, 7, 8], 2) == [[7], [7, 8]]
    assert consecutive_batches([], 3) == []
    assert consecutive_batches([1, 2], 0) == [[1], [2]]


def test_pages_are_requested_per_batch_and_reported_before_each_attempt():
    calls, attempts = [], []

    def request(batch):
        calls.append(list(batch))
        return [f"page {page}" for page in batch]

    contents, failures = read_page_batches([1, 2, 3, 5], request, batch_size=3, errors=(ValueError,), on_attempt=lambda *pages: attempts.append(pages))

    assert contents == {1: "page 1", 2: "page 2", 3: "page 3", 5: "page 5"} and failures == {}
    assert calls == [[1, 2, 3], [5]] and attempts == [(1, 3), (5, 5)]


def test_batch_retries_are_spent_before_splitting_and_halves_inherit_them(no_wait):
    calls = []

    def request(batch):
        calls.append(list(batch))
        raise requests.ConnectionError("ocr server unavailable")

    contents, failures = read_page_batches(
        [1, 2, 3], request, batch_size=3, errors=(requests.RequestException,), batch_retries=1, page_retries=1, backoff=5)

    assert contents == {} and sorted(failures) == [1, 2, 3]
    assert calls == [[1, 2, 3], [1, 2, 3], [1], [2, 3], [2], [3]] and no_wait == [5]


def test_non_retryable_failures_split_immediately_and_halves_keep_their_budget(no_wait):
    calls = []

    def request(batch):
        calls.append(list(batch))
        if batch == [1, 2, 3]:
            raise ValueError("page split mismatch")
        if calls.count([1]) == 1:
            raise requests.ConnectionError("ocr server unavailable")
        return [f"page {page}" for page in batch]

    contents, failures = read_page_batches(
        [1, 2, 3], request, batch_size=3, errors=(requests.RequestException, ValueError),
        batch_retries=1, page_retries=1, backoff=5, retryable=lambda exc: not isinstance(exc, ValueError))

    assert contents == {1: "page 1", 2: "page 2", 3: "page 3"} and failures == {}
    assert calls == [[1, 2, 3], [1], [1], [2, 3]] and no_wait == [5]


def test_failures_without_split_cover_every_page_of_the_batch():
    calls = []

    def request(batch):
        calls.append(list(batch))
        raise OSError("disk full")

    contents, failures = read_page_batches(
        [1, 2, 3], request, batch_size=3, errors=(OSError,), split=False)

    assert contents == {} and [type(failures[page]) for page in (1, 2, 3)] == [OSError] * 3
    assert calls == [[1, 2, 3]]


def test_single_page_retries_use_the_page_budget(no_wait):
    calls = []

    def request(batch):
        calls.append(list(batch))
        if batch == [2] and calls.count([2]) < 3:
            raise requests.Timeout("slow")
        return [f"page {page}" for page in batch]

    contents, failures = read_page_batches(
        [1, 2], request, batch_size=1, errors=(requests.RequestException,), page_retries=3, backoff=20)

    assert contents == {1: "page 1", 2: "page 2"} and failures == {}
    assert calls == [[1], [2], [2], [2]] and no_wait == [20, 40]


def test_cancellation_and_unlisted_errors_propagate():
    class Canceled(Exception):
        pass

    def cancel():
        raise Canceled()

    def request(batch):
        raise KeyError("not an OCR error")

    with pytest.raises(Canceled):
        read_page_batches([1], lambda batch: ["ok"], batch_size=1, errors=(ValueError,), check_cancel=cancel)
    with pytest.raises(KeyError):
        read_page_batches([1], request, batch_size=1, errors=(ValueError,))
