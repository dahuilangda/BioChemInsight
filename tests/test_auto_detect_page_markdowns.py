import os
from types import SimpleNamespace

import pytest
import requests

import pipeline
from utils import paddleocr_client


@pytest.fixture
def auto_detect(monkeypatch):
    calls, delays, events, uploaded = [], [], [], []

    def install(fetch, **overrides):
        monkeypatch.setattr(pipeline, "_constants", SimpleNamespace(PADDLEOCR_SERVER_URL="http://ocr"))
        monkeypatch.setattr(pipeline, "file_sha256", lambda path: "digest")
        monkeypatch.setattr(pipeline, "fetch_page_markdowns", lambda *args, **kwargs: fetch(calls, uploaded, *args, **kwargs))
        monkeypatch.setattr(pipeline, "_write_pdf_page_subset", lambda source, pages, target: open(target, "wb").close())
        monkeypatch.setattr(paddleocr_client, "wait_for_ocr_retry", lambda seconds, check_cancel=None: delays.append(seconds))
        for name, value in {"ASSAY_AUTO_DETECT_OCR_MAX_RETRIES": 1, "ASSAY_AUTO_DETECT_OCR_RETRY_BACKOFF_SECONDS": 5.0,
                            "ASSAY_AUTO_DETECT_OCR_TIMEOUT_SECONDS": 60, **overrides}.items():
            monkeypatch.setattr(pipeline, name, value)

    def load(pages, **kwargs):
        return pipeline.load_auto_detect_page_markdowns("doc.pdf", pages, progress_callback=events.append, **kwargs), calls, delays, events, uploaded

    return install, load


def _markdown(calls, uploaded, pdf_file, pages, lang, server, **kwargs):
    calls.append((list(pages), kwargs))
    uploaded.append((kwargs["upload_pdf"], os.path.exists(kwargs["upload_pdf"])))
    return {"predictions": []}, [f"page {page}" for page in pages]


def test_pages_are_ocr_ed_as_page_subsets_and_temp_files_removed(auto_detect):
    install, load = auto_detect
    install(_markdown)

    markdowns, calls, delays, events, uploaded = load([5, 6, 7, 10])

    assert markdowns == {5: "page 5", 6: "page 6", 7: "page 7", 10: "page 10"}
    assert [pages for pages, _ in calls] == [[5, 6, 7], [10]]
    assert [kwargs["request_pages"] for _, kwargs in calls] == [(1, 3), (1, 1)]
    assert [kwargs["page_number_offset"] for _, kwargs in calls] == [4, 9]
    assert all(exists for _, exists in uploaded) and not any(os.path.exists(path) for path, _ in uploaded)
    assert delays == [] and len([e for e in events if e.get("stage") == "ocr"]) == 5


def test_the_full_document_is_uploaded_when_page_subsets_are_disabled(auto_detect):
    install, load = auto_detect
    install(_markdown, ASSAY_AUTO_DETECT_OCR_SPLIT_PDF=False)

    _, calls, delays, events, uploaded = load([5, 6, 7])

    assert [(kwargs["upload_pdf"], kwargs["request_pages"], kwargs["page_number_offset"]) for _, kwargs in calls] == [("doc.pdf", (5, 7), 0)]


def test_persistent_failures_retry_then_split_then_yield_blank_pages(auto_detect):
    install, load = auto_detect
    calls = []

    def fetch(seen, uploaded, pdf_file, pages, lang, server, **kwargs):
        seen.append(list(pages))
        raise requests.ConnectionError("ocr server unavailable")

    install(fetch)
    markdowns, calls, delays, events, uploaded = load([1, 2, 3])

    assert markdowns == {1: "", 2: "", 3: ""}
    assert calls == [[1, 2, 3], [1, 2, 3], [1], [2, 3], [2], [3]] and delays == [5.0]


def test_split_retry_can_be_disabled(auto_detect):
    install, load = auto_detect

    def fetch(seen, uploaded, pdf_file, pages, lang, server, **kwargs):
        seen.append(list(pages))
        raise ValueError("page split mismatch")

    install(fetch, ASSAY_AUTO_DETECT_OCR_SPLIT_RETRY_ENABLED=False)
    markdowns, calls, delays, events, uploaded = load([1, 2, 3])

    assert markdowns == {1: "", 2: "", 3: ""} and calls == [[1, 2, 3]]


def test_groups_run_concurrently_and_merge(auto_detect):
    install, load = auto_detect
    install(_markdown, ASSAY_AUTO_DETECT_OCR_CONCURRENCY=2)

    markdowns, calls, delays, events, uploaded = load([1, 2, 5, 6])

    assert markdowns == {1: "page 1", 2: "page 2", 5: "page 5", 6: "page 6"}
    assert sorted(pages for pages, _ in calls) == [[1, 2], [5, 6]]
