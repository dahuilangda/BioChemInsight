import pytest
import requests

import activity_parser


@pytest.fixture
def loader(monkeypatch, tmp_path):
    calls, delays, images = [], [], []

    def install(fetch, **overrides):
        monkeypatch.setattr(activity_parser, "fetch_page_markdowns", lambda *args, **kwargs: fetch(calls, *args, **kwargs))
        monkeypatch.setattr(activity_parser, "PADDLEOCR_SERVER_URL", "http://ocr")
        monkeypatch.setattr(activity_parser, "save_page_layouts", lambda *args, **kwargs: None)
        monkeypatch.setattr(activity_parser, "extract_page_images", lambda *args, **kwargs: (images.append(list(args[1])) or ["97"], []))
        monkeypatch.setattr(activity_parser, "_get_cached_assay_page_contents", lambda key: None)
        monkeypatch.setattr(activity_parser, "file_sha256", lambda path: "digest")
        monkeypatch.setattr(activity_parser, "wait_for_ocr_retry", lambda delay, check_cancel: delays.append(delay))
        for name, value in {"ASSAY_PAGE_TEXT_CACHE_MAX_PAGES": 0, "ASSAY_OCR_SINGLE_PAGE_RETRY_DELAY_SECONDS": 20, **overrides}.items():
            monkeypatch.setattr(activity_parser, name, value)

    def load(pages, **kwargs):
        contents = activity_parser.load_assay_page_contents("doc.pdf", pages[0], pages[-1], tmp_path, page_list=pages, **kwargs)
        return contents, calls, delays, images

    return install, load


def _markdown(calls, pdf_file, pages, lang, server, **kwargs):
    calls.append(list(pages))
    return {"predictions": []}, [f"page {page}" for page in pages]


def test_uncached_pages_are_read_through_the_ocr_client(loader):
    install, load = loader
    seen = {}

    def fetch(calls, pdf_file, pages, lang, server, **kwargs):
        seen.update(kwargs)
        return _markdown(calls, pdf_file, pages, lang, server)

    install(fetch)
    pages, calls, delays, images = load([1, 2, 3])

    assert pages == ["page 1", "page 2", "page 3"]
    assert calls == [[1, 2, 3]] and delays == [] and images == [[1, 2, 3]]
    assert seen == {"document_key": "digest", "return_raw": True, "timeout_seconds": 600, "check_cancel": None}


def test_pages_are_read_in_consecutive_batches(loader):
    install, load = loader
    install(_markdown)

    pages, calls, delays, images = load([1, 2, 3, 5, 6])

    assert pages == ["page 1", "page 2", "page 3", "page 5", "page 6"]
    assert calls == [[1, 2, 3], [5, 6]] and images == [[1, 2, 3], [5, 6]]


def test_a_failed_batch_is_split_down_to_single_pages(loader):
    install, load = loader

    def fetch(calls, pdf_file, pages, lang, server, **kwargs):
        calls.append(list(pages))
        if pages == [1, 2, 3]:
            raise activity_parser.AssayOCRBatchError("empty markdown")
        return {"predictions": []}, [f"page {page}" for page in pages]

    install(fetch)
    pages, calls, delays, images = load([1, 2, 3])

    assert pages == ["page 1", "page 2", "page 3"]
    assert calls == [[1, 2, 3], [1], [2, 3]] and delays == []


def test_transport_failures_on_a_single_page_are_retried_with_backoff(loader):
    install, load = loader

    def fetch(calls, pdf_file, pages, lang, server, **kwargs):
        calls.append(list(pages))
        if pages in ([1, 2, 3], [2, 3]) or (pages == [2] and calls.count([2]) < 3):
            raise requests.ConnectionError("ocr server unavailable")
        return {"predictions": []}, [f"page {page}" for page in pages]

    install(fetch)
    pages, calls, delays, images = load([1, 2, 3])

    assert pages == ["page 1", "page 2", "page 3"]
    assert calls == [[1, 2, 3], [1], [2, 3], [2], [2], [2], [3]] and delays == [20, 40]


def test_unreadable_pages_raise_without_warnings(loader):
    install, load = loader

    def fetch(calls, pdf_file, pages, lang, server, **kwargs):
        raise requests.ConnectionError("ocr server unavailable")

    install(fetch, ASSAY_OCR_SINGLE_PAGE_RETRIES=0)
    with pytest.raises(activity_parser.AssayOCRPageError) as caught:
        load([1, 2])

    assert caught.value.failed_pages == {1: "ConnectionError", 2: "ConnectionError"}


def test_unreadable_pages_are_reported_when_warnings_are_collected(loader):
    install, load = loader

    def fetch(calls, pdf_file, pages, lang, server, **kwargs):
        calls.append(list(pages))
        if pages in ([1, 2, 3], [2, 3], [2]):
            raise activity_parser.AssayOCRBatchError("empty markdown")
        return {"predictions": []}, [f"page {page}" for page in pages]

    install(fetch)
    warnings = []
    pages, calls, delays, images = load([1, 2, 3], warnings=warnings)

    assert pages == ["page 1", "", "page 3"] and calls == [[1, 2, 3], [1], [2, 3], [2], [3]] and delays == []
    assert [(entry["page"], entry["error"]) for entry in warnings if entry["scope"] == "assay_ocr"] == [(2, "empty markdown")]
    assert len([entry for entry in warnings if entry["scope"] == "assay_page_images"]) == len(images)
