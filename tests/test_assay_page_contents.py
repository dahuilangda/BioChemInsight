import activity_parser


def test_uncached_pages_are_read_through_the_ocr_client(monkeypatch, tmp_path):
    calls = []

    def fetch(pdf_file, pages, lang, server, **kwargs):
        calls.append((list(pages), kwargs))
        return {"predictions": [{"width": 100, "height": 100, "parsing_res_list": []}]}, [f"page {page}" for page in pages]

    monkeypatch.setattr(activity_parser, "fetch_page_markdowns", fetch)
    monkeypatch.setattr(activity_parser, "PADDLEOCR_SERVER_URL", "http://ocr")
    monkeypatch.setattr(activity_parser, "save_page_layouts", lambda *args, **kwargs: None)
    monkeypatch.setattr(activity_parser, "extract_page_images", lambda *args, **kwargs: ([], []))
    monkeypatch.setattr(activity_parser, "_get_cached_assay_page_contents", lambda key: None)
    monkeypatch.setattr(activity_parser, "file_sha256", lambda path: "digest")
    monkeypatch.setattr(activity_parser, "ASSAY_PAGE_TEXT_CACHE_MAX_PAGES", 0)

    pages = activity_parser.load_assay_page_contents("doc.pdf", 1, 3, tmp_path, page_list=[1, 2, 3])

    assert pages == ["page 1", "page 2", "page 3"]
    assert calls == [([1, 2, 3], {"document_key": "digest", "return_raw": True, "timeout_seconds": 600, "check_cancel": None})]
