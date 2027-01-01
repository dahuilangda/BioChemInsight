from __future__ import annotations

from collections.abc import Callable
import os
import time
from pathlib import Path
from typing import Any, Dict

import requests


class OcrJobError(RuntimeError):
    pass


class OcrPageSplitError(ValueError):
    pass


def fetch_page_markdowns(pdf_file, pages, lang, server_url, *, document_key, return_raw, upload_pdf=None,
                         request_pages=None, page_number_offset=0, timeout_seconds=600, check_cancel=None):
    start, end = request_pages or (pages[0], pages[-1])
    payload = request_pdf_to_markdown(
        upload_pdf or pdf_file, start, end, lang, return_raw, server_url, document_key=document_key,
        page_number_offset=page_number_offset, timeout_seconds=timeout_seconds, check_cancel=check_cancel)
    content_list = extract_page_markdowns(payload, pages)
    if len(content_list) != len(pages):
        raise OcrPageSplitError(
            f"PaddleOCR page split mismatch for pages {pages[0]}-{pages[-1]}: "
            f"expected {len(pages)}, got {len(content_list)}.")
    return payload, content_list


def consecutive_batches(pages, size):
    size = max(1, int(size or 1))
    batches, batch = [], []
    for page in pages:
        if batch and (len(batch) == size or page != batch[-1] + 1):
            batches.append(batch)
            batch = []
        batch.append(page)
    return [*batches, batch] if batch else batches


def read_page_batches(pages, request, *, batch_size, errors, on_attempt=None, batch_retries=0, page_retries=0,
                      backoff=0, retryable=lambda exc: True, split=True, check_cancel=None):
    contents, failures = {}, {}
    queue = [(batch, 0) for batch in consecutive_batches(pages, batch_size)]
    while queue:
        batch, spent = queue[0]
        queue = queue[1:]
        first, last = batch[0], batch[-1]
        label = f"pages {first}-{last}" if len(batch) > 1 else f"page {first}"
        if check_cancel:
            check_cancel()
        if on_attempt:
            on_attempt(first, last)
        try:
            contents.update(zip(batch, request(batch)))
        except errors as exc:
            budget = batch_retries if len(batch) > 1 else page_retries
            if retryable(exc) and spent < budget:
                delay = backoff * (spent + 1)
                print(f"Warning: PaddleOCR failed for {label} ({type(exc).__name__}: {exc}); "
                      f"retrying in {delay:g}s (attempt {spent + 2}/{budget + 1})...")
                wait_for_ocr_retry(delay, check_cancel)
                queue.insert(0, (batch, spent + 1))
            elif len(batch) > 1 and split:
                midpoint = max(1, len(batch) // 2)
                left, right = batch[:midpoint], batch[midpoint:]
                print(f"Warning: PaddleOCR failed for {label} ({type(exc).__name__}); "
                      f"retrying as {left[0]}-{left[-1]} and {right[0]}-{right[-1]}.")
                queue[:0] = [(left, spent), (right, spent)]
            else:
                failures.update({page: exc for page in batch})
                print(f"Warning: PaddleOCR could not read {label} ({type(exc).__name__}: {exc}).")
    return contents, failures


def extract_page_markdowns(payload, expected_pages):
    if not isinstance(payload, dict):
        return []
    pages = payload.get('pages')
    direct = payload.get('page_markdowns')
    numbers = payload.get('page_numbers')
    if isinstance(pages, list) and any(isinstance(item, dict) and 'page_number' in item for item in pages):
        if any(not isinstance(item, dict) or 'page_number' not in item for item in pages):
            raise ValueError('OCR response contains unnumbered pages')
        numbers = [item['page_number'] for item in pages]
        direct = [item.get('markdown') for item in pages]
    elif not isinstance(direct, list) and isinstance(pages, list):
        direct = [item.get('markdown') for item in pages if isinstance(item, dict)]
    if not isinstance(direct, list):
        return []
    markdowns = [str(item or '').strip() for item in direct]
    if numbers is None:
        return markdowns
    if not isinstance(numbers, list) or len(numbers) != len(markdowns):
        raise ValueError('OCR response page numbers do not match the page text count')
    try:
        by_page = {int(number): text for number, text in zip(numbers, markdowns)}
    except (TypeError, ValueError) as exc:
        raise ValueError('OCR response contains invalid page numbers') from exc
    if len(by_page) != len(numbers):
        raise ValueError(f'OCR response repeats page numbers: {numbers}')
    if set(by_page) == set(expected_pages):
        return [by_page[page] for page in expected_pages]
    if len(numbers) == len(expected_pages) and not (set(by_page) & set(expected_pages)):
        return markdowns
    raise ValueError(
        f'OCR response pages {numbers} do not match requested pages {expected_pages}')


def fetch_word_boxes(image_path, server_url, *, timeout_seconds=120):
    with open(image_path, "rb") as stream:
        response = requests.post(
            f"{server_url.rstrip('/')}/v1/image-words",
            files={"file": (Path(image_path).name or "page.png", stream, "application/octet-stream")},
            timeout=timeout_seconds,
        )
    response.raise_for_status()
    payload = response.json()
    texts, boxes = payload.get("texts"), payload.get("boxes")
    if not isinstance(texts, list) or not isinstance(boxes, list) or len(texts) != len(boxes):
        raise RuntimeError("PaddleOCR word boxes returned an invalid payload.")
    return {"texts": texts, "boxes": boxes}


def save_page_layouts(payload, expected_pages, output_dir):
    import json
    from pathlib import Path

    predictions = payload.get('raw_predictions')
    if not isinstance(predictions, list) or len(predictions) != len(expected_pages):
        return
    numbers = payload.get('page_numbers') or expected_pages
    if len(numbers) != len(predictions) or set(map(int, numbers)) != set(expected_pages):
        return
    directory = Path(output_dir) / 'assay_layout'
    directory.mkdir(exist_ok=True, parents=True)
    for number, prediction in zip(numbers, predictions):
        if isinstance(prediction, dict):
            layout = {key: prediction[key] for key in (
                'width', 'height', 'parsing_res_list', 'table_res_list'
            ) if key in prediction}
            (directory / f'{int(number)}.json').write_text(json.dumps(layout, ensure_ascii=False), encoding='utf-8')


def _page_image_maps(payload, expected_pages):
    pages = payload.get('pages') if isinstance(payload, dict) else None
    if not isinstance(pages, list):
        return {}
    numbered = {}
    for item in pages:
        if not isinstance(item, dict) or 'page_number' not in item:
            continue
        try:
            page = int(item['page_number'])
        except (TypeError, ValueError):
            continue
        numbered[page] = item.get('images') if isinstance(item.get('images'), dict) else {}
    if len(numbered) != len(pages):
        return {}
    if set(numbered) == set(expected_pages):
        return {p: i for p, i in numbered.items() if i}
    if not (set(numbered) & set(expected_pages)):
        ordered = [images for _, images in sorted(numbered.items())]
        mapped = dict(zip(sorted(expected_pages), ordered))
        return {p: i for p, i in mapped.items() if i}
    return {}


def extract_page_images(payload, expected_pages, imgs_dir):
    import base64
    import binascii

    by_page = _page_image_maps(payload, expected_pages)
    if not by_page:
        return {}, []
    root = Path(imgs_dir)
    root.mkdir(parents=True, exist_ok=True)
    saved = {}
    undecodable = []
    written = {}
    for page in sorted(by_page):
        paths = []
        for name, encoded in by_page[page].items():
            safe = Path(name).name
            if not safe:
                raise ValueError('OCR response contains an unnamed image')
            try:
                content = base64.b64decode(encoded, validate=True)
            except (binascii.Error, TypeError, ValueError):
                undecodable.append(f'page {page}: {safe}')
                continue
            target = root / safe
            previous = written.get(safe)
            if previous is not None and previous != content:
                raise ValueError(
                    f'image filename {safe!r} repeats across pages with '
                    'different content; page markdown refs would be ambiguous')
            written[safe] = content
            target.write_bytes(content)
            paths.append(f'imgs/{safe}')
        if paths:
            saved[page] = paths
    return saved, undecodable


def _get_job_status(server_url: str, job_id: str, timeout: float) -> Dict[str, Any]:
    response = requests.get(f"{server_url.rstrip('/')}/v1/jobs/{job_id}", timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError(f"PaddleOCR job {job_id} returned an invalid status payload.")
    return payload


def _get_job_result(server_url: str, job_id: str, timeout: float) -> Dict[str, Any]:
    response = requests.get(f"{server_url.rstrip('/')}/v1/jobs/{job_id}/result", timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError(f"PaddleOCR job {job_id} returned an invalid result payload.")
    return payload


def _is_transient_request_error(exc: requests.RequestException) -> bool:
    if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
        return True
    return (
        isinstance(exc, requests.HTTPError)
        and exc.response is not None
        and exc.response.status_code in {500, 502, 503, 504}
    )


def wait_for_ocr_retry(seconds: float, check_cancel: Callable[[], None] | None = None) -> None:
    if check_cancel is None:
        time.sleep(seconds)
        return
    deadline = time.monotonic() + seconds
    while (remaining := deadline - time.monotonic()) > 0:
        check_cancel()
        time.sleep(min(1.0, remaining))


def _wait_for_job_result(
    server_url: str,
    job_id: str,
    timeout_seconds: int,
    poll_interval_seconds: float = 2.0,
    *,
    check_cancel: Callable[[], None] | None = None,
) -> Dict[str, Any]:
    deadline = time.monotonic() + max(1, int(timeout_seconds))
    while (remaining := deadline - time.monotonic()) > 0:
        if check_cancel:
            check_cancel()
        try:
            payload = _get_job_status(server_url, job_id, timeout=min(30, remaining))
            status = str(payload.get("status") or "").lower()
            if status in {"failed", "canceled"}:
                raise OcrJobError(str(payload.get("error") or f"PaddleOCR job {job_id} {status}."))
            if status == "completed":
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if isinstance(payload.get("page_markdowns"), list) or isinstance(payload.get("pages"), list):
                    return payload
                result = _get_job_result(server_url, job_id, timeout=min(30, remaining))
                if time.monotonic() < deadline:
                    return result
        except requests.RequestException as exc:
            if not _is_transient_request_error(exc):
                raise
        remaining = deadline - time.monotonic()
        if remaining > 0:
            wait_for_ocr_retry(min(poll_interval_seconds, remaining), check_cancel)

    raise requests.Timeout(
        f"PaddleOCR job {job_id} did not complete within {int(timeout_seconds)}s."
    )


def request_pdf_to_markdown(
    pdf_file: str | os.PathLike[str],
    page_start: int,
    page_end: int,
    lang: str,
    return_raw: bool,
    server_url: str,
    *,
    document_key: str,
    page_number_offset: int = 0,
    timeout_seconds: int = 180,
    submit_timeout: int = 120,
    max_submit_retries: int = 2,
    retry_backoff_seconds: float = 5.0,
    check_cancel: Callable[[], None] | None = None,
) -> Dict[str, Any]:
    endpoint = f"{server_url.rstrip('/')}/v1/pdf-to-markdown"
    last_exc: Exception | None = None

    job_id: str | None = None
    for attempt in range(max(max_submit_retries, 0) + 1):
        if check_cancel:
            check_cancel()
        try:
            with open(pdf_file, "rb") as pdf_stream:
                response = requests.post(
                    endpoint,
                    files={
                        "file": (
                            Path(pdf_file).name or "document.pdf",
                            pdf_stream,
                            "application/pdf",
                        )
                    },
                    data={
                        "page_start": str(page_start),
                        "page_end": str(page_end),
                        "lang": lang,
                        "return_raw": "true" if return_raw else "false",
                        "document_key": document_key,
                        "page_number_offset": str(page_number_offset),
                    },
                    timeout=submit_timeout,
                )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise RuntimeError(
                    "PaddleOCR queue service returned an invalid submit payload."
                )
            job_id = str(payload.get("job_id") or "").strip()
            if not job_id:
                raise RuntimeError("PaddleOCR queue service did not return a job_id.")
            break
        except requests.RequestException as exc:
            if not _is_transient_request_error(exc):
                raise
            last_exc = exc
            if attempt < max(max_submit_retries, 0):
                wait = retry_backoff_seconds * (2 ** attempt)
                print(
                    f"PaddleOCR submit attempt {attempt + 1}/{max_submit_retries + 1} "
                    f"failed ({type(exc).__name__}: {exc}); retrying in {wait:.0f}s..."
                )
                wait_for_ocr_retry(wait, check_cancel)
                continue
            raise

    if job_id is None:
        raise last_exc if last_exc is not None else RuntimeError(
            "PaddleOCR submit failed without recording an exception."
        )

    return _wait_for_job_result(server_url, job_id, timeout_seconds, check_cancel=check_cancel)
