from __future__ import annotations

from collections.abc import Callable
import os
import time
from pathlib import Path
from typing import Any, Dict

import requests


class OcrJobError(RuntimeError):
    pass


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
    if set(by_page) == set(expected_pages):
        return [by_page[page] for page in expected_pages]
    # Service page numbering may be relative to the extracted range rather
    # than absolute; map by sorted position when the counts match.
    if len(numbers) == len(expected_pages):
        return markdowns
    raise ValueError(
        f'OCR response pages {numbers} do not match requested pages {expected_pages}')


def _page_image_maps(payload, expected_pages):
    pages = payload.get('pages') if isinstance(payload, dict) else None
    if not isinstance(pages, list):
        return {}
    by_page = {}
    for item in pages:
        if not isinstance(item, dict) or 'page_number' not in item:
            continue
        images = item.get('images')
        if not isinstance(images, dict) or not images:
            continue
        try:
            page = int(item['page_number'])
        except (TypeError, ValueError):
            continue
        by_page[page] = images
    if set(by_page) == set(expected_pages):
        return by_page
    if len(by_page) == len(expected_pages):
        # Relative numbering: pages arrive in order, map by sorted position.
        ordered = [images for _, images in sorted(by_page.items())]
        return dict(zip(sorted(expected_pages), ordered))
    return {}


def extract_page_images(payload, expected_pages, imgs_dir):
    """Decode the chart crops the service returned for these pages into
    *imgs_dir* and return {page: [relative paths]}; paths mirror the
    <img src="imgs/..."> refs already present in the page markdown."""
    import base64

    by_page = _page_image_maps(payload, expected_pages)
    if not by_page:
        return {}
    root = Path(imgs_dir)
    root.mkdir(parents=True, exist_ok=True)
    saved = {}
    for page, images in by_page.items():
        paths = []
        for name, encoded in images.items():
            safe = Path(name).name
            if not safe:
                raise ValueError('OCR response contains an unnamed image')
            target = root / safe
            target.write_bytes(base64.b64decode(encoded))
            paths.append(f'imgs/{safe}')
        saved[page] = paths
    return saved


def check_server_health(server_url: str, timeout: int = 10) -> bool:
    """Return *True* if the OCR service is reachable and Redis is connected."""
    try:
        response = requests.get(
            f"{server_url.rstrip('/')}/healthz",
            timeout=timeout,
        )
        if response.status_code != 200:
            return False
        payload = response.json()
        return str(payload.get("redis", "")).startswith("ok")
    except requests.RequestException:
        return False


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
    """Submit a PDF OCR job and block until the result is ready.

    Parameters
    ----------
    timeout_seconds
        Overall deadline for the job to reach *completed* status.
    submit_timeout
        Per-request HTTP timeout for the initial ``POST`` that uploads the
        PDF and enqueues the job.
    max_submit_retries
        Number of submit retries for connection failures, timeouts, and
        transient server responses. Polling retries within its own deadline.
    retry_backoff_seconds
        Base delay between submit retries; actual delay is
        ``retry_backoff_seconds * 2 ** attempt`` (with default ``max_submit_retries=2``:
        5 s at attempt 0, 10 s at attempt 1; the final attempt raises on failure).
    """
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
            break  # submit succeeded — exit retry loop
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
