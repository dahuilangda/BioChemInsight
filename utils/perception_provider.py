"""Perception provider switch for the pipeline's vision calls.

``gemma`` (default) keeps the standalone behavior: vision calls go to
the configured model. ``agent`` reroutes them through a file protocol:
each call checks an answers directory first; on a miss the request
(prompt + rendered sheet) is written to a requests directory and a
``PerceptionPromptNeeded`` names it. The calling agent reads the
sheet with its own vision, writes the answer file, and re-runs — the
re-run then answers every call from files, no model involved.
"""
from __future__ import annotations

import json
import os
import shutil
import hashlib


class PerceptionPromptNeeded(RuntimeError):
    error_type = "perception_prompt_needed"

    def __init__(self, request_id: str, request_dir: str):
        super().__init__(
            f"perception request {request_id} awaits an answer in {request_dir}")
        self.request_id = request_id
        self.request_dir = request_dir


import contextvars
import threading

_DECLARED_PROVIDER: contextvars.ContextVar = contextvars.ContextVar(
    "declared_perception_provider", default="")
_CURRENT_TASK_ID: contextvars.ContextVar = contextvars.ContextVar(
    "perception_task_id", default="")
_PROVIDER_LOCK = threading.Lock()


def set_provider(mode: str) -> None:
    """Declare who answers perception calls for this context: the coding
    agent ('agent') or the configured vision model ('gemma'). The caller
    that owns the run is the only party that knows; nothing is sniffed."""
    mode = str(mode or "").strip().lower()
    if mode not in {"agent", "gemma", ""}:
        raise ValueError(f"unknown perception provider: {mode!r}")
    _DECLARED_PROVIDER.set(mode)


def set_task_id(task_id: str) -> None:
    _CURRENT_TASK_ID.set(str(task_id or ""))


def current_task_id() -> str:
    return _CURRENT_TASK_ID.get()


def provider() -> str:
    declared = _DECLARED_PROVIDER.get().strip().lower()
    if declared in {"agent", "gemma"}:
        return declared
    env = os.environ.get("PERCEPTION_PROVIDER", "").strip().lower()
    if env in {"agent", "gemma"}:
        return env
    return "gemma"


def request_dir() -> str:
    return os.environ.get("PERCEPTION_REQUEST_DIR") or os.path.join(
        os.sep, "tmp", "biocheminsight_perception_requests")


def _digest(prompt: str, image_path: str, context: dict | None = None) -> str:
    """Identity = task image + stable context. Prompt text is excluded:
    calls like extract_page_entities embed a per-pass ledger digest in
    the prompt, and the agent's answer about a page does not depend on
    it. The latest prompt text is stored in the request file."""
    stable_context = {
        key: value for key, value in (context or {}).items()
        if key not in {"attempt", "context_padding"}
    }
    payload = json.dumps({
        "image_sha256": _file_sha256(image_path),
        "context": stable_context,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def visual_call(image_path: str, prompt: str, task_name: str,
                gemma_callable, context: dict | None = None):
    """Route one vision call. agent mode answers from files or records
    the request; gemma mode delegates unchanged. Context (page numbers
    and the like) rides in the request file so the answering agent knows
    what it is looking at."""
    if provider() != "agent":
        return gemma_callable()
    base = request_dir()
    requests_dir = os.path.join(base, "requests")
    answers_dir = os.path.join(base, "answers")
    os.makedirs(requests_dir, exist_ok=True)
    os.makedirs(answers_dir, exist_ok=True)
    request_id = _digest(prompt, image_path, context)
    answer_path = os.path.join(answers_dir, f"{request_id}.json")
    if os.path.isfile(answer_path):
        with open(answer_path, "r", encoding="utf-8") as handle:
            return handle.read()
    request_path = os.path.join(requests_dir, f"{request_id}.json")
    if not os.path.isfile(request_path):
        sheet_copy = os.path.join(requests_dir, f"{request_id}.png")
        shutil.copyfile(image_path, sheet_copy)
        with open(request_path, "w", encoding="utf-8") as handle:
            json.dump({"request_id": request_id, "task_name": task_name,
                       "task_id": current_task_id(),
                       "prompt": prompt, "sheet": sheet_copy,
                       "context": context or {}},
                      handle, ensure_ascii=False, indent=1)
    raise PerceptionPromptNeeded(request_id, base)


_PENDING_CACHE: dict = {"stamp": None, "value": []}
_PENDING_CACHE_LOCK = threading.Lock()


def pending_requests() -> list[dict]:
    """Pending request records, cached on the requests-dir mtime so the
    task_status poll loop does not re-read thousands of files."""
    requests_dir = os.path.join(request_dir(), "requests")
    if not os.path.isdir(requests_dir):
        return []
    try:
        stamp = os.stat(requests_dir).st_mtime_ns
    except OSError:
        return []
    with _PENDING_CACHE_LOCK:
        if _PENDING_CACHE["stamp"] == stamp:
            return _PENDING_CACHE["value"]
    answered = set()
    answers_dir = os.path.join(request_dir(), "answers")
    if os.path.isdir(answers_dir):
        answered = {name.rsplit(".", 1)[0]
                    for name in os.listdir(answers_dir)
                    if name.endswith(".json")}
    out = []
    for name in sorted(os.listdir(requests_dir)):
        if not name.endswith(".json") or name.rsplit(".", 1)[0] in answered:
            continue
        try:
            with open(os.path.join(requests_dir, name), "r",
                      encoding="utf-8") as handle:
                out.append(json.load(handle))
        except (OSError, ValueError):
            continue
    with _PENDING_CACHE_LOCK:
        _PENDING_CACHE["stamp"] = stamp
        _PENDING_CACHE["value"] = out
    return out
