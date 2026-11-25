"""Perception provider switch for the pipeline's vision calls.

``gemma`` (default) keeps the standalone behavior: vision calls go to
the configured model. ``agent`` reroutes them through a file protocol:
each call checks an answers directory first; on a miss the request
(prompt + rendered sheet) is written to a requests directory and the
call blocks until the answering agent writes the answer file. It gives
up, raising ``PerceptionPromptNeeded``, only once the agent has stopped
asking about the task for ``PERCEPTION_WAIT_SECONDS``.
"""
from __future__ import annotations

import json
import os
import shutil
import hashlib
import threading
import time


class _ControlFlow(BaseException):
    """Base of the two signals that steer a run waiting for answers. Not an
    ``Exception``: the pipeline reports model failures through broad
    handlers all along the way, and a wait is not a failure."""

    def __str__(self) -> str:
        return self.args[0] if self.args else ""


class PerceptionPromptNeeded(_ControlFlow):
    error_type = "perception_prompt_needed"

    def __init__(self, request_id: str, request_dir: str):
        super().__init__(
            f"perception request {request_id} awaits an answer in {request_dir}")
        self.request_id = request_id
        self.request_dir = request_dir


class _Deferred(_ControlFlow):
    """A request was written and its wait is left to the enclosing stage."""

    def __init__(self, request_id: str):
        super().__init__(f"perception request {request_id} waits with its stage")
        self.request_id = request_id


_DECLARED_PROVIDER = ""
_CURRENT_TASK_ID = ""
_PROVIDER_LOCK = threading.Lock()


def set_provider(mode: str) -> None:
    """Declare who answers perception calls: the coding agent ('agent')
    or the configured vision model ('gemma'). The caller that owns the
    run is the only party that knows; nothing is sniffed. A module
    global is the right scope: one child process runs exactly one task,
    and plain globals propagate into worker threads where contextvars
    do not."""
    global _DECLARED_PROVIDER
    mode = str(mode or "").strip().lower()
    if mode not in {"agent", "gemma", ""}:
        raise ValueError(f"unknown perception provider: {mode!r}")
    with _PROVIDER_LOCK:
        _DECLARED_PROVIDER = mode


def set_task_id(task_id: str) -> None:
    global _CURRENT_TASK_ID
    with _PROVIDER_LOCK:
        _CURRENT_TASK_ID = str(task_id or "")
    with _SERVED_LOCK:
        _SERVED.clear()
    _WAIT_ABORTED.clear()


# Called when a call starts waiting for an answer and again when its answer
# lands, so the owner can publish the task as waiting and resume it. The
# third hook answers whether the agent is still asking about the task.
_BLOCK_HOOK = None
_UNBLOCK_HOOK = None
_READER_HOOK = None
_WAIT_ABORTED = threading.Event()


def set_wait_hooks(block, unblock, reader_present=None) -> None:
    global _BLOCK_HOOK, _UNBLOCK_HOOK, _READER_HOOK
    _BLOCK_HOOK, _UNBLOCK_HOOK, _READER_HOOK = block, unblock, reader_present


def abort_waits() -> None:
    """Give up every current and further wait of this run at once. One wait
    running out means the run stops and is redone once the answers land, so
    nothing else may block on the same missing answers."""
    _WAIT_ABORTED.set()


def _reader_present(task_id: str) -> bool:
    return _READER_HOOK is not None and bool(task_id) and bool(_READER_HOOK(task_id))


def current_task_id() -> str:
    with _PROVIDER_LOCK:
        return _CURRENT_TASK_ID


def provider() -> str:
    declared = _DECLARED_PROVIDER.strip().lower()
    if declared in {"agent", "gemma"}:
        return declared
    env = os.environ.get("PERCEPTION_PROVIDER", "").strip().lower()
    if env in {"agent", "gemma"}:
        return env
    return "gemma"


def resampling_enabled() -> bool:
    """Second-pass reviews exist to steady a small vision model. A coding
    agent is asked each question once and its first answer stands."""
    return provider() != "agent"


def sheet_layout(model_batch, model_columns):
    """Pages per contact sheet and columns, for whoever reads the sheet.

    A vision model takes a fixed-size input, so many small pages per sheet
    cost it one call. A coding agent reads the whole image and large sheets
    are scaled down until a page is too small to judge, so it gets fewer
    pages in fewer columns and each page keeps its pixels.
    """
    if provider() != "agent":
        return model_batch, model_columns
    override = os.environ.get("PERCEPTION_SHEET_PAGES", "").strip()
    try:
        pages = max(1, int(override))
    except ValueError:
        pages = 6
    return pages, min(2, model_columns)


def request_dir() -> str:
    return os.environ.get("PERCEPTION_REQUEST_DIR") or os.path.join(
        os.sep, "tmp", "biocheminsight_perception_requests")


# Per-thread record of time spent blocked on an answer, so a caller with a
# processing budget can leave the answering agent's time out of it.
_WAIT_TOTAL: dict[int, float] = {}
_WAIT_SINCE: dict[int, float] = {}
_WAIT_LOCK = threading.Lock()


def waited_seconds(ident) -> float:
    """Seconds the thread has waited for answers so far, the open wait included."""
    with _WAIT_LOCK:
        total = _WAIT_TOTAL.get(ident, 0.0)
        since = _WAIT_SINCE.get(ident)
    return total + (time.monotonic() - since if since is not None else 0.0)


def reset_wait_clock(ident=None) -> None:
    """Drop a thread's record. Thread idents are reused, so every owner
    clears its own record on entry and on exit."""
    with _WAIT_LOCK:
        ident = ident if ident is not None else threading.get_ident()
        _WAIT_TOTAL.pop(ident, None)
        _WAIT_SINCE.pop(ident, None)


def _wait_started() -> None:
    with _WAIT_LOCK:
        _WAIT_SINCE[threading.get_ident()] = time.monotonic()


def _wait_ended() -> None:
    ident = threading.get_ident()
    with _WAIT_LOCK:
        since = _WAIT_SINCE.pop(ident, None)
        if since is not None:
            _WAIT_TOTAL[ident] = _WAIT_TOTAL.get(ident, 0.0) + time.monotonic() - since


def _digest(prompt: str, image_path: str, context: dict | None = None,
            extra_image_paths: list | None = None,
            response_schema=None, task_name: str = "") -> str:
    """Identity = task semantics + images + stable context (+ schema for
    schema-bound calls). Prompt text is excluded: calls like
    extract_page_entities embed a per-pass ledger digest in the prompt,
    and the agent's answer about a page does not depend on it. The
    latest prompt text is stored in the request file. task_name is part
    of the identity: different tasks asking about the same image expect
    different answer contracts. task_id never enters the identity:
    identical calls from different tasks share one answer, and task
    attribution rides in the request record and the metering row
    instead."""
    stable_context = {
        key: value for key, value in (context or {}).items()
        if key not in {"attempt", "context_padding", "task_id"}
    }
    payload = {"task_name": task_name, "context": stable_context}
    if image_path:
        payload["image_sha256"] = _file_sha256(image_path)
    else:
        # A text question is its prompt: nothing else tells two apart.
        payload["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
    if extra_image_paths:
        payload["extra_image_sha256"] = [
            _file_sha256(path) for path in extra_image_paths]
    if response_schema is not None:
        payload["response_schema_sha256"] = hashlib.sha256(
            json.dumps(response_schema, sort_keys=True,
                       default=str).encode()).hexdigest()
    return hashlib.sha256(json.dumps(payload, sort_keys=True)
                          .encode()).hexdigest()[:24]


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def visual_call(image_path: str | None, prompt: str, task_name: str,
                gemma_callable, context: dict | None = None,
                image_paths: list | None = None,
                response_schema=None, about: dict | None = None):
    """Route one model call. agent mode answers from files or records the
    request; gemma mode delegates unchanged. With an image the request
    carries the sheet; without one it is a text question whose prompt is
    the whole request. ``context`` is part of the request's identity;
    ``about`` only tells the answering agent where the call comes from
    (page, scope) and never separates two identical calls. Multi-image
    calls pass the full list via ``image_paths`` (``image_path`` stays the
    primary sheet); schema-bound calls carry ``response_schema`` in the
    request file."""
    if provider() != "agent":
        return gemma_callable()
    base = request_dir()
    requests_dir = os.path.join(base, "requests")
    answers_dir = os.path.join(base, "answers")
    os.makedirs(requests_dir, exist_ok=True)
    os.makedirs(answers_dir, exist_ok=True)
    extras = [str(p) for p in (image_paths or []) if str(p) != str(image_path)]
    request_id = _digest(prompt, image_path, context, extras,
                         response_schema, task_name)
    answer_path = os.path.join(answers_dir, f"{request_id}.json")
    if os.path.isfile(answer_path):
        _meter_served(request_id, task_name, time.monotonic())
        with open(answer_path, "r", encoding="utf-8") as handle:
            return handle.read()
    request_path = os.path.join(requests_dir, f"{request_id}.json")
    if not os.path.isfile(request_path):
        record = {"request_id": request_id, "task_name": task_name,
                  "task_id": current_task_id(),
                  "prompt": prompt, "context": context or {}}
        if image_path:
            sheet_copy = os.path.join(requests_dir, f"{request_id}.png")
            shutil.copyfile(image_path, sheet_copy)
            record["sheet"] = sheet_copy
            extra_copies = []
            for i, path in enumerate(extras):
                suffix = os.path.splitext(path)[1] or ".png"
                copy_path = os.path.join(requests_dir,
                                         f"{request_id}_extra{i}{suffix}")
                shutil.copyfile(path, copy_path)
                extra_copies.append(copy_path)
            if extra_copies:
                record["extra_sheets"] = extra_copies
        if response_schema is not None:
            record["response_schema"] = response_schema
        if about:
            record["about"] = about
        # Two threads can reach the same request at once (the same drawing
        # on two crops, or two pages): the first record stands, the temp
        # name is each thread's own.
        tmp = f"{request_path}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=1, default=str)
        if not os.path.exists(request_path):
            os.replace(tmp, request_path)
            _records_changed()
        else:
            os.unlink(tmp)
    else:
        _note_waiter(request_path)
    if _WAIT_ABORTED.is_set():
        raise PerceptionPromptNeeded(request_id, base)
    if _collecting():
        # The enclosing stage gathers its requests before waiting for any.
        _COLLECTORS[threading.get_ident()]._note(request_id, base, task_name)
        raise _Deferred(request_id)
    return wait_for_answer(request_id, base, task_name)


def wait_for_answer(request_id: str, base: str, task_name: str = "") -> str:
    """Block until the answer of a written request lands, and return it."""
    wait_for_answers([(request_id, base, task_name)])
    with open(os.path.join(base, "answers", f"{request_id}.json"), "r",
              encoding="utf-8") as handle:
        return handle.read()


def wait_for_answers(requests) -> None:
    """Block until every answer of the written requests has landed.

    One window covers the whole set: it bounds the agent's silence, not
    the wait. While the agent keeps polling, the calls stay here and go
    on the moment the answers land. A request nobody answered stops the
    run with ``PerceptionPromptNeeded`` for that request.
    """
    waiting = {}
    started = time.monotonic()
    for request_id, base, task_name in requests:
        if os.path.isfile(os.path.join(base, "answers", f"{request_id}.json")):
            _meter_served(request_id, task_name, started)
        else:
            waiting[request_id] = (base, task_name)
    if not waiting:
        return
    if _BLOCK_HOOK is not None:
        _BLOCK_HOOK(current_task_id())
    wait_s = float(os.environ.get("PERCEPTION_WAIT_SECONDS", "60"))
    deadline = time.monotonic() + wait_s
    _wait_started()
    try:
        while True:
            for request_id in list(waiting):
                base, task_name = waiting[request_id]
                if os.path.isfile(os.path.join(base, "answers", f"{request_id}.json")):
                    _meter_served(request_id, task_name, started)
                    del waiting[request_id]
            if not waiting or not (time.monotonic() < deadline
                                   or _reader_present(current_task_id())):
                break
            time.sleep(0.5)
    finally:
        _wait_ended()
    if waiting:
        request_id, (base, task_name) = next(iter(waiting.items()))
        _meter_perception(task_name, False, started)
        raise PerceptionPromptNeeded(request_id, base)
    if _UNBLOCK_HOOK is not None:
        _UNBLOCK_HOOK(current_task_id())


_COLLECTORS: dict[int, "collect_requests"] = {}


def _collecting() -> bool:
    return threading.get_ident() in _COLLECTORS


def propagate(fn):
    """Wrap a function run in worker threads so it joins the calling
    thread's collection: its requests are gathered by the same stage."""
    collector = _COLLECTORS.get(threading.get_ident())

    def joined(*args, **kwargs):
        if collector is None:
            return fn(*args, **kwargs)
        ident = threading.get_ident()
        _COLLECTORS[ident] = collector
        try:
            return fn(*args, **kwargs)
        finally:
            _COLLECTORS.pop(ident, None)

    return joined


class collect_requests:
    """Gather the requests of a stage instead of waiting for each one.

    Inside the block a call that needs an answer writes its request and
    raises ``_Deferred``; the loop over candidates lets that exception skip
    the candidate and goes on with the next, so one pass writes every
    request of the stage. ``flush`` then waits for all of them together,
    and the loop runs again with every answer in place.

        with collect_requests() as batch:
            for _ in range(ROUNDS):
                run_stage()            # lets _Deferred skip a candidate
                if not batch.flush():
                    break

    Work done in threads goes through ``propagate`` to join the collection.
    """

    def __init__(self):
        self._requests: list = []

    def _note(self, request_id: str, base: str, task_name: str) -> None:
        self._requests.append((request_id, base, task_name))

    def __enter__(self):
        _COLLECTORS[threading.get_ident()] = self
        return self

    def __exit__(self, exc_type, exc, tb):
        _COLLECTORS.pop(threading.get_ident(), None)
        return False

    def flush(self) -> bool:
        """Wait for the requests written so far. False when there were none,
        which is the stage's sign that every answer is already in place."""
        requests, self._requests = self._requests, []
        wait_for_answers(requests)
        return bool(requests)


def text_call(prompt: str, task_name: str, context: dict | None = None,
               response_schema=None, about: dict | None = None) -> str:
    """One text question for the answering agent."""
    return visual_call(None, prompt, task_name, lambda: "", context=context,
                       response_schema=response_schema, about=about)


def waits_for(record: dict, task_id: str) -> bool:
    """Whether a request record is one the task is waiting to have answered."""
    return bool(task_id) and (
        record.get("task_id") == task_id
        or task_id in (record.get("waiting_task_ids") or []))


def _note_waiter(request_path: str) -> None:
    """Put the waiting task on a request another task wrote first. Identity
    ignores the task, so a request left unanswered by a cancelled run is the
    one the next run waits on; it must be shown to the next run's agent."""
    task_id = current_task_id()
    if not task_id:
        return
    try:
        with open(request_path, "r", encoding="utf-8") as handle:
            record = json.load(handle)
        if waits_for(record, task_id):
            return
        record["waiting_task_ids"] = [*(record.get("waiting_task_ids") or []), task_id]
        tmp = request_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=1, default=str)
        os.replace(tmp, request_path)
        _records_changed()
    except (OSError, ValueError):
        pass


def _meter_perception(task_name: str, answered: bool, started: float) -> None:
    """One metering row per blocking visual_call so the answering agent's
    consumption is visible in the same ledgers as every other call."""
    try:
        from utils.metering import record_model
        record_model(f"perception:{task_name}", "perception", answered,
                     attempts=1, elapsed_ms=int((time.monotonic() - started) * 1000),
                     provider="agent", task_id=current_task_id())
    except Exception:
        pass


# Requests whose answer this run has used already.
_SERVED: set = set()
_SERVED_LOCK = threading.Lock()


def _meter_served(request_id: str, task_name: str, started: float) -> None:
    """Count an answer the first time a run uses it. A stage asks in rounds
    and reads the earlier answers again in each, which is one answer of the
    agent's and not several."""
    with _SERVED_LOCK:
        first_use = request_id not in _SERVED
        _SERVED.add(request_id)
    if first_use:
        _meter_perception(task_name, True, started)


# How many times the answering agent is asked again in place after its
# reply broke the output contract.
REASK_LIMIT = 3


def reasking_parser(parse, *, prompt, image_path, extra_image_paths=None,
                    response_schema=None, task_name):
    """Wrap a response parser so a rejected agent answer gets another
    turn. The retry loop would only replay the same cached answer, so
    instead the rejected answer is deleted, the rejection reason is
    recorded on the request for the answering agent, and
    PerceptionPromptNeeded is raised with the real request id — the caller
    asks again and waits in place for the fresh answer. Non-agent providers
    fail over unchanged: their retry re-queries the model."""
    def wrapped(response_text):
        try:
            return parse(response_text)
        except Exception as exc:
            from utils.model_harness import ModelEvidenceError
            if isinstance(exc, ModelEvidenceError):
                # A well-formed reply that finds no evidence is an answer.
                raise
            if provider() != 'agent':
                raise
            request_id = _digest(prompt, image_path, None, extra_image_paths,
                                 response_schema, task_name)
            answers_dir = os.path.join(request_dir(), "answers")
            answer_path = os.path.join(answers_dir, f"{request_id}.json")
            if os.path.isfile(answer_path):
                os.remove(answer_path)
                # The next answer is a new one of the agent's, to be counted.
                with _SERVED_LOCK:
                    _SERVED.discard(request_id)
            record_path = os.path.join(request_dir(), "requests",
                                       f"{request_id}.json")
            if os.path.isfile(record_path):
                try:
                    with open(record_path, "r", encoding="utf-8") as handle:
                        record = json.load(handle)
                    rejected = record.get("rejected_answers") or []
                    rejected.append({"error": str(exc)[:300],
                                     "answer_preview": str(response_text)[:300]})
                    record["rejected_answers"] = rejected[-5:]
                    tmp = record_path + ".tmp"
                    with open(tmp, "w", encoding="utf-8") as handle:
                        json.dump(record, handle, ensure_ascii=False, indent=1)
                    os.replace(tmp, record_path)
                    _records_changed()
                except (OSError, ValueError):
                    pass
            raise PerceptionPromptNeeded(request_id, request_dir()) from exc
    return wrapped


_PENDING_CACHE: dict = {"stamp": None, "value": []}
_PENDING_CACHE_LOCK = threading.Lock()
_RECORD_EDITS = 0


def _records_changed() -> None:
    """Make the next listing re-read the request records: one of them was
    rewritten in place, which a coarse directory clock would not show."""
    global _RECORD_EDITS
    with _PENDING_CACHE_LOCK:
        _RECORD_EDITS += 1


def pending_requests() -> list[dict]:
    """Pending request records, cached on the requests-dir mtime so the
    task_status poll loop does not re-read thousands of files."""
    requests_dir = os.path.join(request_dir(), "requests")
    answers_dir = os.path.join(request_dir(), "answers")
    if not os.path.isdir(requests_dir):
        return []
    try:
        stamp = (os.stat(requests_dir).st_mtime_ns,
                 os.stat(answers_dir).st_mtime_ns if os.path.isdir(answers_dir) else 0,
                 _RECORD_EDITS)
    except OSError:
        return []
    with _PENDING_CACHE_LOCK:
        if _PENDING_CACHE["stamp"] == stamp:
            return _PENDING_CACHE["value"]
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


def _required_keys(task_name) -> set:
    """Keys the output contract of a task asks for."""
    try:
        from utils.llm_utils import VISION_MODEL_OUTPUT_SCHEMAS
        schema = VISION_MODEL_OUTPUT_SCHEMAS.get(task_name) or {}
        return set(schema.get("required_keys") or ())
    except Exception:
        return set()


def _answer_problem(task_name, submitted) -> str:
    """What a reply lacks against the task's output contract."""
    if not isinstance(submitted, dict):
        return ""
    missing = _required_keys(task_name) - set(submitted)
    return f"answer for {task_name} missing required keys {sorted(missing)}" if missing else ""


def store_answer(request_id: str, answer: str, *, contract: bool = False) -> dict:
    """Validate and write one answer. With ``contract`` the reply must be
    the JSON the task's output contract asks for. Returns {"ok": True,
    "answered", "request"} or {"error", "status"}."""
    base = request_dir()
    safe = "".join(c for c in request_id if c.isalnum())
    if not safe:
        return {"error": "invalid request id", "status": 422}
    request_path = os.path.join(base, "requests", f"{safe}.json")
    if not os.path.isfile(request_path):
        return {"error": "unknown request", "status": 404}
    if not str(answer or "").strip():
        return {"error": "answer is empty", "status": 422}
    with open(request_path, "r", encoding="utf-8") as handle:
        request = json.load(handle)
    if contract:
        try:
            submitted = json.loads(answer)
        except ValueError:
            return {"error": "answer must be JSON", "status": 422}
        problem = _answer_problem(request.get("task_name", ""), submitted)
        if problem:
            return {"error": problem, "status": 422}
    answers_dir = os.path.join(base, "answers")
    os.makedirs(answers_dir, exist_ok=True)
    tmp = os.path.join(answers_dir, f".{safe}.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(answer)
    os.replace(tmp, os.path.join(answers_dir, f"{safe}.json"))
    return {"ok": True, "answered": safe, "request": request}


def answer_request(request_id: str, answer: str) -> dict:
    """Write one answer and count what the request's task still waits for.
    Returns {"answered": id, "task_id", "pending"} or {"error": ...}."""
    outcome = store_answer(request_id, answer)
    if "error" in outcome:
        return outcome
    request = outcome["request"]
    remaining = [r for r in pending_requests()
                 if waits_for(r, str(request.get("task_id") or ""))]
    return {"answered": outcome["answered"], "task_id": request.get("task_id", ""),
            "pending": len(remaining)}
