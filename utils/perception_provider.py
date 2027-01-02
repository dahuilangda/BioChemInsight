from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from utils.file_utils import file_sha256


class _ControlFlow(BaseException):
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
    def __init__(self, request_id: str):
        super().__init__(f"perception request {request_id} waits with its stage")
        self.request_id = request_id


_DECLARED_PROVIDER = ""
_CURRENT_TASK_ID = ""
_CURRENT_CONNECTION = ""
_PAGE_REVIEW_LAYOUT = 1
_PROVIDER_LOCK = threading.Lock()


def set_provider(mode: str) -> None:
    global _DECLARED_PROVIDER
    mode = str(mode or "").strip().lower()
    if mode == "gemma":
        mode = "deployment"
    if mode not in {"agent", "deployment", ""}:
        raise ValueError(f"unknown perception provider: {mode!r}")
    with _PROVIDER_LOCK:
        _DECLARED_PROVIDER = mode


def set_task_id(task_id: str, *, connection: str = "", page_review_layout: int = 1) -> None:
    global _CURRENT_TASK_ID, _CURRENT_CONNECTION, _PAGE_REVIEW_LAYOUT
    with _PROVIDER_LOCK:
        _CURRENT_TASK_ID = str(task_id or "")
        _CURRENT_CONNECTION = connection
        _PAGE_REVIEW_LAYOUT = page_review_layout
    _WAIT_ABORTED.clear()


_BLOCK_HOOK = None
_UNBLOCK_HOOK = None
_WAIT_ABORTED = threading.Event()


def set_wait_hooks(block, unblock) -> None:
    global _BLOCK_HOOK, _UNBLOCK_HOOK
    _BLOCK_HOOK, _UNBLOCK_HOOK = block, unblock


def abort_waits() -> None:
    _WAIT_ABORTED.set()


def current_task_id() -> str:
    with _PROVIDER_LOCK:
        return _CURRENT_TASK_ID


def current_connection() -> str:
    with _PROVIDER_LOCK:
        return _CURRENT_CONNECTION


_DIRECT_DEPTH = ContextVar("direct_model_depth", default=0)


@contextmanager
def direct_model_scope():
    token = _DIRECT_DEPTH.set(_DIRECT_DEPTH.get() + 1)
    try:
        yield
    finally:
        _DIRECT_DEPTH.reset(token)


def provider() -> str:
    if _DIRECT_DEPTH.get():
        return "deployment"
    declared = _DECLARED_PROVIDER.strip().lower()
    if declared in {"agent", "deployment"}:
        return declared
    env = os.environ.get("PERCEPTION_PROVIDER", "").strip().lower()
    if env == "agent":
        return env
    return "deployment"


def resampling_enabled() -> bool:
    return provider() != "agent"


def sheet_layout(model_batch, model_columns):
    if provider() != "agent":
        return model_batch, model_columns
    override = os.environ.get("PERCEPTION_SHEET_PAGES", "").strip()
    try:
        pages = max(1, int(override))
    except ValueError:
        pages = 6
    return pages, min(2, model_columns)


def bounded_page_review() -> bool:
    return provider() == "agent" and _PAGE_REVIEW_LAYOUT == 2


def request_dir() -> str:
    return os.environ.get("PERCEPTION_REQUEST_DIR") or os.path.join(
        os.sep, "tmp", "biocheminsight_perception_requests")


_WAIT_TOTAL: dict[int, float] = {}
_WAIT_SINCE: dict[int, float] = {}
_WAIT_LOCK = threading.Lock()


def waited_seconds(ident) -> float:
    with _WAIT_LOCK:
        total = _WAIT_TOTAL.get(ident, 0.0)
        since = _WAIT_SINCE.get(ident)
    return total + (time.monotonic() - since if since is not None else 0.0)


def reset_wait_clock(ident=None) -> None:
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
    stable_context = {
        key: value for key, value in (context or {}).items()
        if key not in {"attempt", "context_padding", "task_id"}
    }
    payload = {"task_name": task_name, "context": stable_context,
               "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    if connection := current_connection():
        payload["connection"] = connection
    if image_path:
        payload["image_sha256"] = file_sha256(image_path)
    if extra_image_paths:
        payload["extra_image_sha256"] = [file_sha256(path) for path in extra_image_paths]
    if response_schema is not None:
        payload["response_schema_sha256"] = hashlib.sha256(
            json.dumps(response_schema, sort_keys=True,
                       default=str).encode()).hexdigest()
    return hashlib.sha256(json.dumps(payload, sort_keys=True)
                          .encode()).hexdigest()[:24]


def visual_call(image_path: str | None, prompt: str, task_name: str,
                deployment_call=None, context: dict | None = None,
                image_paths: list | None = None,
                response_schema=None, about: dict | None = None):
    if provider() != "agent":
        if deployment_call is None:
            raise RuntimeError("This perception request requires the coding agent")
        return deployment_call()
    base = request_dir()
    requests_dir = os.path.join(base, "requests")
    answers_dir = os.path.join(base, "answers")
    os.makedirs(requests_dir, exist_ok=True)
    os.makedirs(answers_dir, exist_ok=True)
    extras = [str(p) for p in (image_paths or []) if str(p) != str(image_path)]
    request_id = _digest(prompt, image_path, context, extras,
                         response_schema, task_name)
    answer_path = os.path.join(answers_dir, f"{request_id}.json")
    request_path = os.path.join(requests_dir, f"{request_id}.json")
    if os.path.isfile(answer_path):
        _meter_perception("served", request_id, task_name)
        with open(answer_path, "r", encoding="utf-8") as handle:
            return handle.read()
    record = None
    if not os.path.isfile(request_path):
        record = {"request_id": request_id, "task_name": task_name,
                  "task_id": current_task_id(),
                  "prompt": prompt, "context": context or {}, "created_at_ns": time.time_ns()}
        if connection := current_connection():
            record["connection"] = connection
        if image_path:
            _copy_file(image_path, os.path.join(requests_dir, f"{request_id}.png"))
            record["sheet"] = f"{request_id}.png"
            extra_copies = []
            for i, path in enumerate(extras):
                suffix = os.path.splitext(path)[1] or ".png"
                name = f"{request_id}_extra{i}{suffix}"
                _copy_file(path, os.path.join(requests_dir, name))
                extra_copies.append(name)
            if extra_copies:
                record["extra_sheets"] = extra_copies
        if response_schema is not None:
            record["response_schema"] = response_schema
        if about:
            record["about"] = about
    if record is not None:
        _meter_perception("issued", request_id, task_name, task_id=record.get("task_id") or "")
    if _WAIT_ABORTED.is_set():
        if record is not None:
            _write_record(request_path, record)
        raise PerceptionPromptNeeded(request_id, base)
    if _collecting():
        _COLLECTORS[threading.get_ident()]._note(request_id, base, task_name, record)
        raise _Deferred(request_id)
    if record is None:
        _note_waiter(request_path)
    else:
        _write_record(request_path, record)
    return wait_for_answer(request_id, base, task_name)


def _copy_file(source: str, destination: str) -> None:
    tmp = f"{destination}.{threading.get_ident()}.tmp"
    shutil.copyfile(source, tmp)
    os.replace(tmp, destination)


def wait_for_answer(request_id: str, base: str, task_name: str = "") -> str:
    wait_for_answers([(request_id, base, task_name)])
    try:
        with open(os.path.join(base, "answers", f"{request_id}.json"), "r",
                  encoding="utf-8") as handle:
            return handle.read()
    except FileNotFoundError:
        raise PerceptionPromptNeeded(request_id, base) from None


def _issued_ago(base: str, request_id: str) -> int | None:
    record = _stored_record(base, request_id)
    created = record.get("created_at_ns") if record else None
    return max(0, int((time.time_ns() - created) // 1_000_000)) if created else None


def wait_for_answers(requests) -> None:
    waiting = {}
    for request_id, base, task_name in requests:
        if _answered(base, request_id):
            _meter_perception("served", request_id, task_name)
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
                if _answered(base, request_id):
                    _meter_perception("answered", request_id, task_name, elapsed_ms=_issued_ago(base, request_id))
                    del waiting[request_id]
            if not waiting or time.monotonic() >= deadline or _WAIT_ABORTED.is_set():
                break
            time.sleep(0.5)
    finally:
        _wait_ended()
    for request_id, (base, task_name) in waiting.items():
        _meter_perception("unanswered", request_id, task_name, elapsed_ms=_issued_ago(base, request_id))
    if waiting:
        request_id, (base, task_name) = next(iter(waiting.items()))
        raise PerceptionPromptNeeded(request_id, base)
    if _UNBLOCK_HOOK is not None:
        _UNBLOCK_HOOK(current_task_id())


_COLLECTORS: dict[int, "CollectRequests"] = {}


def _collecting() -> bool:
    return threading.get_ident() in _COLLECTORS


def propagate(fn):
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


class CollectRequests:
    def __init__(self):
        self._requests: list = []
        self._outer = None

    def _note(self, request_id: str, base: str, task_name: str, record) -> None:
        self._requests.append((request_id, base, task_name, record))

    def __enter__(self):
        ident = threading.get_ident()
        self._outer = _COLLECTORS.get(ident)
        _COLLECTORS[ident] = self
        return self

    def __exit__(self, exc_type, exc, tb):
        ident = threading.get_ident()
        if self._outer is None:
            _COLLECTORS.pop(ident, None)
        else:
            _COLLECTORS[ident] = self._outer
        return False

    def flush(self) -> bool:
        requests, self._requests = self._requests, []
        _ask(requests)
        wait_for_answers([request[:3] for request in requests])
        return bool(requests)


_MERGE_TYPES = {
    'classify_structure_candidate': None,
    'local_structure_evidence': None,
    'review_structure_box_completeness': 'red_box',
}

_SHEET_WIDTH = 1400
_SHEET_HEIGHT = 1500
_SHEET_BAND = 44
_SHEET_GAP = 24


def _ask(requests) -> None:
    records = {}
    for request_id, base, task_name, record in requests:
        if request_id in records:
            continue
        write = record is not None
        if record is None:
            record = _stored_record(base, request_id)
            if record is None:
                continue
            write = _joins_waiters(record)
        records[request_id] = [base, task_name, record, write]
    kinds = {}
    for request_id, (base, task_name, _, _) in records.items():
        if task_name in _MERGE_TYPES and not _answered(base, request_id):
            kinds.setdefault((base, task_name), []).append(request_id)
    sheets, written = {}, []
    for (base, task_name), member_ids in kinds.items():
        try:
            for record in _sheet_records(base, task_name, member_ids, records):
                written.append((base, record))
                for member in record["members"]:
                    sheets[member["request_id"]] = record["request_id"]
        except (OSError, ValueError):
            pass
    for base, record in written:
        _write_record(_request_path(base, record["request_id"]), record)
        for member in record["members"]:
            _meter_perception("merged", member["request_id"], record.get("task_name", ""), task_id=record.get("task_id") or "")
    for request_id, (base, _, record, write) in records.items():
        earlier = record.get("merged_into")
        if request_id in sheets:
            record["merged_into"], write = sheets[request_id], True
        if write:
            _write_record(_request_path(base, request_id), record)
        if earlier and earlier != sheets.get(request_id):
            _drop_sheet(base, earlier)


def _request_path(base: str, request_id: str) -> str:
    return os.path.join(base, "requests", f"{request_id}.json")


def sheet_paths(record: dict) -> list[str]:
    directory = os.path.join(request_dir(), "requests")
    return [os.path.join(directory, os.path.basename(path))
            for path in (record.get("sheet"), *(record.get("extra_sheets") or [])) if path]


def _answered(base: str, request_id: str) -> bool:
    return os.path.isfile(os.path.join(base, "answers", f"{request_id}.json"))


def _stored_record(base: str, request_id: str):
    try:
        with open(_request_path(base, request_id), "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _drop_sheet(base: str, merged_id: str) -> None:
    if _answered(base, merged_id):
        return
    requests_dir = os.path.join(base, "requests")
    parent = _stored_record(base, merged_id)
    for member in (parent or {}).get("members") or []:
        record = _stored_record(base, member["request_id"])
        if record is not None and record.get("merged_into") == merged_id:
            record.pop("merged_into", None)
            _write_record(_request_path(base, member["request_id"]), record)
    for stale in (f"{merged_id}.json", f"{merged_id}.png"):
        try:
            os.unlink(os.path.join(requests_dir, stale))
        except OSError:
            pass


def _sheet_records(base, task_name, member_ids, records):
    from PIL import Image

    members = []
    for request_id in member_ids:
        record = records[request_id][2]
        if record.get("extra_sheets") or record.get("response_schema") or not record.get("sheet"):
            continue
        image = Image.open(sheet_paths(record)[0]).convert("RGB")
        if _MERGE_TYPES[task_name] == 'red_box':
            image = _red_box_crop(image)
            if image is None:
                continue
        members.append({"request_id": request_id, "image": image,
                        "prompt": record.get("prompt", ""),
                        "rejected": record.get("rejected_answers") or []})
    out = []
    for places in _place_on_sheets([(member["image"].width, member["image"].height)
                                    for member in members]):
        if len(places) == 1 and _MERGE_TYPES[task_name] != 'red_box':
            continue
        numbered = [(number, members[index], x, y)
                    for number, (index, x, y) in enumerate(places, 1)]
        merged_id = _merged_id(task_name, numbered)
        _render_sheet(numbered, os.path.join(base, "requests", f"{merged_id}.png"))
        out.append({
            "request_id": merged_id, "task_name": task_name,
            **({"connection": connection} if (connection := current_connection()) else {}),
            "task_id": current_task_id(), "prompt": _merged_prompt(numbered),
            "created_at_ns": time.time_ns(),
            "sheet": f"{merged_id}.png",
            "members": [{"number": number, "request_id": member["request_id"],
                         **({"rejected_answers": member["rejected"]} if member["rejected"] else {})}
                        for number, member, _, _ in numbered],
        })
    return out


def _merged_id(task_name, numbered) -> str:
    members = [[member["request_id"], len(member["rejected"])] for _, member, _, _ in numbered]
    return hashlib.sha256(json.dumps([task_name, members]).encode()).hexdigest()[:24]


def _merged_prompt(numbered) -> str:
    prompts = [member["prompt"] for _, member, _, _ in numbered]
    if len(numbered) == 1:
        text = [prompts[0]]
        for rejected in numbered[0][1]["rejected"][-2:]:
            text += ["", f'An earlier answer was rejected as "{rejected.get("error", "")}". '
                     "Answer it again."]
        return "\n".join(text)
    common = set(prompts[0].splitlines())
    for prompt in prompts[1:]:
        common &= set(prompt.splitlines())
    text = [
        f"This sheet holds {len(numbered)} images. Each is headed by a black band "
        "with its number in white; the bands are not part of the document.",
        "",
        "Read every image on its own and answer them together in one JSON object "
        "keyed by the number. Each value is the answer to the question below, "
        "asked of that image alone:",
        "{",
        ",\n".join(f'  "{number}": {{ ... }}' for number, _, _, _ in numbered),
        "}",
        "",
        "The question, asked of each image separately:",
        *(line for line in prompts[0].splitlines() if line in common),
    ]
    for number, member, _, _ in numbered:
        own = [line for line in member["prompt"].splitlines() if line not in common]
        if own:
            text += ["", f"Image {number} adds these lines to the question:", *own]
    for number, member, _, _ in numbered:
        for rejected in member["rejected"][-2:]:
            text += ["", f'Image {number}: an earlier answer was rejected as '
                     f'"{rejected.get("error", "")}". Answer it again.']
    return "\n".join(text)


def _red_box_crop(image):
    import numpy as np
    pixels = np.asarray(image.convert("RGB"))
    red = (pixels[..., 0] > 190) & (pixels[..., 1] < 90) & (pixels[..., 2] < 90)
    rows, columns = np.nonzero(red)
    if rows.size == 0:
        return None
    left, right = int(columns.min()), int(columns.max())
    top, bottom = int(rows.min()), int(rows.max())
    if right - left < 12 or bottom - top < 12:
        return None
    edges = (red[top, left:right + 1], red[bottom, left:right + 1],
             red[top:bottom + 1, left], red[top:bottom + 1, right])
    if min(edge.mean() for edge in edges) < 0.5:
        return None
    margin = int(min(200, max(80, 0.6 * max(right - left, bottom - top))))
    return image.crop((max(0, left - margin), max(0, top - margin),
                       min(image.width, right + margin), min(image.height, bottom + margin)))


def _place_on_sheets(sizes):
    rows = []
    for index in sorted(range(len(sizes)), key=lambda i: sizes[i][1], reverse=True):
        width = sizes[index][0]
        row = rows[-1] if rows else None
        if row and row["right"] + _SHEET_GAP + width <= _SHEET_WIDTH:
            x = row["right"] + _SHEET_GAP
        else:
            rows.append(row := {"places": [], "right": 0, "height": 0})
            x = 0
        row["places"].append((index, x))
        row["right"] = x + width
        row["height"] = max(row["height"], sizes[index][1])
    sheets, placed, bottom = [], [], 0
    for row in rows:
        height, gap = _SHEET_BAND + row["height"], _SHEET_GAP if placed else 0
        if placed and bottom + gap + height > _SHEET_HEIGHT:
            sheets.append(placed)
            placed, bottom, gap = [], 0, 0
        placed.extend((index, x, bottom + gap) for index, x in row["places"])
        bottom += gap + height
    if placed:
        sheets.append(placed)
    return sheets


_FONT = None


def _font():
    global _FONT
    if _FONT is None:
        from PIL import ImageFont
        try:
            _FONT = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        except Exception:
            _FONT = ImageFont.load_default()
    return _FONT


def _render_sheet(numbered, out_path) -> None:
    from PIL import Image, ImageDraw
    width = max(x + member["image"].width for _, member, x, _ in numbered)
    height = max(y + _SHEET_BAND + member["image"].height for _, member, _, y in numbered)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    for number, member, x, y in numbered:
        image = member["image"]
        draw.rectangle([x, y, x + max(image.width, 96), y + _SHEET_BAND], fill=(17, 17, 17))
        draw.text((x + 10, y + 7), f"#{number}", fill="white", font=_font())
        sheet.paste(image, (x, y + _SHEET_BAND))
    tmp = f"{out_path}.{threading.get_ident()}.tmp"
    sheet.save(tmp, format="PNG")
    os.replace(tmp, out_path)


def _write_record(path, record) -> None:
    tmp = f"{path}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, path)
    _records_changed()


def text_call(prompt: str, task_name: str, context: dict | None = None,
               response_schema=None, about: dict | None = None) -> str:
    return visual_call(None, prompt, task_name, context=context,
                       response_schema=response_schema, about=about)


def waits_for(record: dict, task_id: str) -> bool:
    return bool(task_id) and (
        record.get("task_id") == task_id
        or task_id in (record.get("waiting_task_ids") or []))


def _note_waiter(request_path: str) -> None:
    try:
        with open(request_path, "r", encoding="utf-8") as handle:
            record = json.load(handle)
        if _joins_waiters(record):
            _write_record(request_path, record)
    except (OSError, ValueError):
        pass


def _joins_waiters(record: dict) -> bool:
    task_id = current_task_id()
    if not task_id or waits_for(record, task_id):
        return False
    record["waiting_task_ids"] = [*(record.get("waiting_task_ids") or []), task_id]
    return True


def _meter_perception(event: str, request_id: str, task_name: str, **fields) -> None:
    try:
        from utils.metering import record_perception
        record_perception(event, request_id, task_name.removeprefix("perception:"), **fields)
    except Exception:
        pass


REASK_LIMIT = 3


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _release_request(request_id: str) -> None:
    base = request_dir()
    record = _stored_record(base, request_id)
    for path in sheet_paths(record) if record else []:
        if path:
            _unlink(path)


def forget_task(task_id: str) -> int:
    if not task_id.isalnum():
        return 0
    base = request_dir()
    requests_dir = os.path.join(base, "requests")
    answers_dir = Path(base) / "answers"
    removed = 0
    for name in os.listdir(requests_dir) if os.path.isdir(requests_dir) else []:
        if not name.endswith(".json"):
            continue
        record = _stored_record(base, name[:-5])
        if record is None or not waits_for(record, task_id):
            continue
        waiters = [other for other in (record.get("waiting_task_ids") or []) if other != task_id]
        if record.get("task_id") == task_id and not waiters:
            with _answer_lock(answers_dir, record):
                _unlink(_request_path(base, record["request_id"]))
                _unlink(str(answers_dir / name))
            for path in sheet_paths(record):
                _unlink(path)
            removed += 1
        elif waiters != (record.get("waiting_task_ids") or []):
            record["waiting_task_ids"] = waiters
            _write_record(_request_path(base, record["request_id"]), record)
    _records_changed()
    return removed


def reasking_parser(parse, *, prompt, image_path, extra_image_paths=None,
                    response_schema=None, task_name, context=None, max_rejections=None):
    def wrapped(response_text):
        try:
            parsed = parse(response_text)
        except Exception as exc:
            from utils.model_harness import (
                ModelEvidenceError, PerceptionAnswerLimitError)
            if isinstance(exc, ModelEvidenceError):
                raise
            if provider() != 'agent':
                raise
            if max_rejections is not None and not isinstance(exc, ValueError):
                raise
            request_id = _digest(prompt, image_path, context, extra_image_paths,
                                 response_schema, task_name)
            answers_dir = os.path.join(request_dir(), "answers")
            answer_path = os.path.join(answers_dir, f"{request_id}.json")
            record_path = os.path.join(request_dir(), "requests", f"{request_id}.json")
            if os.path.isfile(record_path):
                with open(record_path, encoding="utf-8") as handle:
                    record = json.load(handle)
                with _answer_lock(Path(answers_dir), record):
                    with open(record_path, encoding="utf-8") as handle:
                        record = json.load(handle)
                    if record.get("answer_limit_reached"):
                        raise PerceptionAnswerLimitError(record["rejected_answers"][-1]["error"]) from exc
                    rejected = record.get("rejected_answers") or []
                    rejected.append({"error": str(exc)[:300], "answer_preview": str(response_text)[:300]})
                    record["rejected_answers"] = rejected[-5:]
                    if max_rejections is not None:
                        count = record.get("invalid_answer_count", 0) + 1
                        record["invalid_answer_count"] = count
                        if count >= max_rejections:
                            record["answer_limit_reached"] = True
                            _write_record(record_path, record)
                            raise PerceptionAnswerLimitError(str(exc)) from exc
                    _write_record(record_path, record)
                    Path(answer_path).unlink(missing_ok=True)
            else:
                Path(answer_path).unlink(missing_ok=True)
            _meter_perception("reasked", request_id, task_name, detail=str(exc)[:200])
            raise PerceptionPromptNeeded(request_id, request_dir()) from exc
        _release_request(_digest(prompt, image_path, context, extra_image_paths, response_schema, task_name))
        return parsed
    return wrapped


_PENDING_CACHE: dict = {"stamp": None, "value": []}
_PENDING_CACHE_LOCK = threading.Lock()
_RECORD_EDITS = 0


def _records_changed() -> None:
    global _RECORD_EDITS
    with _PENDING_CACHE_LOCK:
        _RECORD_EDITS += 1


def pending_requests() -> list[dict]:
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
    records = []
    for name in sorted(os.listdir(requests_dir)):
        if not name.endswith(".json") or name.rsplit(".", 1)[0] in answered:
            continue
        try:
            with open(os.path.join(requests_dir, name), "r",
                      encoding="utf-8") as handle:
                records.append((name, json.load(handle)))
        except (OSError, ValueError):
            continue
    on_sheets = {record["request_id"] for _, record in records if record.get("members")}
    out = []
    for name, record in records:
        if record.get("members") and all(
                member["request_id"] in answered for member in record["members"]):
            with _answer_lock(Path(answers_dir), record):
                if not (Path(answers_dir) / name).exists():
                    (Path(requests_dir) / name).unlink(missing_ok=True)
                    (Path(requests_dir) / f"{record['request_id']}.png").unlink(missing_ok=True)
            continue
        if record.get("merged_into") in on_sheets:
            continue
        out.append(record)
    with _PENDING_CACHE_LOCK:
        _PENDING_CACHE["stamp"] = stamp
        _PENDING_CACHE["value"] = out
    return out


def _required_keys(task_name) -> set:
    try:
        from utils.llm_utils import VISION_MODEL_OUTPUT_SCHEMAS
        schema = VISION_MODEL_OUTPUT_SCHEMAS.get(task_name) or {}
        return set(schema.get("required_keys") or ())
    except Exception:
        return set()


def _answer_problem(task_name, submitted, *, an_object=False, schema=None) -> str:
    if schema:
        from jsonschema import Draft202012Validator

        error = next(Draft202012Validator(schema).iter_errors(submitted), None)
        if error:
            return f"{error.json_path}: {error.message}"[:500]
        if task_name == "read_measurement_table":
            from utils.measurement_evidence import parse_measurement_table

            try:
                parse_measurement_table(json.dumps(submitted), schema=schema)
            except ValueError as exc:
                return str(exc)
            return ""
    if task_name in {"extract_page_entities", "extract_sequence_table"}:
        from utils.model_harness import ModelContractError
        from utils.page_extractor import parse_page_entities, parse_sequence_entries

        parser = parse_page_entities if task_name == "extract_page_entities" else parse_sequence_entries
        try:
            key = "sequences" if task_name == "extract_page_entities" else "sequence_entries"
            fields = (schema or {}).get("properties", {}).get(key, {}).get("items", {}).get("properties", {})
            addresses = fields.get("source_id", {}).get("enum", [])
            parser(json.dumps(submitted, ensure_ascii=False), regions=dict.fromkeys(addresses))
        except ModelContractError as exc:
            return str(exc)
        return ""
    if not isinstance(submitted, dict):
        return f"answer for {task_name} must be a JSON object" if an_object else ""
    missing = _required_keys(task_name) - set(submitted)
    return f"answer for {task_name} missing required keys {sorted(missing)}" if missing else ""


def _split_answer(record, answer, contract):
    try:
        submitted = json.loads(answer)
    except ValueError:
        submitted = None
    members = record["members"]
    if not isinstance(submitted, dict):
        return [], "answer must be a JSON object keyed by the image number"
    if len(members) == 1 and "1" not in submitted:
        submitted = {"1": submitted}
    missing = [member["number"] for member in members
               if str(member["number"]) not in submitted]
    if missing:
        return [], f"answer is missing the images {missing}"
    task_name = record.get("task_name", "")
    for member in members:
        if contract:
            problem = _answer_problem(task_name, submitted[str(member["number"])],
                                       an_object=True)
            if problem:
                return [], f"image {member['number']}: {problem}"
    return [(member["request_id"], json.dumps(submitted[str(member["number"])],
                                             ensure_ascii=False, default=str))
            for member in members], ""


def request_record(request_id: str) -> dict | None:
    if not request_id.isascii() or not request_id.isalnum():
        return None
    path = os.path.join(request_dir(), "requests", f"{request_id}.json")
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return None


@contextmanager
def _answer_lock(answers_dir: Path, request: dict):
    answers_dir.mkdir(parents=True, exist_ok=True)
    lock_name = request.get("connection") or "standalone"
    with (answers_dir / f".{lock_name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _same_answer(saved: str, submitted: str, contract: bool) -> bool:
    if saved == submitted:
        return True
    if not contract:
        return False
    try:
        return json.loads(saved) == json.loads(submitted)
    except ValueError:
        return False


def store_answer(request_id: str, answer: str, *, contract: bool = False, task_id: str = "",
                 usage: dict | None = None, model: str = "", batch_id: str = "") -> dict:
    base = request_dir()
    request = request_record(request_id)
    if request is None or (task_id and not waits_for(request, task_id)) or (not task_id and request.get("connection")):
        return {"error": "unknown request", "status": 404}
    if not str(answer or "").strip():
        return {"error": "answer is empty", "status": 422}
    safe = request_id
    if contract and not request.get("response_schema"):
        try:
            json.loads(answer)
        except ValueError:
            from utils.model_harness import extract_json_content

            answer = extract_json_content(answer) or answer
    writes = []
    if request.get("members"):
        split, problem = _split_answer(request, answer, contract)
        if problem:
            return {"error": problem, "status": 422}
        writes += split
    elif contract:
        try:
            submitted = json.loads(answer)
        except ValueError:
            return {"error": "answer must be JSON", "status": 422}
        problem = _answer_problem(request.get("task_name", ""), submitted, schema=request.get("response_schema"))
        if problem:
            return {"error": problem, "status": 422}
    writes.append((safe, answer))
    answers_dir = Path(base) / "answers"
    with _answer_lock(answers_dir, request):
        pending = []
        for name, text in writes:
            destination = answers_dir / f"{name}.json"
            try:
                saved = destination.read_text(encoding="utf-8")
            except FileNotFoundError:
                pending.append((destination, text))
                continue
            if not _same_answer(saved, text, contract):
                return {"error": "A different answer has already been recorded", "status": 409}
        for destination, text in pending:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=answers_dir, delete=False) as handle:
                handle.write(text)
            try:
                os.replace(handle.name, destination)
            finally:
                Path(handle.name).unlink(missing_ok=True)
        _records_changed()
    now = time.time()
    for destination, _ in writes:
        member_id = Path(destination).stem
        member = _stored_record(base, member_id) or request
        created = member.get("created_at_ns") or request.get("created_at_ns")
        _meter_perception("answered", member_id, member.get("task_name", ""), task_id=member.get("task_id") or task_id,
                          elapsed_ms=max(0, int((now - created / 1e9) * 1000)) if created else None,
                          usage=usage, model=model, batch_id=batch_id)
    return {"ok": True, "answered": safe, "request": request}


def answer_request(request_id: str, answer: str) -> dict:
    outcome = store_answer(request_id, answer)
    if "error" in outcome:
        return outcome
    request = outcome["request"]
    remaining = [r for r in pending_requests()
                 if waits_for(r, str(request.get("task_id") or ""))]
    return {"answered": outcome["answered"], "task_id": request.get("task_id", ""),
            "pending": len(remaining)}
