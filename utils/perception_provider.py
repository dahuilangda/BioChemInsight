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
    record = None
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
    if _WAIT_ABORTED.is_set():
        # The run stops here, and is redone once every answer lands: the
        # request has to be on record for the agent to answer it.
        if record is not None:
            _write_record(request_path, record)
        raise PerceptionPromptNeeded(request_id, base)
    if _collecting():
        # The enclosing stage writes the request with those of its round,
        # images of a kind together on one sheet, before waiting for any.
        _COLLECTORS[threading.get_ident()]._note(request_id, base, task_name, record)
        raise _Deferred(request_id)
    if record is None:
        # Left by another run: this task waits for it too.
        _note_waiter(request_path)
    else:
        _write_record(request_path, record)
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
        if _answered(base, request_id):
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
                if _answered(base, request_id):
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

    Inside the block a call that needs an answer raises ``_Deferred``;
    the loop over candidates lets that exception skip the candidate and
    goes on with the next, so one pass gathers every request of the
    stage. ``flush`` writes them all, images of a kind together on one
    sheet, waits for them together, and the loop runs again with every
    answer in place.

        with collect_requests() as batch:
            for _ in range(ROUNDS):
                run_stage()            # lets _Deferred skip a candidate
                if not batch.flush():
                    break

    Work done in threads goes through ``propagate`` to join the collection.
    """

    def __init__(self):
        self._requests: list = []

    def _note(self, request_id: str, base: str, task_name: str, record) -> None:
        self._requests.append((request_id, base, task_name, record))

    def __enter__(self):
        _COLLECTORS[threading.get_ident()] = self
        return self

    def __exit__(self, exc_type, exc, tb):
        _COLLECTORS.pop(threading.get_ident(), None)
        return False

    def flush(self) -> bool:
        """Write and wait for the requests noted so far. False when there
        were none, which is the stage's sign that every answer is already
        in place."""
        requests, self._requests = self._requests, []
        _ask(requests)
        wait_for_answers([request[:3] for request in requests])
        return bool(requests)


# Question types whose images are answered several to a sheet. The value
# says what is cut out of a request's image before it is placed there.
_MERGE_TYPES = {
    'classify_structure_candidate': None,
    'local_structure_evidence': None,
    'review_structure_box_completeness': 'red_box',
}

# A sheet stays under these, or the answering agent's reader scales it
# down and its small prints go first.
_SHEET_WIDTH = 1400
_SHEET_HEIGHT = 1500
_SHEET_BAND = 44
_SHEET_GAP = 24


def _ask(requests) -> None:
    """Write a round's requests: images of a kind that share a sheet go on
    one, the others are asked one by one."""
    records = {}
    for request_id, base, task_name, record in requests:
        if request_id in records:
            continue
        write = record is not None
        if record is None:
            # Left by another run: this task waits for it too.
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
            # An image that cannot be read leaves its request as it is.
            pass
    # The sheets go first: an image is listed on its own only while no
    # sheet holds it.
    for base, record in written:
        _write_record(_request_path(base, record["request_id"]), record)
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


def _answered(base: str, request_id: str) -> bool:
    return os.path.isfile(os.path.join(base, "answers", f"{request_id}.json"))


def _stored_record(base: str, request_id: str):
    try:
        with open(_request_path(base, request_id), "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _drop_sheet(base: str, merged_id: str) -> None:
    """Remove a sheet of an earlier round that was never answered. Each of
    its images is answered by now, on a sheet again, or asked on its own."""
    if _answered(base, merged_id):
        return
    for stale in (f"{merged_id}.json", f"{merged_id}.png"):
        try:
            os.unlink(os.path.join(base, "requests", stale))
        except OSError:
            pass


def _sheet_records(base, task_name, member_ids, records):
    """One record per sheet in place of the given requests, their images
    laid out on it side by side."""
    from PIL import Image

    members = []
    for request_id in member_ids:
        record = records[request_id][2]
        if record.get("extra_sheets") or record.get("response_schema") or not record.get("sheet"):
            continue
        image = Image.open(record["sheet"]).convert("RGB")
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
            # Alone on its sheet, an image is asked as it was.
            continue
        numbered = [(number, members[index], x, y)
                    for number, (index, x, y) in enumerate(places, 1)]
        merged_id = _merged_id(task_name, numbered)
        sheet = os.path.join(base, "requests", f"{merged_id}.png")
        _render_sheet(numbered, sheet)
        out.append({
            "request_id": merged_id, "task_name": task_name,
            "task_id": current_task_id(), "prompt": _merged_prompt(numbered),
            "sheet": sheet,
            "members": [{"number": number, "request_id": member["request_id"],
                         **({"rejected_answers": member["rejected"]} if member["rejected"] else {})}
                        for number, member, _, _ in numbered],
        })
    return out


def _merged_id(task_name, numbered) -> str:
    """Identity of a sheet: its images, and how many replies of the agent's
    were rejected for each, so that an image asked again gets a new sheet."""
    members = [[member["request_id"], len(member["rejected"])] for _, member, _, _ in numbered]
    return hashlib.sha256(json.dumps([task_name, members]).encode()).hexdigest()[:24]


def _merged_prompt(numbered) -> str:
    """One question for the sheet. What the images' questions share is
    asked once; what one adds is listed under its number. An image alone
    on its sheet is asked its own question as it is."""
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
    """The part of a page around its red rectangle, with a margin for what
    is drawn next to the box. None when the page holds no such rectangle."""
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
    # A rectangle lines its bounding box: most of each edge is red.
    edges = (red[top, left:right + 1], red[bottom, left:right + 1],
             red[top:bottom + 1, left], red[top:bottom + 1, right])
    if min(edge.mean() for edge in edges) < 0.5:
        return None
    margin = int(min(200, max(80, 0.6 * max(right - left, bottom - top))))
    return image.crop((max(0, left - margin), max(0, top - margin),
                       min(image.width, right + margin), min(image.height, bottom + margin)))


def _place_on_sheets(sizes):
    """Rows of images on sheets that stay within the sheet's size, the
    tallest first so that a row holds images of one height. Returns each
    sheet's images as (index, x, y), y being the top of the image's band."""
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
    try:
        with open(request_path, "r", encoding="utf-8") as handle:
            record = json.load(handle)
        if _joins_waiters(record):
            _write_record(request_path, record)
    except (OSError, ValueError):
        pass


def _joins_waiters(record: dict) -> bool:
    """Add the current task to a request's waiters. False when it already
    waits on the request or when there is no current task."""
    task_id = current_task_id()
    if not task_id or waits_for(record, task_id):
        return False
    record["waiting_task_ids"] = [*(record.get("waiting_task_ids") or []), task_id]
    return True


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
                    response_schema=None, task_name, context=None):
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
            request_id = _digest(prompt, image_path, context, extra_image_paths,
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
            # Answered image by image before the sheet could be: the sheet
            # has nothing left to ask.
            for stale in (name, name[:-5] + ".png"):
                try:
                    os.unlink(os.path.join(requests_dir, stale))
                except OSError:
                    pass
            continue
        if record.get("merged_into") in on_sheets:
            continue
        out.append(record)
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


def _answer_problem(task_name, submitted, *, an_object=False) -> str:
    """What a reply lacks against the task's output contract."""
    if not isinstance(submitted, dict):
        return f"answer for {task_name} must be a JSON object" if an_object else ""
    missing = _required_keys(task_name) - set(submitted)
    return f"answer for {task_name} missing required keys {sorted(missing)}" if missing else ""


def _split_answer(record, answer, contract):
    """The answers a sheet's reply holds for its images, as (id, text), and
    what is wrong with the reply if it cannot be split."""
    try:
        submitted = json.loads(answer)
    except ValueError:
        submitted = None
    members = record["members"]
    if not isinstance(submitted, dict):
        return [], "answer must be a JSON object keyed by the image number"
    if len(members) == 1 and "1" not in submitted:
        # An image alone on its sheet is answered as any request is.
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


def store_answer(request_id: str, answer: str, *, contract: bool = False) -> dict:
    """Validate and write one answer. A sheet's answer names each of its
    images and is written as one answer per image. With ``contract`` the
    reply must be the JSON object the task's output contract asks for, of
    each image for a sheet. Returns {"ok": True, "answered", "request"} or
    {"error", "status"}."""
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
    writes = [(safe, answer)]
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
        problem = _answer_problem(request.get("task_name", ""), submitted)
        if problem:
            return {"error": problem, "status": 422}
    answers_dir = os.path.join(base, "answers")
    os.makedirs(answers_dir, exist_ok=True)
    for name, text in writes:
        tmp = os.path.join(answers_dir, f".{name}.tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, os.path.join(answers_dir, f"{name}.json"))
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
