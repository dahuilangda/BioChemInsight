from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from typing import Any, Dict, List, Optional

import redis


TASK_KEY_PREFIX = os.getenv("TASK_KEY_PREFIX", "biocheminsight")
TERMINAL_STATUSES = frozenset({"completed", "failed", "canceled", "deleted"})


def create_redis_client(url: str, *, decode_responses: bool) -> redis.Redis:
    return redis.Redis.from_url(
        url, decode_responses=decode_responses,
        socket_connect_timeout=2, socket_timeout=5,
    )


_BACKFILL_SUMMARY_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  redis.call('SET', KEYS[2], ARGV[2])
end
"""


_NON_TERMINAL_MESSAGE_PREFIXES = (
    "Auto-detecting ",
    "Compiling ",
    "Detecting ",
    "Extracting ",
    "Loading ",
    "Merging ",
    "Post-processing ",
    "Preparing ",
    "Processing ",
)


def _looks_like_non_terminal_message(message: str) -> bool:
    return message.startswith(_NON_TERMINAL_MESSAGE_PREFIXES)


@dataclass
class Task:
    """Represents a long-running backend job."""

    id: str
    type: str
    status: str = "pending"
    progress: float = 0.0
    message: str = ""
    pdf_id: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    result_path: Optional[str] = None
    data: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    last_progress_at: Optional[str] = None
    archived_at: Optional[str] = None
    work_progress: Optional[Dict[str, Any]] = None

    def to_dict(self, include_data: bool = False) -> Dict[str, Any]:
        payload = asdict(self)
        status = str(payload.get("status") or "")
        if status == "completed":
            payload["progress"] = 1.0
        if status == "completed":
            message = str(payload.get("message") or "").strip()
            if not message or _looks_like_non_terminal_message(message):
                payload["message"] = "Completed"
        elif status == "canceled" and not str(payload.get("message") or "").strip():
            payload["message"] = "Canceled"
        if not include_data:
            payload.pop("data", None)
        payload["task_id"] = payload.pop("id")
        payload["created_at"] = self.created_at.isoformat()
        payload["updated_at"] = self.updated_at.isoformat()
        return payload


_TASK_STORAGE_FIELDS = {item.name for item in fields(Task)}


def _parse_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    return datetime.utcnow()


def _json_safe(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _task_to_storage(task: Task) -> str:
    payload = asdict(task)
    payload["created_at"] = task.created_at.isoformat()
    payload["updated_at"] = task.updated_at.isoformat()
    return json.dumps(_json_safe(payload), ensure_ascii=False)


def _task_from_storage(raw: str | bytes | Dict[str, Any]) -> Task:
    stored = raw if isinstance(raw, dict) else json.loads(raw)
    payload = {key: value for key, value in stored.items() if key in _TASK_STORAGE_FIELDS}
    payload["created_at"] = _parse_datetime(payload.get("created_at"))
    payload["updated_at"] = _parse_datetime(payload.get("updated_at"))
    return Task(**payload)


def _task_summary_payload(task: Task) -> Dict[str, Any]:
    status = str(task.status or "")
    progress = 1.0 if status in {"completed", "canceled"} else float(task.progress or 0.0)
    message = str(task.message or "").strip()
    if status == "completed" and (not message or _looks_like_non_terminal_message(message)):
        message = "Completed"
    elif status == "canceled" and not message:
        message = "Canceled"
    return {
        "task_id": task.id,
        "type": task.type,
        "status": status,
        "progress": progress,
        "message": message,
        "pdf_id": task.pdf_id,
        "result_path": task.result_path,
        "error": task.error,
        "params": {},
        "created_at": task.created_at.isoformat(),
        "updated_at": task.updated_at.isoformat(),
        "last_progress_at": task.last_progress_at,
        "archived_at": task.archived_at,
        "work_progress": task.work_progress,
        "connection": task.metadata.get("connection"),
        "browser_owner": task.metadata.get("browser_owner"),
        "review_task_id": task.metadata.get("review_task_id"),
    }


_TASK_SUMMARY_FIELDS = {
    "id",
    "type",
    "status",
    "progress",
    "message",
    "pdf_id",
    "result_path",
    "error",
    "created_at",
    "updated_at",
    "last_progress_at",
    "archived_at",
    "work_progress",
    "metadata",
}


def _skip_json_string(raw: str, index: int) -> int:
    index += 1
    while index < len(raw):
        char = raw[index]
        if char == "\\":
            index += 2
            continue
        if char == '"':
            return index + 1
        index += 1
    return index


def _skip_json_container(raw: str, index: int) -> int:
    stack = [raw[index]]
    index += 1
    in_string = False
    while index < len(raw) and stack:
        char = raw[index]
        if in_string:
            if char == "\\":
                index += 2
                continue
            if char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char == "}" and stack[-1] == "{":
            stack.pop()
        elif char == "]" and stack[-1] == "[":
            stack.pop()
        index += 1
    return index


def _skip_json_value(raw: str, index: int) -> int:
    while index < len(raw) and raw[index].isspace():
        index += 1
    if index >= len(raw):
        return index
    char = raw[index]
    if char == '"':
        return _skip_json_string(raw, index)
    if char in "{[":
        return _skip_json_container(raw, index)
    while index < len(raw) and raw[index] not in ",}":
        index += 1
    return index


def _task_summary_from_storage(raw: str | bytes | Dict[str, Any]) -> Dict[str, Any]:
    """Read list-view fields without decoding large params/data payloads."""
    if isinstance(raw, dict):
        payload = raw
    else:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        decoder = json.JSONDecoder()
        payload: Dict[str, Any] = {}
        index = text.find("{") + 1
        if index <= 0:
            raise ValueError("Invalid task JSON")
        while index < len(text):
            while index < len(text) and text[index].isspace():
                index += 1
            if index >= len(text) or text[index] == "}":
                break
            key, index = decoder.raw_decode(text, index)
            while index < len(text) and text[index].isspace():
                index += 1
            if index >= len(text) or text[index] != ":":
                raise ValueError("Invalid task JSON")
            index += 1
            while index < len(text) and text[index].isspace():
                index += 1
            if key in _TASK_SUMMARY_FIELDS:
                payload[key], index = decoder.raw_decode(text, index)
            else:
                index = _skip_json_value(text, index)
            while index < len(text) and text[index].isspace():
                index += 1
            if index < len(text) and text[index] == ",":
                index += 1

    status = str(payload.get("status") or "")
    message = str(payload.get("message") or "").strip()
    if status == "completed":
        payload["progress"] = 1.0
    if status == "completed" and (not message or _looks_like_non_terminal_message(message)):
        payload["message"] = "Completed"
    elif status == "canceled" and not message:
        payload["message"] = "Canceled"
    return {
        "task_id": str(payload.get("id") or ""),
        "type": str(payload.get("type") or ""),
        "status": status,
        "progress": float(payload.get("progress") or 0.0),
        "message": str(payload.get("message") or ""),
        "pdf_id": payload.get("pdf_id"),
        "result_path": payload.get("result_path"),
        "error": payload.get("error"),
        "params": {},
        "created_at": str(payload.get("created_at") or ""),
        "updated_at": str(payload.get("updated_at") or ""),
        "last_progress_at": payload.get("last_progress_at"),
        "archived_at": payload.get("archived_at"),
        "work_progress": payload.get("work_progress"),
        "connection": (payload.get("metadata") or {}).get("connection"),
        "browser_owner": (payload.get("metadata") or {}).get("browser_owner"),
        "review_task_id": (payload.get("metadata") or {}).get("review_task_id"),
    }


class RedisTaskManager:
    """Redis-backed task registry so task cards survive web/worker restarts."""

    def __init__(self, redis_url: str, key_prefix: str = TASK_KEY_PREFIX) -> None:
        self.redis_url = redis_url
        self.key_prefix = key_prefix
        self.redis = create_redis_client(redis_url, decode_responses=False)

    @property
    def index_key(self) -> str:
        return f"{self.key_prefix}:tasks:index"

    def task_key(self, task_id: str) -> str:
        return f"{self.key_prefix}:tasks:{task_id}"

    def task_summary_key(self, task_id: str) -> str:
        return f"{self.key_prefix}:tasks:{task_id}:summary"

    def create(
        self, task_type: str, pdf_id: Optional[str] = None, params: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None, *, transaction=None,
    ) -> Task:
        task = Task(id=uuid.uuid4().hex, type=task_type, pdf_id=pdf_id, params=params or {}, metadata=metadata or {})
        pipe = transaction if transaction is not None else self.redis.pipeline()
        pipe.set(self.task_key(task.id), _task_to_storage(task))
        pipe.set(self.task_summary_key(task.id), json.dumps(_task_summary_payload(task), ensure_ascii=False))
        pipe.zadd(self.index_key, {task.id: task.created_at.timestamp()})
        if transaction is None:
            pipe.execute()
        return task

    def get(self, task_id: str) -> Optional[Task]:
        raw = self.redis.get(self.task_key(task_id))
        if raw is None:
            return None
        return _task_from_storage(raw)

    def update(self, task_id: str, **fields: Any) -> Optional[Task]:
        task_key = self.task_key(task_id)
        summary_key = self.task_summary_key(task_id)
        while True:
            with self.redis.pipeline() as pipe:
                try:
                    pipe.watch(task_key)
                    raw = pipe.get(task_key)
                    if raw is None:
                        return None
                    task = _task_from_storage(raw)
                    requested_status = fields.get("status")
                    archiving = fields.get("archived_at") is not None
                    if archiving and (
                        fields.keys() != {"archived_at"} or task.archived_at is not None
                        or task.status not in TERMINAL_STATUSES
                    ):
                        return task
                    if task.status == "deleted":
                        return task
                    if requested_status == "deleted" and task.status in {"running", "pending", "awaiting_perception"}:
                        return task
                    if task.status == "canceled" and not archiving and requested_status not in {"canceled", "deleted"}:
                        return task
                    if task.status in {"completed", "failed"} and requested_status not in (None, "completed", "failed", "deleted"):
                        return task
                    previous_progress = task.progress
                    for key, value in fields.items():
                        if hasattr(task, key):
                            setattr(task, key, _json_safe(value))
                    if task.type == "full_pipeline" and task.status in {"running", "awaiting_perception"}:
                        task.progress = max(previous_progress, task.progress)
                    if not archiving and task.status in {"completed", "canceled", "failed"}:
                        task.progress = (previous_progress if task.type == "full_pipeline" and task.status != "completed" else 1.0)
                        task.work_progress = None
                    if not archiving:
                        task.updated_at = datetime.utcnow()
                    if task.status == "running" and task.progress > previous_progress:
                        task.last_progress_at = task.updated_at.isoformat()
                    pipe.multi()
                    pipe.set(task_key, _task_to_storage(task))
                    pipe.set(summary_key, json.dumps(_task_summary_payload(task), ensure_ascii=False))
                    pipe.execute()
                    return task
                except redis.exceptions.WatchError:
                    continue

    def list_summaries(self) -> List[Dict[str, Any]]:
        task_ids = self.redis.zrevrange(self.index_key, 0, -1)
        if not task_ids:
            return []
        normalized_ids = [raw_task_id.decode("utf-8") if isinstance(raw_task_id, bytes) else str(raw_task_id) for raw_task_id in task_ids]
        keys = [self.task_summary_key(task_id) for task_id in normalized_ids]
        summaries: List[Dict[str, Any]] = []
        missing_ids: List[str] = []
        for task_id, raw in zip(normalized_ids, self.redis.mget(keys)):
            if raw is None:
                missing_ids.append(task_id)
                continue
            try:
                summaries.append(json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw))
            except Exception:
                missing_ids.append(task_id)
        if missing_ids:
            pipe = self.redis.pipeline()
            for task_id in missing_ids:
                pipe.get(self.task_key(task_id))
            fallback_raw_items = pipe.execute()
            pipe = self.redis.pipeline()
            for task_id, raw in zip(missing_ids, fallback_raw_items):
                if raw is None:
                    continue
                try:
                    summary = _task_summary_from_storage(raw)
                except Exception:
                    summary = _task_summary_payload(_task_from_storage(raw))
                summaries.append(summary)
                pipe.eval(
                    _BACKFILL_SUMMARY_SCRIPT, 2, self.task_key(task_id), self.task_summary_key(task_id),
                    raw, json.dumps(summary, ensure_ascii=False),
                )
            pipe.execute()
        return summaries


def create_task_manager() -> RedisTaskManager:
    redis_url = os.getenv("REDIS_URL", "redis://redis:6379/0")
    return RedisTaskManager(redis_url)


    if task is None:
        raise KeyError(f"Task '{task_id}' not found")
    return task
