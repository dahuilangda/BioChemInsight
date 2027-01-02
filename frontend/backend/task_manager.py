from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from time import time
from typing import Any, Dict, List, Optional

from .task_database import TaskDatabase, task_database


TERMINAL_STATUSES = frozenset({"completed", "failed", "canceled", "deleted"})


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
    payload.pop("data", None)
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
        "email_recovery": bool(task.metadata.get("email_recovery")),
        "review_task_id": task.metadata.get("review_task_id"),
    }


def _user_summary_query(browser, token, linked):
    connections = ", ".join([":token", *(f":linked{index}" for index in range(len(linked)))])
    return f"""
        SELECT summary FROM tasks WHERE id IN (
            SELECT id FROM tasks WHERE json_extract(summary, '$.browser_owner') = :browser
            UNION
            SELECT id FROM tasks WHERE json_extract(summary, '$.connection') IN ({connections})
            UNION
            SELECT scope FROM task_credentials
            WHERE (kind IN ('mail_edit','browser_edit') AND digest = :browser AND expires_at > :now)
               OR (kind = 'mail_token' AND digest = :token)
        )
        ORDER BY created_at DESC, id DESC
    """, {"browser": browser, "token": token, "now": time(),
           **{f"linked{index}": value for index, value in enumerate(linked)}}


class TaskManager:
    def __init__(self, database: TaskDatabase):
        self.database = database

    def get(self, task_id: str, *, transaction=None) -> Optional[Task]:
        if transaction is None:
            with self.database.connect() as db:
                return self.get(task_id, transaction=db)
        row = transaction.execute("SELECT payload FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return _task_from_storage(row["payload"]) if row else None

    def save(self, task: Task, transaction, *, create=False, data=False):
        payload = _task_to_storage(task)
        summary = json.dumps(_task_summary_payload(task), ensure_ascii=False)
        if create:
            transaction.execute("INSERT INTO tasks VALUES (?, ?, ?, ?)",
                                (task.id, task.created_at.isoformat(), payload, summary))
            data = True
        else:
            transaction.execute("UPDATE tasks SET payload = ?, summary = ? WHERE id = ?",
                                (payload, summary, task.id))
        if data:
            transaction.execute("DELETE FROM task_data WHERE task_id = ?", (task.id,))
            if task.data is not None:
                transaction.execute("INSERT INTO task_data VALUES (?, ?)",
                                    (task.id, json.dumps(_json_safe(task.data), ensure_ascii=False)))

    def create(self, task_type, pdf_id=None, params=None, metadata=None) -> Task:
        return Task(uuid.uuid4().hex, task_type, pdf_id=pdf_id, params=params or {}, metadata=metadata or {})

    @staticmethod
    def _apply_update(task: Task, fields: dict) -> bool:
        requested_status = fields.get("status")
        archiving = fields.get("archived_at") is not None
        if archiving and (
            fields.keys() != {"archived_at"} or task.archived_at is not None
            or task.status not in TERMINAL_STATUSES
        ):
            return False
        if task.status == "deleted":
            return False
        if requested_status == "deleted" and task.status in {"running", "pending", "awaiting_perception"}:
            return False
        if task.status == "canceled" and not archiving and requested_status not in {"canceled", "deleted"}:
            return False
        if task.status in {"completed", "failed"} and requested_status not in (None, "completed", "failed", "deleted"):
            return False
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
        return True

    def update(self, task_id: str, *, transaction=None, params_merge: Dict[str, Any] | None = None, **fields) -> Optional[Task]:
        if transaction is None:
            with self.database.transaction() as db:
                return self.update(task_id, transaction=db, params_merge=params_merge, **fields)
        task = self.get(task_id, transaction=transaction)
        if task is not None and params_merge:
            fields = {"params": {**(task.params or {}), **params_merge}, **fields}
        if task is not None and self._apply_update(task, fields):
            self.save(task, transaction, data="data" in fields)
        return task

    def data(self, task_id: str) -> Optional[List[Dict[str, Any]]]:
        with self.database.connect() as db:
            row = db.execute("SELECT data FROM task_data WHERE task_id = ?", (task_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def records(self, task: Task) -> List[Dict[str, Any]]:
        return task.data if task.data is not None else (self.data(task.id) or [])

    def user_summaries(self, browser: str | None, token: str | None, *,
                       linked: set[str] | None = None) -> List[Dict[str, Any]]:
        if not browser and not token:
            return []
        sql, params = _user_summary_query(browser, token, sorted(linked or ()))
        with self.database.connect() as db:
            return [json.loads(row[0]) for row in db.execute(sql, params)]

    def summaries_where(self, **equals: Any) -> List[Dict[str, Any]]:
        clauses = []
        params = {}
        for key, value in equals.items():
            if isinstance(value, (set, frozenset, list, tuple)):
                names = [f"{key}{index}" for index in range(len(value))]
                clauses.append(f"json_extract(summary, '$.{key}') IN ({', '.join(':' + name for name in names)})")
                params.update(zip(names, sorted(value)))
            else:
                params[key] = value
                clauses.append(f"json_extract(summary, '$.{key}') = :{key}")
        with self.database.connect() as db:
            rows = db.execute(f"""
                SELECT summary FROM tasks WHERE {' AND '.join(clauses) or '1'}
                ORDER BY created_at DESC, id DESC
            """, params)
            return [json.loads(row[0]) for row in rows]


def create_task_manager() -> TaskManager:
    return TaskManager(task_database())
