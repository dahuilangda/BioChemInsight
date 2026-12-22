from datetime import date, datetime
from pathlib import Path

from .task_database import task_database


TASK_OUTPUT_ROOT = Path(__file__).resolve().parent / "data" / "tasks"


def task_directory(task_id: str, created_at: datetime | str | None = None) -> Path:
    legacy = TASK_OUTPUT_ROOT / task_id
    if legacy.is_dir():
        return legacy
    if created_at is None:
        with task_database().connect() as db:
            row = db.execute("SELECT created_at FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if not row:
            raise LookupError(f"Unknown task {task_id}")
        created_at = row["created_at"]
    timestamp = datetime.fromisoformat(created_at) if isinstance(created_at, str) else created_at
    return TASK_OUTPUT_ROOT / timestamp.date().isoformat() / task_id


def artifact_task_id(relative: Path) -> str:
    first, *parts = relative.parts
    if len(first) == 10 and parts:
        try:
            date.fromisoformat(first)
        except ValueError:
            pass
        else:
            return parts[0]
    return first
