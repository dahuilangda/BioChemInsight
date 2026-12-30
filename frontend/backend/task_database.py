from contextlib import closing, contextmanager
from datetime import datetime, timezone
from functools import lru_cache
import os
from pathlib import Path
import sqlite3


SCHEMA_VERSION = 3

_TABLES = """
CREATE TABLE tasks (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    summary TEXT NOT NULL
);
CREATE TABLE task_data (
    task_id TEXT PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
    data TEXT NOT NULL
);
CREATE TABLE extraction_identities (
    identity TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(id)
);
CREATE TABLE task_credentials (
    kind TEXT NOT NULL,
    scope TEXT NOT NULL,
    digest TEXT NOT NULL,
    expires_at REAL,
    PRIMARY KEY (kind, scope, digest)
);
CREATE TABLE queue_partitions (
    id TEXT PRIMARY KEY,
    position INTEGER NOT NULL
);
CREATE TABLE queue_jobs (
    task_id TEXT PRIMARY KEY REFERENCES tasks(id),
    partition_id TEXT NOT NULL REFERENCES queue_partitions(id),
    task_name TEXT NOT NULL,
    payload TEXT NOT NULL,
    position INTEGER NOT NULL,
    claim_id TEXT,
    claimed_at REAL,
    lease_token TEXT,
    lease_until REAL
);
CREATE TABLE storage_migrations (name TEXT PRIMARY KEY);
"""

def _index(name: str, table: str, on: str) -> str:
    return f"CREATE INDEX IF NOT EXISTS {name} ON {table}({on})"


_INDEXES = {
    "tasks_by_creation": _index("tasks_by_creation", "tasks", "created_at DESC, id DESC"),
    "tasks_by_browser_owner": _index("tasks_by_browser_owner", "tasks", "json_extract(summary, '$.browser_owner')"),
    "tasks_by_connection": _index("tasks_by_connection", "tasks", "json_extract(summary, '$.connection')"),
    "tasks_by_status": _index("tasks_by_status", "tasks", "json_extract(summary, '$.status')"),
    "tasks_by_pdf": _index("tasks_by_pdf", "tasks", "json_extract(summary, '$.pdf_id')"),
    "task_credentials_by_expiry": _index("task_credentials_by_expiry", "task_credentials", "expires_at"),
    "task_credentials_by_kind_digest": _index("task_credentials_by_kind_digest", "task_credentials", "kind, digest, expires_at"),
    "queue_by_partition": _index("queue_by_partition", "queue_jobs", "partition_id, claim_id, position"),
}

_UPGRADES = {
    1: (
        """CREATE TABLE IF NOT EXISTS task_data (
    task_id TEXT PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
    data TEXT NOT NULL
)""",
        """INSERT INTO task_data (task_id, data)
SELECT id, json_extract(payload, '$.data') FROM tasks
WHERE json_type(payload, '$.data') = 'array'
  AND id NOT IN (SELECT task_id FROM task_data)""",
        """UPDATE tasks SET payload = json_remove(payload, '$.data')
WHERE json_type(payload, '$.data') IS NOT NULL""",
        *(_INDEXES[name] for name in ("tasks_by_browser_owner", "tasks_by_connection", "tasks_by_status",
                                      "task_credentials_by_kind_digest", "tasks_by_pdf")),
    ),
    2: (_INDEXES["tasks_by_pdf"],),
}


def _own_like(target: Path, model: Path, directory: bool = False) -> None:
    try:
        owned = model.stat()
        if os.geteuid() == 0:
            os.chown(target, owned.st_uid, owned.st_gid)
        target.chmod(0o750 if directory else 0o640)
    except OSError:
        pass


class TaskDatabase:
    def __init__(self, path: Path):
        self.path = path.resolve()
        with closing(self._connect()) as db:
            version = self._upgrade(db)
            if version != SCHEMA_VERSION:
                raise RuntimeError(f"Unsupported task database schema: {version}")
            if db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                raise RuntimeError("The task database requires local WAL storage")

    @classmethod
    def initialize(cls, path: Path):
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        os.close(fd)
        with closing(sqlite3.connect(path, timeout=5)) as db:
            if db.execute("PRAGMA journal_mode = WAL").fetchone()[0] != "wal":
                raise RuntimeError("The task database requires local WAL storage")
            db.executescript("BEGIN IMMEDIATE;" + _TABLES + ";".join(_INDEXES.values())
                             + f";PRAGMA user_version = {SCHEMA_VERSION};COMMIT;")
        return cls(path)

    def _connect(self):
        return sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=5)

    def _upgrade(self, db) -> int:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        while version in _UPGRADES:
            db.execute("BEGIN IMMEDIATE")
            try:
                current = db.execute("PRAGMA user_version").fetchone()[0]
                if current == version:
                    for statement in _UPGRADES[version]:
                        db.execute(statement)
                    db.execute(f"PRAGMA user_version = {version + 1}")
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
            version = db.execute("PRAGMA user_version").fetchone()[0]
        return version

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=5, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA synchronous = FULL")
            yield db

    @contextmanager
    def transaction(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()

    def maintain(self, directory: Path, keep: int, now: datetime | None = None) -> Path | None:
        directory.mkdir(mode=0o750, parents=True, exist_ok=True)
        _own_like(directory, self.path, directory)
        stamp = datetime.now(timezone.utc) if now is None else now
        target = directory / f"tasks-{stamp:%Y%m%d}.sqlite3"
        if target.exists():
            return None
        try:
            with self.connect() as db:
                db.execute("PRAGMA optimize")
                db.execute("PRAGMA wal_checkpoint(PASSIVE)")
                db.execute("VACUUM INTO ?", (str(target),))
            _own_like(target, self.path)
            target.chmod(0o640)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        for stale in sorted(directory.glob("tasks-*.sqlite3"))[:-keep]:
            stale.unlink(missing_ok=True)
        return target


def task_database_path() -> Path:
    default = Path(__file__).resolve().parent / "data" / "state" / "tasks.sqlite3"
    return Path(os.environ.get("TASK_DATABASE_PATH", str(default)))


@lru_cache(maxsize=1)
def task_database() -> TaskDatabase:
    return TaskDatabase(task_database_path())
