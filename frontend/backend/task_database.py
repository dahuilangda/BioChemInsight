"""Local durable storage shared by the web, dispatcher and workers."""

from contextlib import contextmanager, closing
from functools import lru_cache
import os
from pathlib import Path
import sqlite3


_SCHEMA = """
CREATE TABLE tasks (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    summary TEXT NOT NULL
);
CREATE INDEX tasks_by_creation ON tasks(created_at DESC, id DESC);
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
CREATE INDEX task_credentials_by_expiry ON task_credentials(expires_at);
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
CREATE INDEX queue_by_partition ON queue_jobs(partition_id, claim_id, position);
CREATE TABLE storage_migrations (name TEXT PRIMARY KEY);
PRAGMA user_version = 1;
"""


class TaskDatabase:
    def __init__(self, path: Path):
        self.path = path.resolve()
        with self.connect() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version != 1:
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
            db.executescript("BEGIN IMMEDIATE;" + _SCHEMA + "COMMIT;")
        return cls(path)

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


def task_database_path() -> Path:
    default = Path(__file__).resolve().parent / "data" / "state" / "tasks.sqlite3"
    return Path(os.environ.get("TASK_DATABASE_PATH", str(default)))


@lru_cache(maxsize=1)
def task_database() -> TaskDatabase:
    return TaskDatabase(task_database_path())
