import json
import signal
import sqlite3
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
import stat

import pytest

from frontend.backend.task_database import _INDEXES, SCHEMA_VERSION, TaskDatabase
from frontend.backend.task_manager import TaskManager, _user_summary_query


_LEGACY_SCHEMA = """
CREATE TABLE tasks (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, payload TEXT NOT NULL, summary TEXT NOT NULL);
CREATE INDEX tasks_by_creation ON tasks(created_at DESC, id DESC);
CREATE TABLE extraction_identities (identity TEXT PRIMARY KEY, task_id TEXT NOT NULL REFERENCES tasks(id));
CREATE TABLE task_credentials (kind TEXT NOT NULL, scope TEXT NOT NULL, digest TEXT NOT NULL, expires_at REAL,
    PRIMARY KEY (kind, scope, digest));
CREATE INDEX task_credentials_by_expiry ON task_credentials(expires_at);
CREATE TABLE queue_partitions (id TEXT PRIMARY KEY, position INTEGER NOT NULL);
CREATE TABLE queue_jobs (task_id TEXT PRIMARY KEY REFERENCES tasks(id), partition_id TEXT NOT NULL REFERENCES queue_partitions(id),
    task_name TEXT NOT NULL, payload TEXT NOT NULL, position INTEGER NOT NULL, claim_id TEXT, claimed_at REAL,
    lease_token TEXT, lease_until REAL);
CREATE INDEX queue_by_partition ON queue_jobs(partition_id, claim_id, position);
CREATE TABLE storage_migrations (name TEXT PRIMARY KEY);
PRAGMA user_version = 1;
"""

ROWS = [{"COMPOUND_ID": "1", "SMILES": "CCO"}, {"COMPOUND_ID": "2", "SMILES": "CCN"}]


@pytest.fixture()
def database(tmp_path):
    return TaskDatabase.initialize(tmp_path / "tasks.sqlite3")


def _store(manager, task, status="pending", created_at=None, **metadata):
    task.status = status
    task.metadata.update(metadata)
    task.created_at = task.updated_at = created_at or task.created_at
    with manager.database.transaction() as db:
        manager.save(task, db, create=True)
    return task


def test_result_rows_live_outside_the_task_payload(database):
    manager = TaskManager(database)
    task = manager.create("bioactivity_extraction")
    task.data = ROWS
    _store(manager, task)

    loaded = manager.get(task.id)
    assert loaded.data is None and manager.records(loaded) == ROWS
    with database.connect() as db:
        assert "data" not in json.loads(db.execute("SELECT payload FROM tasks").fetchone()[0])

    manager.update(task.id, data=[ROWS[0]], message="edited")
    assert manager.records(manager.get(task.id)) == [ROWS[0]]
    manager.update(task.id, message="status only")
    assert manager.records(manager.get(task.id)) == [ROWS[0]]
    manager.update(task.id, data=None)
    assert manager.records(manager.get(task.id)) == [] and manager.data(task.id) is None


def test_a_database_with_result_rows_in_its_payload_is_upgraded_when_opened(tmp_path):
    path = tmp_path / "tasks.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA journal_mode = WAL")
        db.executescript(_LEGACY_SCHEMA)
        rows = [
            ("with-rows", json.dumps({"id": "with-rows", "type": "bioactivity_extraction", "data": ROWS})),
            ("null-rows", json.dumps({"id": "null-rows", "type": "bioactivity_extraction", "data": None})),
            ("no-rows", json.dumps({"id": "no-rows", "type": "structure_extraction"})),
        ]
        db.executemany("INSERT INTO tasks VALUES (?, ?, ?, ?)",
                       [(task_id, "2026-12-01T00:00:00", payload, "{}") for task_id, payload in rows])

    manager = TaskManager(TaskDatabase(path))
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert [row[0] for row in db.execute("SELECT task_id FROM task_data")] == ["with-rows"]
        assert all("data" not in json.loads(row[0]) for row in db.execute("SELECT payload FROM tasks"))
        assert {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'index'")} >= set(_INDEXES)
    assert manager.records(manager.get("with-rows")) == ROWS
    assert manager.records(manager.get("null-rows")) == [] and manager.records(manager.get("no-rows")) == []
    assert TaskDatabase(path).path == path.resolve()


def _legacy_database(path: Path, count: int) -> None:
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA journal_mode = WAL")
        db.executescript(_LEGACY_SCHEMA)
        db.executemany("INSERT INTO tasks VALUES (?, ?, ?, ?)", [
            (f"task-{index}", "2026-12-01T00:00:00",
             json.dumps({"id": f"task-{index}", "type": "bioactivity_extraction", "data": ROWS if index % 2 else None}), "{}")
            for index in range(count)
        ])


def test_concurrent_openers_upgrade_a_legacy_database_once(tmp_path):
    path = tmp_path / "tasks.sqlite3"
    _legacy_database(path, 40)
    errors = []

    def open_it():
        try:
            assert TaskManager(TaskDatabase(path)).data("task-1") == ROWS
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=open_it) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert db.execute("SELECT count(*) FROM task_data").fetchone()[0] == 20
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_an_upgrade_that_cannot_finish_leaves_the_database_untouched(tmp_path):
    path = tmp_path / "tasks.sqlite3"
    _legacy_database(path, 3)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE tasks SET payload = ? WHERE id = 'task-2'", ("{not json",))
        before = [row[0] for row in db.execute("SELECT payload FROM tasks ORDER BY id")]

    with pytest.raises(sqlite3.OperationalError, match="malformed"):
        TaskDatabase(path)
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1
        assert [row[0] for row in db.execute("SELECT payload FROM tasks ORDER BY id")] == before
        assert db.execute("SELECT count(*) FROM sqlite_master WHERE name = 'task_data'").fetchone()[0] == 0


def test_an_upgrade_killed_midway_leaves_the_database_for_the_next_opener_to_complete(tmp_path):
    path = tmp_path / "tasks.sqlite3"
    _legacy_database(path, 500)
    script = tmp_path / "kill_on_insert.py"
    script.write_text(
        "import os, signal, sqlite3, sys\n"
        "from pathlib import Path\n"
        "real_connect = sqlite3.connect\n"
        "class Traced:\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        self._db = real_connect(*args, **kwargs)\n"
        "    def execute(self, sql, *args, **kwargs):\n"
        "        if sql.startswith('INSERT INTO task_data'):\n"
        "            os.kill(os.getpid(), signal.SIGKILL)\n"
        "        return self._db.execute(sql, *args, **kwargs)\n"
        "    def __getattr__(self, name):\n"
        "        return getattr(self._db, name)\n"
        "sqlite3.connect = Traced\n"
        "sys.path.insert(0, os.getcwd())\n"
        "from frontend.backend.task_database import TaskDatabase\n"
        "TaskDatabase(Path(sys.argv[1]))\n", encoding="utf-8")

    killed = subprocess.run([sys.executable, str(script), str(path)], cwd=Path(__file__).resolve().parents[1])

    assert killed.returncode == -signal.SIGKILL
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM tasks").fetchone()[0] == 500
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    manager = TaskManager(TaskDatabase(path))
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert db.execute("SELECT count(*) FROM task_data").fetchone()[0] == 250
    assert manager.records(manager.get("task-1")) == ROWS


def test_a_database_without_the_document_index_receives_it_when_opened(tmp_path):
    path = tmp_path / "tasks.sqlite3"
    _legacy_database(path, 4)
    manager = TaskManager(TaskDatabase(path))
    assert manager.records(manager.get("task-1")) == ROWS
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        assert {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'index'")} >= set(_INDEXES)
        plan = db.execute("EXPLAIN QUERY PLAN SELECT summary FROM tasks WHERE json_extract(summary, '$.pdf_id') = 'doc'").fetchone()[3]
    assert "tasks_by_pdf" in plan


def test_an_unknown_database_layout_is_rejected(tmp_path):
    path = tmp_path / "tasks.sqlite3"
    TaskDatabase.initialize(path)
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version = 99")
    with pytest.raises(RuntimeError, match="schema: 99"):
        TaskDatabase(path)


def test_user_summaries_match_each_access_path(database):
    manager = TaskManager(database)
    base = datetime(2026, 12, 1)
    tasks = {}
    for index, (name, metadata) in enumerate([
        ("browser", {"browser_owner": "browser-1"}), ("agent", {"connection": "agent-1"}),
        ("linked", {"connection": "agent-2"}), ("mailed", {}), ("other", {}),
    ]):
        tasks[name] = _store(manager, manager.create("full_pipeline"), created_at=base + timedelta(minutes=index), **metadata)
    with database.transaction() as db:
        db.execute("INSERT INTO task_credentials VALUES ('mail_token', ?, ?, NULL)", (tasks["mailed"].id, "token-1"))
        db.execute("INSERT INTO task_credentials VALUES ('browser_edit', ?, 'browser-1', ?)", (tasks["other"].id, 9e9))

    ids = lambda **query: [item["task_id"] for item in manager.user_summaries(**query)]
    key = lambda *names: [tasks[name].id for name in names]
    assert ids(browser="browser-1", token=None) == key("other", "browser")
    assert ids(browser=None, token="agent-1") == key("agent")
    assert ids(browser=None, token="token-1") == key("mailed")
    assert ids(browser=None, token="agent-1", linked={"agent-2"}) == key("linked", "agent")
    assert ids(browser=None, token=None, linked={"agent-2"}) == []
    assert manager.user_summaries("nobody", "nothing") == []


def test_user_summaries_are_served_from_indexes(database):
    sql, params = _user_summary_query("b", "t", ["l"])
    with database.connect() as db:
        plan = " ".join(row[3] for row in db.execute("EXPLAIN QUERY PLAN " + sql, params))
        status_plan = list(db.execute("EXPLAIN QUERY PLAN SELECT summary FROM tasks WHERE json_extract(summary, '$.status') = :status",
                                      {"status": "awaiting_perception"}))[0][3]
    assert "SCAN tasks" not in plan
    assert all(index in plan for index in ("tasks_by_browser_owner", "tasks_by_connection", "task_credentials_by_kind_digest"))
    assert "tasks_by_status" in status_plan


def test_summaries_filter_by_status_document_and_type(database):
    manager = TaskManager(database)
    _store(manager, manager.create("full_pipeline", pdf_id="doc-1"), status="awaiting_perception")
    _store(manager, manager.create("structure_extraction", pdf_id="doc-1"), status="completed")
    _store(manager, manager.create("bioactivity_extraction", pdf_id="doc-1"), status="completed")
    _store(manager, manager.create("results_export", pdf_id="doc-1"), status="completed")
    _store(manager, manager.create("structure_extraction", pdf_id="doc-2"), status="completed")

    by_status = manager.summaries_where(status="awaiting_perception")
    assert [item["type"] for item in by_status] == ["full_pipeline"]
    selected = manager.summaries_where(pdf_id="doc-1", status="completed", type={"structure_extraction", "bioactivity_extraction"})
    assert {item["type"] for item in selected} == {"structure_extraction", "bioactivity_extraction"}
    assert len(manager.summaries_where()) == 5


def test_maintenance_writes_one_backup_a_day_and_prunes(database, tmp_path):
    manager = TaskManager(database)
    task = manager.create("full_pipeline")
    task.data = ROWS
    _store(manager, task)
    backups = tmp_path / "backups"
    first = datetime(2026, 12, 28, tzinfo=timezone.utc)

    assert database.maintain(backups, 2, now=first).name == "tasks-20261228.sqlite3"
    assert database.maintain(backups, 2, now=first) is None
    database.maintain(backups, 2, now=first + timedelta(days=1))
    database.maintain(backups, 2, now=first + timedelta(days=2))

    assert [path.name for path in sorted(backups.iterdir())] == ["tasks-20261229.sqlite3", "tasks-20261230.sqlite3"]
    assert stat.S_IMODE(backups.stat().st_mode) == 0o750
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o640 for path in backups.iterdir())
    assert backups.stat().st_uid == database.path.stat().st_uid
    with sqlite3.connect(backups / "tasks-20261230.sqlite3") as copy:
        assert json.loads(copy.execute("SELECT data FROM task_data").fetchone()[0]) == ROWS
        assert copy.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
