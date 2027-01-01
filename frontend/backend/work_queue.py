from __future__ import annotations

import json
import os
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime

from utils.model_harness import append_jsonl

from .task_database import task_database
from .task_paths import task_directory


TASK_EXECUTION_LOCK_SECONDS = int(os.getenv("QUEUE_TASK_EXECUTION_LOCK_SECONDS", "60"))


def record_queue_event(task_id: str, event: str, **fields) -> None:
    path = task_directory(task_id) / "task_queue.jsonl"
    append_jsonl(path, {"event": event, "at_ms": time.time_ns() // 1_000_000, **fields})


def enqueue_task(task_id, task_name, partition_id, args=None, kwargs=None, *, transaction):
    payload = {
        "task_id": task_id,
        "task_name": task_name,
        "partition_id": partition_id,
        "args": args or [],
        "kwargs": kwargs or {},
        "created_at": datetime.utcnow().isoformat(),
    }
    insert_job(transaction, payload, time.time_ns())


def insert_job(db, payload, position):
    db.execute("INSERT INTO queue_partitions VALUES (?, ?) ON CONFLICT DO NOTHING",
               (payload["partition_id"], position))
    db.execute("""
        INSERT INTO queue_jobs (task_id, partition_id, task_name, payload, position)
        VALUES (?, ?, ?, ?, ?)
    """, (payload["task_id"], payload["partition_id"], payload["task_name"],
          json.dumps(payload, ensure_ascii=False), position))


def queue_perception_resume(manager, task_id, task_name, partition_id, *, args, kwargs=None,
                            resumable_statuses=frozenset({"awaiting_perception"}), identity_key=None):
    with manager.database.transaction() as db:
        if identity_key:
            owner = db.execute("SELECT task_id FROM extraction_identities WHERE identity = ?",
                               (identity_key,)).fetchone()
            if owner is None or owner["task_id"] != task_id:
                return False
        task = manager.get(task_id, transaction=db)
        if not task or task.status not in resumable_statuses:
            return False
        if db.execute("SELECT 1 FROM queue_jobs WHERE task_id = ?", (task_id,)).fetchone():
            return False
        from_status = task.status
        task.status = "pending"
        task.archived_at = None
        task.message = "Resuming after perception answers" if from_status == "awaiting_perception" else "Resume queued"
        task.error = None
        if from_status != "awaiting_perception":
            task.params.pop("measurement_review_failures", None)
            task.params.pop("retry_of", None)
            task.work_progress = None
            task.progress = 0.0
        task.updated_at = datetime.utcnow()
        task.metadata["queue_partition"] = partition_id
        enqueue_task(task_id, task_name, partition_id, args, kwargs, transaction=db)
        manager.save(task, db)
        return True


def queue_rerun(manager, task_id, task_name, partition_id, *, params, kwargs=None, metadata=None):
    with manager.database.transaction() as db:
        task = manager.get(task_id, transaction=db)
        if not task or task.status not in {"completed", "failed", "canceled"}:
            return False
        if db.execute("SELECT 1 FROM queue_jobs WHERE task_id = ?", (task_id,)).fetchone():
            return False
        task.status = "pending"
        task.archived_at = None
        task.message = "Rerun queued"
        task.error = None
        task.params = params
        task.data = None
        task.result_path = None
        task.work_progress = None
        task.progress = 0.0
        task.updated_at = datetime.utcnow()
        task.metadata.update(metadata or {})
        task.metadata["queue_partition"] = partition_id
        enqueue_task(task_id, task_name, partition_id, [], kwargs, transaction=db)
        manager.save(task, db, data=True)
        return True


def _rows(sql, args=()):
    with task_database().connect() as db:
        return db.execute(sql, args).fetchall()


def get_job(task_id):
    rows = _rows("SELECT payload FROM queue_jobs WHERE task_id = ?", (task_id,))
    return json.loads(rows[0]["payload"]) if rows else None


def _delete_job(db, task_id, condition, args=()):
    deleted = db.execute(f"DELETE FROM queue_jobs WHERE task_id = ? {condition} RETURNING partition_id",
                         (task_id, *args)).fetchone()
    if deleted is None:
        return False
    db.execute("""DELETE FROM queue_partitions WHERE id = ? AND NOT EXISTS
               (SELECT 1 FROM queue_jobs WHERE partition_id = queue_partitions.id)""", (deleted[0],))
    return True


def clear_inflight(task_id, claim_id):
    with task_database().transaction() as db:
        return _delete_job(db, task_id, "AND claim_id = ? AND (lease_until IS NULL OR lease_until <= ?)",
                           (claim_id, time.time()))


def finish_execution(task_id, token):
    with task_database().transaction() as db:
        _delete_job(db, task_id, "AND lease_token = ?", (token,))


def execution_lease_seconds(ttl_seconds=None):
    return max(60, int(TASK_EXECUTION_LOCK_SECONDS if ttl_seconds is None else ttl_seconds))


def acquire_execution_lock(task_id, ttl_seconds=None, *, claim_id=""):
    token = uuid.uuid4().hex
    with task_database().transaction() as db:
        now = time.time()
        updated = db.execute("""
            UPDATE queue_jobs SET lease_token = ?, lease_until = ?
            WHERE task_id = ? AND claim_id = ? AND (lease_until IS NULL OR lease_until <= ?)
        """, (token, now + execution_lease_seconds(ttl_seconds), task_id, claim_id, now))
        return token if updated.rowcount else None


def has_execution_lock(task_id):
    return bool(_rows("SELECT 1 FROM queue_jobs WHERE task_id = ? AND lease_until > ?",
                      (task_id, time.time())))


def renew_execution_lock(task_id, token, ttl_seconds=None):
    with task_database().transaction() as db:
        now = time.time()
        updated = db.execute("""
            UPDATE queue_jobs SET lease_until = ?
            WHERE task_id = ? AND lease_token = ? AND lease_until > ?
        """, (now + execution_lease_seconds(ttl_seconds), task_id, token, now))
        return bool(updated.rowcount)


def inflight_claims():
    return _rows("SELECT task_id, claim_id, claimed_at, lease_until FROM queue_jobs WHERE claim_id IS NOT NULL")


def cancel_queued_task(task_id, *, transaction):
    return _delete_job(transaction, task_id, "AND claim_id IS NULL")


_QUEUE_ORDER = """
    SELECT j.* FROM queue_jobs j JOIN queue_partitions p ON p.id = j.partition_id
    ORDER BY p.position, p.id, j.position, j.task_id
"""


def inflight_jobs():
    return [json.loads(row["payload"]) for row in _rows(
        "SELECT payload FROM queue_jobs WHERE claim_id IS NOT NULL"
    )]


def get_queue_positions(*, task_id=None):
    queues = defaultdict(deque)
    active = set()
    for row in _rows(_QUEUE_ORDER):
        if row["claim_id"] is not None:
            active.add(row["partition_id"])
        else:
            queues[row["partition_id"]].append(row["task_id"])
    idle = [queue for partition, queue in queues.items() if partition not in active]
    busy = [queue for partition, queue in queues.items() if partition in active]
    ordered = [queue.popleft() for queue in idle]
    remaining = deque(queue for queue in [*busy, *idle] if queue)
    while remaining:
        queue = remaining.popleft()
        ordered.append(queue.popleft())
        if queue:
            remaining.append(queue)
    return {item: index for index, item in enumerate(ordered, 1)}


def claim_next_job(max_running, restricted_limit, restricted_tasks):
    if not _rows("SELECT 1 FROM queue_jobs WHERE claim_id IS NULL LIMIT 1"):
        return None
    with task_database().transaction() as db:
        rows = db.execute(_QUEUE_ORDER).fetchall()
        running = [row for row in rows if row["claim_id"] is not None]
        if len(running) >= max_running:
            return None
        active = {row["partition_id"] for row in running}
        restricted_full = sum(row["task_name"] in restricted_tasks for row in running) >= restricted_limit
        eligible = [
            row for row in rows
            if row["claim_id"] is None
            and not (restricted_full and row["task_name"] in restricted_tasks)
            and not (row["partition_id"] in active and row["partition_id"].startswith(("pdf:", "patent:")))
        ]
        if not eligible:
            return None
        job = min(eligible, key=lambda row: row["partition_id"] in active)
        claim_id = uuid.uuid4().hex
        db.execute("UPDATE queue_jobs SET claim_id = ?, claimed_at = ? WHERE task_id = ?",
                   (claim_id, time.time(), job["task_id"]))
        db.execute("UPDATE queue_partitions SET position = ? WHERE id = ?", (time.time_ns(), job["partition_id"]))
        return {**json.loads(job["payload"]), "claim_id": claim_id}


def requeue_front(task_id, claim_id, *, manager=None):
    with task_database().transaction() as db:
        row = db.execute("""
            SELECT * FROM queue_jobs WHERE task_id = ? AND claim_id = ?
        """, (task_id, claim_id)).fetchone()
        if row is None or (row["lease_until"] is not None and row["lease_until"] > time.time()):
            return False
        if manager is not None:
            from .task_manager import TERMINAL_STATUSES

            task = manager.get(task_id, transaction=db)
            if task is None or task.status in TERMINAL_STATUSES or task.status == "awaiting_perception":
                return False
            manager.update(task_id, transaction=db, status="pending", message="Queued after worker restart")
        db.execute("""
            UPDATE queue_jobs SET claim_id = NULL, claimed_at = NULL, lease_token = NULL, lease_until = NULL, position = ?
            WHERE task_id = ?
        """, (-time.time_ns(), task_id))
        return True
