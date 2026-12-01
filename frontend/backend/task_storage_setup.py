"""Provision the task store or migrate it offline from the former registry."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .pdf_manager import PDFManager
from .task_database import TaskDatabase, task_database_path
from .task_manager import TaskManager, _task_from_storage
from .work_queue import insert_job


def _migrate(redis, manager, pdfs, prefix, queue_prefix):
    with manager.database.transaction() as db:
        ids = redis.zrevrange(f"{prefix}:tasks:index", 0, -1)
        if not ids:
            raise RuntimeError("The source task index is empty")
        if redis.scard(f"{queue_prefix}:inflight"):
            raise RuntimeError("Wait for all claimed jobs to settle before migration")

        identity_prefix = f"{prefix}:agent_extraction:"
        identities = {key.removeprefix(identity_prefix): redis.get(key)
                      for key in redis.scan_iter(match=f"{identity_prefix}*")}
        unindexed = {}
        tasks = {}
        for task_id in ids:
            raw = redis.get(f"{prefix}:tasks:{task_id}")
            if raw is None:
                raise RuntimeError(f"Missing source record for task {task_id}")
            task = _task_from_storage(raw)
            if task.id != task_id:
                raise RuntimeError(f"Source record ID differs for task {task_id}")
            tasks[task_id] = task
            if identity := task.metadata.get("extraction_identity"):
                task.metadata["extraction_identity"] = identity.removeprefix(identity_prefix)
            elif (task.type == "full_pipeline" and task.params.get("perception_provider") == "agent"
                  and task.metadata.get("connection")):
                document = pdfs.get(task.pdf_id)
                if document is None:
                    if task.status in {"pending", "running", "awaiting_perception"}:
                        raise RuntimeError(f"Missing PDF for active task {task_id}")
                else:
                    identity = f"{task.metadata['connection']}:{document.content_sha256}"
                    unindexed.setdefault(identity, []).append(task)
            manager.save(task, db, create=True)

        for identity, candidates in unindexed.items():
            if identity in identities:
                continue
            active = [task for task in candidates if task.status in {"pending", "running", "awaiting_perception"}]
            if len(active) > 1:
                raise RuntimeError("Multiple active tasks share one extraction identity")
            current = active[0] if active else candidates[0]
            identities[identity] = current.id
            current.metadata["extraction_identity"] = identity
            manager.save(current, db)
        db.executemany("INSERT INTO extraction_identities VALUES (?, ?)", identities.items())

        credential_count = 0
        for source, kind in (("task_connection", "connection"), ("workbench_session", "workbench"),
                             ("review_link", "review_link"), ("review_session", "review_session")):
            base = f"{prefix}:{source}:"
            for key in redis.scan_iter(match=f"{base}*"):
                deadline = redis.pexpiretime(key)
                if deadline == -2:
                    continue
                scope, _, digest = key.removeprefix(base).rpartition(":")
                db.execute("INSERT INTO task_credentials VALUES (?, ?, ?, ?)",
                           (kind, scope, digest, None if deadline == -1 else deadline / 1000))
                credential_count += 1

        queue_ids = set()
        for partition in redis.lrange(f"{queue_prefix}:partitions", 0, -1):
            for task_id in redis.lrange(f"{queue_prefix}:partition:{partition}:queue", 0, -1):
                payload = json.loads(redis.get(f"{queue_prefix}:job:{task_id}"))
                if (payload["task_id"] != task_id or payload["partition_id"] != partition
                        or tasks[task_id].status != "pending"):
                    raise RuntimeError(f"Inconsistent queued job {task_id}")
                insert_job(db, payload, len(queue_ids))
                queue_ids.add(task_id)
        stored_jobs = {key.removeprefix(f"{queue_prefix}:job:")
                       for key in redis.scan_iter(match=f"{queue_prefix}:job:*")}
        active_jobs = {task.id for task in tasks.values() if task.status in {"pending", "running"}}
        if queue_ids != active_jobs or queue_ids != stored_jobs:
            raise RuntimeError("Task states and queue do not agree. Resolve pending or running jobs before migration.")
        db.execute("INSERT INTO storage_migrations VALUES (?)", ("task_registry",))
        return len(tasks), len(queue_ids), len(identities), credential_count


def provision(path, source_url=None):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".task-setup-", dir=path.parent) as directory:
        staging = Path(directory) / path.name
        database = TaskDatabase.initialize(staging)
        counts = (0, 0, 0, 0)
        if source_url:
            from redis import Redis

            prefix = os.getenv("TASK_KEY_PREFIX", "biocheminsight")
            queue_prefix = os.getenv("WORK_QUEUE_KEY_PREFIX", f"{prefix}:work_queue")
            pdfs = PDFManager(Path(__file__).resolve().parent / "data" / "pdfs")
            with Redis.from_url(source_url, decode_responses=True, socket_timeout=10) as source:
                counts = _migrate(source, TaskManager(database), pdfs, prefix, queue_prefix)
        with database.connect() as db:
            if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise RuntimeError("Task database failed integrity check")
            if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise RuntimeError("Task database failed foreign key check")
            if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                raise RuntimeError("Task database checkpoint is busy")
        os.link(staging, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    print(f"Tasks: {counts[0]}, queued: {counts[1]}, identities: {counts[2]}, credentials: {counts[3]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--initialize", action="store_true")
    mode.add_argument("--migrate", action="store_true")
    args = parser.parse_args()
    source_url = os.environ["REDIS_URL"] if args.migrate else None
    provision(task_database_path(), source_url)


if __name__ == "__main__":
    main()
