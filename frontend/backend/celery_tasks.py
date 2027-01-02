from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from sqlite3 import OperationalError

for _ek, _ev in [
    ("OMP_NUM_THREADS", "4"), ("MKL_NUM_THREADS", "4"),
    ("OPENBLAS_NUM_THREADS", "4"), ("NUMEXPR_NUM_THREADS", "4"),
    ("TOKENIZERS_PARALLELISM", "false"),
    ("TF_NUM_INTRAOP_THREADS", "2"), ("TF_NUM_INTEROP_THREADS", "2"),
]:
    os.environ.setdefault(_ek, _ev)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from .celery_app import celery_app
from .settings import float_setting
from .task_manager import TERMINAL_STATUSES
from .work_queue import (
    acquire_execution_lock,
    execution_lease_seconds,
    finish_execution,
    get_job,
    record_queue_event,
    renew_execution_lock,
)


TASK_CHILD_POLL_SECONDS = max(0.5, float_setting("TASK_CHILD_POLL_SECONDS", 2.0))
TASK_CHILD_TERMINATE_GRACE_SECONDS = max(1.0, float_setting("TASK_CHILD_TERMINATE_GRACE_SECONDS", 20.0))
TASK_CHILD_TIMEOUT_SECONDS = max(0.0, float_setting("TASK_CHILD_TIMEOUT_SECONDS", 0.0))


class ChildProcessStoppedError(Exception):
    def __init__(self, return_code: int, detail: str = ""):
        super().__init__(f"Task child process exited with code {return_code}")
        self.detail = detail.strip()


def _child_failure_detail(stderr_path: str | None) -> str:
    if not stderr_path:
        return ""
    try:
        lines = Path(stderr_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    tail = [line for line in lines[-40:] if line.strip()]
    start = next((index for index, line in enumerate(tail) if line.startswith("Traceback")), 0)
    return "\n".join(tail[start:])[-2000:]


class ExecutionLeaseLostError(Exception):
    pass


def _child_running(task_id: str, pid) -> bool:
    try:
        cmdline = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except (OSError, ValueError, TypeError):
        return False
    return f"biocheminsight_job_{task_id}_".encode() in cmdline


TASK_RUN_LOCK_ROOT = Path(__file__).resolve().parent / "data" / "state" / ".run_locks"


@contextlib.contextmanager
def _task_run_lock(task_id: str):
    path = TASK_RUN_LOCK_ROOT / f"{task_id}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _terminate_child(process: subprocess.Popen, grace_seconds: float) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return
        time.sleep(0.2)
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _run_job_in_child(task_id: str, job: dict, lock_token: str) -> None:
    from . import main

    payload = dict(job)
    payload["task_id"] = task_id
    job_file = None
    stderr_path = None
    process = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", prefix=f"biocheminsight_job_{task_id}_", delete=False) as fh:
            json.dump(payload, fh, ensure_ascii=False)
            job_file = fh.name

        command = [
            sys.executable,
            "-m",
            "frontend.backend.task_child_runner",
            "--job-file",
            job_file,
        ]
        stderr_file = tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".log", prefix=f"biocheminsight_job_{task_id}_", delete=False)
        process = subprocess.Popen(command, cwd=str(PROJECT_ROOT), start_new_session=True, stderr=stderr_file)
        stderr_path = stderr_file.name
        stderr_file.close()
        task = main.task_manager.get(task_id)
        if task is not None:
            metadata = dict(task.metadata or {})
            metadata.setdefault("first_started_at", time.time())
            metadata.update(
                {
                    "execution_mode": "isolated_child_process",
                    "child_pid": process.pid,
                    "child_started_at": time.time(),
                }
            )
            main.task_manager.update(task_id, metadata=metadata)
        started = time.monotonic()
        status_read_failures = 0
        lease_deadline = started + execution_lease_seconds()
        renew_at = started + execution_lease_seconds() / 3
        while True:
            return_code = process.poll()
            if return_code is not None:
                if return_code == 0:
                    return
                task = main.task_manager.get(task_id)
                if task is not None and task.status in TERMINAL_STATUSES:
                    return
                raise ChildProcessStoppedError(return_code, _child_failure_detail(stderr_path))

            if time.monotonic() >= lease_deadline:
                raise ExecutionLeaseLostError()
            if time.monotonic() >= renew_at:
                renewed_at = time.monotonic()
                try:
                    renewed = renew_execution_lock(task_id, lock_token)
                except OperationalError as exc:
                    print(f"Could not renew the execution lease of {task_id}: {exc}")
                    if time.monotonic() >= lease_deadline:
                        raise ExecutionLeaseLostError() from exc
                else:
                    if not renewed:
                        raise ExecutionLeaseLostError()
                    lease_deadline = renewed_at + execution_lease_seconds()
                    renew_at = renewed_at + execution_lease_seconds() / 3
            try:
                task = main.task_manager.get(task_id)
            except OperationalError as exc:
                status_read_failures += 1
                if status_read_failures >= 3:
                    raise
                print(f"Could not read task status for {task_id}: {exc}")
                time.sleep(TASK_CHILD_POLL_SECONDS)
                continue
            status_read_failures = 0
            if task is None:
                _terminate_child(process, TASK_CHILD_TERMINATE_GRACE_SECONDS)
                raise ChildProcessStoppedError(-1, "Task disappeared while child process was running")
            if task.status in {"canceled", "deleted"}:
                _terminate_child(process, TASK_CHILD_TERMINATE_GRACE_SECONDS)
                return

            elapsed = time.monotonic() - started
            if TASK_CHILD_TIMEOUT_SECONDS > 0 and elapsed > TASK_CHILD_TIMEOUT_SECONDS:
                _terminate_child(process, TASK_CHILD_TERMINATE_GRACE_SECONDS)
                main.task_manager.update(
                    task_id,
                    status="failed",
                    progress=1.0,
                    message="Task timed out",
                    error=f"Child process exceeded {int(TASK_CHILD_TIMEOUT_SECONDS)}s",
                )
                return
            time.sleep(TASK_CHILD_POLL_SECONDS)
    finally:
        if process is not None and process.poll() is None:
            _terminate_child(process, TASK_CHILD_TERMINATE_GRACE_SECONDS)
        for path in (job_file, stderr_path):
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass


@celery_app.task(bind=True, name="frontend.backend.celery_tasks.run_queued_task")
def run_queued_task(self, task_id: str) -> None:
    claim_id = (self.request.headers or {}).get("claim_id", "")
    with _task_run_lock(task_id) as sole_runner:
        if not sole_runner:
            print(f"Task {task_id} is already running; delivery {claim_id} skipped")
            return
        _execute_claim(task_id, claim_id)


def _execute_claim(task_id: str, claim_id: str) -> None:
    lock_token = acquire_execution_lock(task_id, claim_id=claim_id)
    if lock_token is None:
        return

    started = None
    lease_lost = False
    try:
        job = get_job(task_id)
        if not job:
            return
        from . import main

        task_record = main.task_manager.get(task_id)
        if task_record is None or task_record.status in TERMINAL_STATUSES or task_record.status == "awaiting_perception":
            return
        if _child_running(task_id, (task_record.metadata or {}).get("child_pid")):
            raise RuntimeError(f"Task {task_id} still has a child from an earlier delivery")

        started = time.monotonic()
        record_queue_event(task_id, "worker_started", claim_id=claim_id)
        _run_job_in_child(task_id, job, lock_token)
    except ExecutionLeaseLostError:
        lease_lost = True
        record_queue_event(task_id, "execution_lease_lost", claim_id=claim_id)
    except ChildProcessStoppedError as exc:
        from . import main

        task = main.task_manager.get(task_id)
        if task is not None and task.status not in TERMINAL_STATUSES:
            main.task_manager.update(
                task_id,
                status="failed",
                progress=1.0,
                message="Task child process stopped",
                error="\n".join(part for part in (str(exc), exc.detail) if part),
            )
    except Exception as exc:
        from . import main

        try:
            task = main.task_manager.get(task_id)
            if task is not None and task.status not in TERMINAL_STATUSES:
                main.task_manager.update(
                    task_id,
                    status="failed",
                    progress=1.0,
                    message=f"Task failed: {type(exc).__name__}",
                    error=str(exc)[:500],
                )
        except Exception:
            pass
        raise
    finally:
        if started is not None:
            record_queue_event(
                task_id, "worker_finished", claim_id=claim_id, elapsed_ms=round((time.monotonic() - started) * 1000),
            )
        if not lease_lost:
            finish_execution(task_id, lock_token)
