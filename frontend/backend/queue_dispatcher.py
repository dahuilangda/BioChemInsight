from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable

from .celery_app import celery_app
from .task_manager import TERMINAL_STATUSES, create_task_manager
from .work_queue import (
    claim_next_job,
    clear_inflight,
    inflight_claims,
    record_queue_event,
    requeue_front,
)

try:
    import constants as project_constants
except ImportError:  # pragma: no cover
    project_constants = None


def _int_setting(name: str, default: int) -> int:
    env_value = os.getenv(name)
    if env_value not in (None, ""):
        return int(env_value)
    if project_constants is not None and hasattr(project_constants, name):
        return int(getattr(project_constants, name))
    return default


def _float_setting(name: str, default: float) -> float:
    env_value = os.getenv(name)
    if env_value not in (None, ""):
        return float(env_value)
    if project_constants is not None and hasattr(project_constants, name):
        return float(getattr(project_constants, name))
    return default


MAX_RUNNING = min(
    _int_setting("DISPATCHER_MAX_CONCURRENT_TASKS", _int_setting("MAX_CONCURRENT_TASKS", 3)),
    _int_setting("CELERY_WORKER_CONCURRENCY", 3),
)
STRUCTURE_MAX_RUNNING = max(1, _int_setting("STRUCTURE_TASK_CONCURRENCY", MAX_RUNNING))
POLL_SECONDS = _float_setting("QUEUE_DISPATCHER_POLL_SECONDS", 1.0)
RECOVERY_INTERVAL_SECONDS = max(POLL_SECONDS, _float_setting("QUEUE_DISPATCHER_RECOVERY_INTERVAL_SECONDS", 15.0))
WORKER_LOST_SECONDS = _float_setting("QUEUE_DISPATCHER_WORKER_LOST_SECONDS", 30.0)
STRUCTURE_HEAVY_TASKS = {
    "structure_extraction",
    "full_pipeline",
    "region_extraction",
    "sar_recovery",
}
task_manager = create_task_manager()


def _iter_celery_requests(payload: Any) -> Iterable[dict]:
    if not isinstance(payload, dict):
        return []
    requests = []
    for items in payload.values():
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict):
                request = item.get("request") if isinstance(item.get("request"), dict) else item
                requests.append(request)
    return requests


def _active_celery_task_ids() -> set[str] | None:
    def inspect_state(state):
        inspector = celery_app.control.inspect(timeout=1.0)
        return getattr(inspector, state)()

    try:
        with ThreadPoolExecutor(max_workers=3) as executor:
            payloads = list(executor.map(inspect_state, ('active', 'reserved', 'scheduled')))
    except Exception as exc:
        print(f"Queue dispatcher could not inspect Celery workers: {exc}", flush=True)
        return None
    if any(not isinstance(payload, dict) or not payload for payload in payloads):
        return None
    if any(payload.keys() != payloads[0].keys() for payload in payloads[1:]):
        return None
    active_ids: set[str] = set()
    for payload in payloads:
        for request in _iter_celery_requests(payload):
            args = request.get("args")
            if isinstance(args, (list, tuple)) and args:
                active_ids.add(str(args[0]))
            elif isinstance(args, str):
                for token in args.replace("'", " ").replace('"', " ").replace("[", " ").replace("]", " ").split():
                    if len(token) == 32:
                        active_ids.add(token)
    return active_ids


def prune_stale_inflight() -> int:
    now = time.time()
    pruned = 0
    active = None
    inspected = False
    for claim in inflight_claims():
        task_id, claim_id, claimed_at, lease_until = claim
        if now - (lease_until or claimed_at) < WORKER_LOST_SECONDS:
            continue
        task = task_manager.get(task_id)
        if task.status in TERMINAL_STATUSES or task.status == "awaiting_perception":
            pruned += clear_inflight(task_id, claim_id)
            continue
        if not inspected:
            active = _active_celery_task_ids()
            inspected = True
        if active is None or task_id in active:
            continue
        if requeue_front(task_id, claim_id, manager=task_manager):
            record_queue_event(task_id, "requeued", reason="expired_claim")
            pruned += 1
    return pruned


def dispatch_once(*, recover: bool = True) -> int:
    if recover and (pruned := prune_stale_inflight()):
        print(f"Queue dispatcher released {pruned} stale claim(s)", flush=True)
    dispatched = 0
    while True:
        job = claim_next_job(MAX_RUNNING, STRUCTURE_MAX_RUNNING, STRUCTURE_HEAVY_TASKS)
        if not job:
            break
        task_id = job["task_id"]
        claim_id = job["claim_id"]
        record_queue_event(task_id, "claimed", claim_id=claim_id, enqueued_at=job.get("created_at"))
        try:
            celery_app.send_task(
                "frontend.backend.celery_tasks.run_queued_task",
                args=[task_id],
                headers={"claim_id": claim_id},
                queue="compute",
            )
        except Exception as exc:
            requeued = requeue_front(task_id, claim_id)
            record_queue_event(
                task_id, "publish_failed", claim_id=claim_id, error_type=type(exc).__name__, requeued=requeued,
            )
            raise
        dispatched += 1
    return dispatched


def main() -> None:
    print(
        f"Queue dispatcher started: max_running={MAX_RUNNING}, "
        f"structure_max_running={STRUCTURE_MAX_RUNNING}, poll={POLL_SECONDS}s",
        flush=True,
    )
    next_recovery = 0.0
    while True:
        now = time.monotonic()
        recover = now >= next_recovery
        if recover:
            next_recovery = now + RECOVERY_INTERVAL_SECONDS
        try:
            dispatch_once(recover=recover)
        except Exception as exc:
            print(f"Queue dispatcher error: {exc}", flush=True)
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
