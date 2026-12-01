from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional

import redis

from utils.model_harness import append_jsonl

from .task_manager import TASK_KEY_PREFIX, create_redis_client

if TYPE_CHECKING:
    from .task_manager import RedisTaskManager

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
WORK_QUEUE_KEY_PREFIX = os.getenv("WORK_QUEUE_KEY_PREFIX", f"{TASK_KEY_PREFIX}:work_queue")
TASK_EXECUTION_LOCK_SECONDS = int(os.getenv("QUEUE_TASK_EXECUTION_LOCK_SECONDS", "60") or "60")


def record_queue_event(task_id: str, event: str, **fields: Any) -> None:
    path = Path(__file__).resolve().parent / "data" / "tasks" / task_id / "task_queue.jsonl"
    append_jsonl(path, {"event": event, "at_ms": time.time_ns() // 1_000_000, **fields})


_ENQUEUE_SCRIPT = """
if not redis.call('SET', KEYS[4], ARGV[2], 'NX') then
  return 0
end
redis.call('RPUSH', KEYS[3], ARGV[1])
if redis.call('SADD', KEYS[2], ARGV[3]) == 1 then
  redis.call('RPUSH', KEYS[1], ARGV[3])
end
return 1
"""

_CLAIM_NEXT_SCRIPT = """
if redis.call('SCARD', KEYS[3]) >= tonumber(ARGV[3]) then
  return nil
end

local restricted = {}
for i = 6, #ARGV do
  restricted[ARGV[i]] = true
end
local restricted_running = 0
local partition_running = {}
for _, task_id in ipairs(redis.call('SMEMBERS', KEYS[3])) do
  local raw = redis.call('GET', ARGV[2] .. task_id)
  if raw then
    local job = cjson.decode(raw)
    local partition = job.partition_id
    partition_running[partition] = (partition_running[partition] or 0) + 1
    if restricted[job.task_name] then
      restricted_running = restricted_running + 1
    end
  end
end
local allow_restricted = restricted_running < tonumber(ARGV[4])

local function take_job(queue_key)
  if allow_restricted then
    while true do
      local task_id = redis.call('LPOP', queue_key)
      if not task_id then return nil end
      local raw = redis.call('GET', ARGV[2] .. task_id)
      if raw and redis.call('SISMEMBER', KEYS[3], task_id) == 0 then
        return task_id, raw
      end
    end
  end
  local offset = 0
  while true do
    local batch = redis.call('LRANGE', queue_key, offset, offset + 127)
    if #batch == 0 then return nil end
    local keys = {}
    for i, task_id in ipairs(batch) do
      keys[i] = ARGV[2] .. task_id
    end
    local jobs = redis.call('MGET', unpack(keys))
    local removed = 0
    for i, task_id in ipairs(batch) do
      local raw = jobs[i]
      if not raw or redis.call('SISMEMBER', KEYS[3], task_id) == 1 then
        removed = removed + redis.call('LREM', queue_key, 1, task_id)
      elseif not restricted[cjson.decode(raw).task_name] then
        redis.call('LREM', queue_key, 1, task_id)
        return task_id, raw
      end
    end
    if #batch < 128 then return nil end
    offset = offset + #batch - removed
  end
end

local partitions = redis.call('LRANGE', KEYS[1], 0, -1)
for priority = 1, 2 do
  for _, partition_id in ipairs(partitions) do
    local is_idle = not partition_running[partition_id]
    local serial_partition = string.sub(partition_id, 1, 4) == "pdf:" or string.sub(partition_id, 1, 7) == "patent:"
    if (priority == 1 and is_idle) or (priority == 2 and not is_idle and not serial_partition) then
      local queue_key = ARGV[1] .. partition_id .. ':queue'
      local task_id, raw = take_job(queue_key)
      if redis.call('LLEN', queue_key) == 0 then
        redis.call('LREM', KEYS[1], 0, partition_id)
        redis.call('SREM', KEYS[2], partition_id)
      elseif task_id then
        redis.call('LREM', KEYS[1], 0, partition_id)
        redis.call('RPUSH', KEYS[1], partition_id)
      end
      if task_id then
        redis.call('HSET', KEYS[4], task_id, ARGV[5])
        redis.call('SADD', KEYS[3], task_id)
        return raw
      end
    end
  end
end

return nil
"""

_CANCEL_QUEUED_SCRIPT = """
if redis.call('SISMEMBER', KEYS[5], ARGV[1]) == 1 then
  return 0
end
local removed = redis.call('LREM', KEYS[3], 0, ARGV[1])
redis.call('DEL', KEYS[4])
if redis.call('LLEN', KEYS[3]) == 0 then
  redis.call('SREM', KEYS[2], ARGV[2])
  redis.call('LREM', KEYS[1], 0, ARGV[2])
end
return removed
"""

_REQUEUE_FRONT_SCRIPT = """
local raw = redis.call('GET', KEYS[4])
if not raw or redis.call('LPOS', KEYS[3], ARGV[1]) then
  return 0
end
if ARGV[3] == '1' then
  redis.call('DEL', KEYS[7])
elseif redis.call('EXISTS', KEYS[7]) == 1 then
  return 0
end
redis.call('LPUSH', KEYS[3], ARGV[1])
redis.call('SREM', KEYS[5], ARGV[1])
redis.call('HDEL', KEYS[6], ARGV[1])
if redis.call('SADD', KEYS[2], ARGV[2]) == 1 then
  redis.call('LPUSH', KEYS[1], ARGV[2])
end
return 1
"""


_RESERVE_ORPHAN_SCRIPT = """
if redis.call('EXISTS', KEYS[1]) == 0 or redis.call('LPOS', KEYS[2], ARGV[1]) then
  return 0
end
if redis.call('SADD', KEYS[3], ARGV[1]) == 0 then return 0 end
redis.call('HSET', KEYS[4], ARGV[1], 'recovering')
return 1
"""


_REDIS_CLIENT: redis.Redis | None = None
_REDIS_CLIENT_LOCK = threading.Lock()


def get_redis() -> redis.Redis:
    """Shared client: redis-py connections are pooled and thread-safe, and a
    single client avoids building a new pool per call."""
    global _REDIS_CLIENT
    if _REDIS_CLIENT is None:
        with _REDIS_CLIENT_LOCK:
            if _REDIS_CLIENT is None:
                _REDIS_CLIENT = create_redis_client(REDIS_URL, decode_responses=True)
    return _REDIS_CLIENT


def partitions_key() -> str:
    return f"{WORK_QUEUE_KEY_PREFIX}:partitions"


def active_partitions_key() -> str:
    return f"{WORK_QUEUE_KEY_PREFIX}:active_partitions"


def inflight_key() -> str:
    return f"{WORK_QUEUE_KEY_PREFIX}:inflight"


def claims_key() -> str:
    return f"{WORK_QUEUE_KEY_PREFIX}:claims"


def execution_lock_key(task_id: str) -> str:
    return f"{WORK_QUEUE_KEY_PREFIX}:execution_lock:{task_id}"


def partition_queue_key(partition_id: str) -> str:
    return f"{WORK_QUEUE_KEY_PREFIX}:partition:{partition_id}:queue"


def partition_queue_prefix() -> str:
    return f"{WORK_QUEUE_KEY_PREFIX}:partition:"


def job_key(task_id: str) -> str:
    return f"{WORK_QUEUE_KEY_PREFIX}:job:{task_id}"


def job_prefix() -> str:
    return f"{WORK_QUEUE_KEY_PREFIX}:job:"


def iter_job_task_ids() -> Iterable[str]:
    """Yield task ids that still have a persisted queue job payload."""
    prefix = job_prefix()
    for key in get_redis().scan_iter(f"{prefix}*"):
        if key.startswith(prefix):
            yield key[len(prefix):]


def _enqueue(redis_connection, task_id, task_name, partition_id, args, kwargs):
    payload = {
        "task_id": task_id,
        "task_name": task_name,
        "partition_id": partition_id,
        "args": args or [],
        "kwargs": kwargs or {},
        "created_at": datetime.utcnow().isoformat(),
    }
    return redis_connection.eval(
        _ENQUEUE_SCRIPT,
        4,
        partitions_key(),
        active_partitions_key(),
        partition_queue_key(partition_id),
        job_key(task_id),
        task_id,
        json.dumps(payload, ensure_ascii=False),
        partition_id,
    )


def enqueue_task(
    task_id: str,
    task_name: str,
    partition_id: str,
    args: Optional[List[Any]] = None,
    kwargs: Optional[Dict[str, Any]] = None,
    *,
    transaction=None,
) -> None:
    connection = transaction if transaction is not None else get_redis()
    _enqueue(connection, task_id, task_name, partition_id or "unknown", args, kwargs)


def queue_perception_resume(
    manager: RedisTaskManager,
    task_id: str,
    task_name: str,
    partition_id: str,
    *,
    args: List[Any],
    kwargs: Optional[Dict[str, Any]] = None,
    resumable_statuses: frozenset[str] = frozenset({"awaiting_perception"}),
    identity_key: str | None = None,
) -> bool:
    from .task_manager import _task_from_storage, _task_summary_payload, _task_to_storage

    task_key = manager.task_key(task_id)
    summary_key = manager.task_summary_key(task_id)
    job = job_key(task_id)
    lock = execution_lock_key(task_id)
    while True:
        with manager.redis.pipeline() as pipe:
            try:
                pipe.watch(task_key, job, lock)
                if identity_key:
                    pipe.watch(identity_key)
                    if pipe.get(identity_key) != task_id.encode():
                        return False
                raw = pipe.get(task_key)
                if raw is None or pipe.exists(job, lock):
                    return False
                task = _task_from_storage(raw)
                if task.status not in resumable_statuses:
                    return False
                from_status = task.status
                task.status = "pending"
                task.archived_at = None
                task.message = "Resuming after perception answers" if from_status == "awaiting_perception" else "Resume queued"
                task.error = None
                if from_status != "awaiting_perception":
                    task.params.pop("measurement_review_failures", None)
                    task.work_progress = None
                    if task.progress >= 1.0:
                        task.progress = 0.0
                task.updated_at = datetime.utcnow()
                task.metadata["queue_partition"] = partition_id
                pipe.multi()
                _enqueue(pipe, task_id, task_name, partition_id, args, kwargs)
                pipe.set(task_key, _task_to_storage(task))
                pipe.set(summary_key, json.dumps(_task_summary_payload(task), ensure_ascii=False))
                queued, _, _ = pipe.execute()
                return bool(queued)
            except redis.exceptions.WatchError:
                continue


def get_job(task_id: str) -> Optional[Dict[str, Any]]:
    raw = get_redis().get(job_key(task_id))
    if not raw:
        return None
    return json.loads(raw)


def clear_inflight(task_id: str) -> None:
    r = get_redis()
    pipe = r.pipeline()
    pipe.srem(inflight_key(), task_id)
    pipe.hdel(claims_key(), task_id)
    pipe.delete(job_key(task_id))
    pipe.execute()


def finish_execution(task_id: str, token: str) -> None:
    get_redis().eval(
        """
        if redis.call('GET', KEYS[1]) ~= ARGV[2] then return 0 end
        redis.call('DEL', KEYS[1], KEYS[2])
        redis.call('SREM', KEYS[3], ARGV[1])
        redis.call('HDEL', KEYS[4], ARGV[1])
        return 1
        """,
        4, execution_lock_key(task_id), job_key(task_id), inflight_key(), claims_key(), task_id, token,
    )


def acquire_execution_lock(task_id: str, ttl_seconds: Optional[int] = None, *, claim_id: str = "") -> Optional[str]:
    """Return a lock token when this worker may execute task_id.

    The claim must still be the task's current one, so a delivery overtaken
    by a requeue or a restart does not run. An existing lease remains
    authoritative until its owner releases it or it expires.
    """
    token = uuid.uuid4().hex
    lease = execution_lease_seconds(ttl_seconds)
    acquired = get_redis().eval(
        """
        if redis.call('SISMEMBER', KEYS[1], ARGV[1]) == 0 then return 0 end
        if (redis.call('HGET', KEYS[2], ARGV[1]) or '') ~= ARGV[2] then return 0 end
        if not redis.call('SET', KEYS[3], ARGV[3], 'EX', ARGV[4], 'NX') then return 0 end
        return 1
        """,
        3, inflight_key(), claims_key(), execution_lock_key(task_id),
        task_id, claim_id, token, lease,
    )
    return token if acquired else None


def has_execution_lock(task_id: str) -> bool:
    return bool(get_redis().exists(execution_lock_key(task_id)))


def execution_lease_seconds(ttl_seconds: int | None = None) -> int:
    return max(60, int(TASK_EXECUTION_LOCK_SECONDS if ttl_seconds is None else ttl_seconds))


def renew_execution_lock(task_id: str, token: str, ttl_seconds: int | None = None) -> bool:
    return bool(get_redis().eval(
        """
        if redis.call('GET', KEYS[1]) ~= ARGV[1] then return 0 end
        return redis.call('EXPIRE', KEYS[1], ARGV[2])
        """,
        1, execution_lock_key(task_id), token, execution_lease_seconds(ttl_seconds),
    ))


def release_execution_lock(task_id: str, token: Optional[str] = None) -> None:
    r = get_redis()
    key = execution_lock_key(task_id)
    if token is None:
        r.delete(key)
        return
    pipe = r.pipeline()
    while True:
        try:
            pipe.watch(key)
            current = pipe.get(key)
            if current != token:
                pipe.unwatch()
                return
            pipe.multi()
            pipe.delete(key)
            pipe.execute()
            return
        except redis.WatchError:
            continue


def inflight_task_ids() -> List[str]:
    return list(get_redis().smembers(inflight_key()) or [])


def inflight_count() -> int:
    return int(get_redis().scard(inflight_key()) or 0)


def is_task_queued(task_id: str, partition_id: Optional[str] = None) -> bool:
    r = get_redis()
    if partition_id and r.lpos(partition_queue_key(partition_id), task_id) is not None:
        return True
    partitions = [item for item in r.lrange(partitions_key(), 0, -1) if item != partition_id]
    if not partitions:
        return False
    pipe = r.pipeline(transaction=False)
    for candidate in partitions:
        pipe.lpos(partition_queue_key(candidate), task_id)
    return any(position is not None for position in pipe.execute())


def cancel_queued_task(task_id: str) -> bool:
    """Remove a task from the Redis dispatch queue if it has not started."""
    r = get_redis()
    job = get_job(task_id)
    if not job:
        return False
    partition_id = job.get("partition_id") or "unknown"
    return bool(r.eval(
        _CANCEL_QUEUED_SCRIPT,
        5,
        partitions_key(),
        active_partitions_key(),
        partition_queue_key(partition_id),
        job_key(task_id),
        inflight_key(),
        task_id,
        partition_id,
    ))


_QUEUE_POSITIONS_CACHE: tuple[float, Dict[str, int]] | None = None
_QUEUE_POSITIONS_TTL_SECONDS = float(os.getenv("QUEUE_POSITIONS_TTL_SECONDS", "2") or "2")


def _read_partition_queues() -> dict[str, list[str]]:
    r = get_redis()
    partitions = r.lrange(partitions_key(), 0, -1)
    pipe = r.pipeline(transaction=False)
    for partition in partitions:
        pipe.lrange(partition_queue_key(partition), 0, -1)
    return dict(zip(partitions, pipe.execute(), strict=True))


def queued_task_ids() -> set[str]:
    return {task_id for partition in _read_partition_queues().values() for task_id in partition}


def inflight_jobs() -> list[dict]:
    ids = inflight_task_ids()
    if not ids:
        return []
    return [json.loads(raw) for raw in get_redis().mget([job_key(task_id) for task_id in ids]) if raw]


def get_queue_positions(*, task_id: str | None = None) -> Dict[str, int]:
    global _QUEUE_POSITIONS_CACHE
    cached = _QUEUE_POSITIONS_CACHE
    if (cached is not None and time.monotonic() - cached[0] < _QUEUE_POSITIONS_TTL_SECONDS
            and (task_id is None or task_id in cached[1])):
        return cached[1]
    active_partitions = {job["partition_id"] for job in inflight_jobs()}
    queues = _read_partition_queues()
    idle = [queue for partition, queue in queues.items() if queue and partition not in active_partitions]
    busy = [queue for partition, queue in queues.items() if queue and partition in active_partitions]
    ordered = [queue[0] for queue in idle]
    remaining = deque(deque(queue) for queue in [*busy, *(queue[1:] for queue in idle)] if queue)
    while remaining:
        queue = remaining.popleft()
        ordered.append(queue.popleft())
        if queue:
            remaining.append(queue)
    positions = {task_id: index for index, task_id in enumerate(ordered, 1)}
    _QUEUE_POSITIONS_CACHE = (time.monotonic(), positions)
    return positions


def claim_next_job(
    max_running: int,
    restricted_limit: int,
    restricted_tasks: Iterable[str],
) -> Optional[Dict[str, Any]]:
    r = get_redis()
    claim_id = uuid.uuid4().hex
    raw = r.eval(
        _CLAIM_NEXT_SCRIPT,
        4,
        partitions_key(),
        active_partitions_key(),
        inflight_key(),
        claims_key(),
        partition_queue_prefix(),
        job_prefix(),
        max_running,
        restricted_limit,
        claim_id,
        *sorted(restricted_tasks),
    )
    if raw:
        return {**json.loads(raw), "claim_id": claim_id}
    return None


def reserve_orphan(task_id: str, partition_id: str) -> bool:
    return bool(get_redis().eval(
        _RESERVE_ORPHAN_SCRIPT, 4,
        job_key(task_id), partition_queue_key(partition_id), inflight_key(), claims_key(), task_id,
    ))


def requeue_front(task_id: str, *, recover: bool = False) -> bool:
    job = get_job(task_id)
    if not job:
        clear_inflight(task_id)
        return False
    partition_id = job.get("partition_id") or "unknown"
    r = get_redis()
    return bool(
        r.eval(
            _REQUEUE_FRONT_SCRIPT,
            7,
            partitions_key(),
            active_partitions_key(),
            partition_queue_key(partition_id),
            job_key(task_id),
            inflight_key(),
            claims_key(),
            execution_lock_key(task_id),
            task_id,
            partition_id,
            int(recover),
        )
    )
