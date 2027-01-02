from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from collections import Counter as _Counter, defaultdict
from typing import Any

from utils.file_utils import forget_jsonl, read_jsonl

_METER_LOCK = threading.Lock()
METER_DIR = os.environ.get("METER_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "output", "metering")

_MODEL_LEDGER = "model_usage.jsonl"
_PERCEPTION_LEDGER = "perception_events.jsonl"
_PERCEPTION_EVENTS = ("issued", "served", "answered", "reasked", "rejected", "unanswered", "merged")
_ANSWERED = ("answered", "merged")
_API = {"since": time.time(), "calls": 0, "errors": 0}
_API_ENDPOINTS: dict[str, dict[str, Any]] = {}


def _ledger_path(name: str) -> str:
    return os.path.join(METER_DIR, name)


def record_api(endpoint: str, method: str, status_code: int, elapsed_ms: int) -> None:
    failed = status_code >= 400
    with _METER_LOCK:
        _API["calls"] += 1
        _API["errors"] += failed
        bucket = _API_ENDPOINTS.setdefault(f"{method} {endpoint}", {"calls": 0, "errors": 0, "total_ms": 0, "max_ms": 0})
        bucket["calls"] += 1
        bucket["errors"] += failed
        bucket["total_ms"] += elapsed_ms
        bucket["max_ms"] = max(bucket["max_ms"], elapsed_ms)


def api_summary() -> dict[str, Any]:
    with _METER_LOCK:
        endpoints = {key: {**bucket, "avg_ms": round(bucket["total_ms"] / bucket["calls"], 1)}
                     for key, bucket in _API_ENDPOINTS.items()}
        return {"since": _API["since"], "calls": _API["calls"], "errors": _API["errors"], "by_endpoint": endpoints}


def record_model(task_name: str, channel: str, ok: bool, attempts: int,
                 elapsed_ms: int, usage: dict | None = None,
                 provider: str = "", task_id: str = "", request_id: str = "") -> None:
    usage = usage or {}
    record = {
        "ts": time.time(),
        "task_name": task_name,
        "channel": channel,
        "ok": ok,
        "attempts": attempts,
        "elapsed_ms": int(elapsed_ms),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "provider": provider,
        "task_id": task_id,
        "request_id": request_id,
    }
    with _METER_LOCK:
        os.makedirs(METER_DIR, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with open(_ledger_path(_MODEL_LEDGER), "a", encoding="utf-8") as handle:
            handle.write(line)
        if task_id.isalnum():
            path = _ledger_path(os.path.join("tasks", f"{task_id}.jsonl"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(line)


def record_perception(event: str, request_id: str, task_name: str, *, task_id: str = "",
                     elapsed_ms: int | None = None, usage: dict | None = None,
                     model: str = "", detail: str = "", batch_id: str = "") -> None:
    if event not in _PERCEPTION_EVENTS:
        raise ValueError(f"unknown perception event: {event}")
    usage = usage or {}
    record = {
        "ts": time.time(),
        "event": event,
        "request_id": request_id,
        "task_name": task_name,
        "task_id": task_id,
        "elapsed_ms": elapsed_ms,
        "model": model,
        "detail": detail,
        "batch_id": batch_id,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }
    with _METER_LOCK:
        os.makedirs(METER_DIR, exist_ok=True)
        with open(_ledger_path(_PERCEPTION_LEDGER), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


_NON_PRODUCTION_TASKS = {"test", "multi-image-test", "task_x", "roles", "classify", ""}


def _production_providers() -> frozenset[str]:
    import constants

    names = (getattr(constants, "VISUAL_MODEL_NAME", None), getattr(constants, "LLM_OPENAI_COMPATIBLE_MODEL_NAME", None))
    return frozenset({"", "agent", *(str(name) for name in names if name)})


def _is_production(row: dict) -> bool:
    return (row.get("task_name") not in _NON_PRODUCTION_TASKS
            and str(row.get("provider") or "") in _production_providers())


def _read_ledger(name: str) -> list[dict]:
    return read_jsonl(_ledger_path(name))


def task_usage(task_id: str) -> dict:
    answered, turns = set(), {}
    deployment_tokens = []
    deployment_calls = 0
    records = _read_ledger(os.path.join("tasks", f"{task_id}.jsonl")) if task_id.isalnum() else []
    for row in records:
        if row.get("provider") == "agent":
            if row.get("ok") and row.get("request_id"):
                answered.add(row["request_id"])
            continue
        deployment_calls += 1
        if type(row.get("total_tokens")) is int:
            deployment_tokens.append(row["total_tokens"])
    for row in _read_ledger(_PERCEPTION_LEDGER):
        if row.get("task_id") == task_id and row.get("event") in _ANSWERED:
            answered.add(row["request_id"])
            if row.get("batch_id") and row.get("total_tokens") is not None:
                turns[row["batch_id"]] = row["total_tokens"]
    return {
        "answered_requests": len(answered) if records or answered else None,
        "agent_tokens": sum(turns.values()) if turns else None,
        "deployment_calls": deployment_calls,
        "deployment_tokens": sum(deployment_tokens) if deployment_tokens else None,
        "deployment_token_calls": len(deployment_tokens),
    }


def forget_task(task_id: str) -> None:
    if task_id.isalnum():
        path = _ledger_path(os.path.join("tasks", f"{task_id}.jsonl"))
        forget_jsonl(path)
        with contextlib.suppress(OSError):
            os.unlink(path)


def summary(since_ts: float | None = None) -> dict[str, Any]:
    model_rows = [r for r in _read_ledger(_MODEL_LEDGER) if _is_production(r)]
    if since_ts is not None:
        model_rows = [r for r in model_rows if r.get("ts", 0) >= since_ts]

    model_by_task: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "ok": 0, "attempts": 0, "total_ms": 0,
                 "prompt_tokens": 0, "completion_tokens": 0,
                 "total_tokens": 0, "token_calls": 0})
    for row in model_rows:
        key = f'{row.get("task_name", "?")} [{row.get("channel", "?")}]'
        bucket = model_by_task[key]
        bucket["calls"] += 1
        if row.get("ok"):
            bucket["ok"] += 1
        bucket["attempts"] += row.get("attempts", 0)
        bucket["total_ms"] += row.get("elapsed_ms", 0)
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = row.get(field)
            if isinstance(value, (int, float)):
                bucket[field] += value
        if isinstance(row.get("total_tokens"), (int, float)):
            bucket["token_calls"] += 1
    result_models = {}
    for key, bucket in model_by_task.items():
        entry = dict(bucket)
        if bucket["calls"]:
            entry["avg_ms"] = round(bucket["total_ms"] / bucket["calls"], 1)
        if bucket["token_calls"]:
            entry["avg_total_tokens"] = round(
                bucket["total_tokens"] / bucket["token_calls"], 1)
        result_models[key] = entry

    api = api_summary()
    totals = {
        "api_calls": api["calls"],
        "api_errors": api["errors"],
        "api_since": api["since"],
        "model_calls": len(model_rows),
        "model_ok": sum(1 for r in model_rows if r.get("ok")),
        "model_tokens": sum(r.get("total_tokens") or 0 for r in model_rows
                            if isinstance(r.get("total_tokens"), (int, float))),
        "model_ms": sum(r.get("elapsed_ms", 0) for r in model_rows),
    }
    return {"totals": totals,
            "api_by_endpoint": api["by_endpoint"],
            "model_by_task": result_models}


def _distribution(values: list[float]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    pick = lambda q: ordered[min(len(ordered) - 1, int(len(ordered) * q))]
    return {"count": len(ordered), "median_ms": pick(0.5), "p90_ms": pick(0.9), "max_ms": ordered[-1],
            "avg_ms": round(sum(ordered) / len(ordered), 1)}


def perception_summary(since_ts: float | None = None, task_id: str = "") -> dict[str, Any]:
    rows = _read_ledger(_PERCEPTION_LEDGER)
    if since_ts is not None:
        rows = [r for r in rows if r.get("ts", 0) >= since_ts]
    if task_id:
        rows = [r for r in rows if r.get("task_id") == task_id]
    calls: dict[str, dict] = {}
    batches: dict[str, dict] = {}
    for row in rows:
        request_id = row.get("request_id")
        if not request_id:
            continue
        call = calls.setdefault(request_id, {"task_name": row.get("task_name", ""), "task_id": row.get("task_id", ""),
                                             "events": []})
        call["events"].append(row)
        if row.get("batch_id") and row.get("total_tokens") is not None:
            batches[row["batch_id"]] = {"total_tokens": row["total_tokens"], "prompt_tokens": row.get("prompt_tokens") or 0,
                                        "completion_tokens": row.get("completion_tokens") or 0, "model": row.get("model", "")}

    def grouped(key_of):
        groups = {}
        for call in calls.values():
            events = call["events"]
            names = {e["event"] for e in events}
            bucket = groups.setdefault(key_of(call), {
                "issued": 0, "answered": 0, "merged": 0, "reasked": 0, "unanswered": 0, "served": 0,
                "answer_latency": [], "wait_gave_up": []})
            bucket["served"] += sum(1 for e in events if e["event"] == "served")
            if "issued" not in names and "merged" not in names:
                continue
            bucket["issued"] += 1
            if "merged" in names:
                bucket["merged"] += 1
            if "answered" in names or "merged" in names:
                bucket["answered"] += 1
                bucket["answer_latency"] += [e["elapsed_ms"] for e in events
                                             if e["event"] in ("answered", "merged") and e.get("elapsed_ms") is not None]
            if "reasked" in names:
                bucket["reasked"] += 1
            if "unanswered" in names and "answered" not in names and "merged" not in names:
                bucket["unanswered"] += 1
                bucket["wait_gave_up"] += [e["elapsed_ms"] for e in events if e["event"] == "unanswered" and e.get("elapsed_ms") is not None]
        result = {}
        for key, bucket in groups.items():
            issued = bucket["issued"] or 1
            result[key] = {
                "calls": bucket["issued"], "answered": bucket["answered"], "merged": bucket["merged"],
                "reasked": bucket["reasked"], "unanswered": bucket["unanswered"], "cache_hits": bucket["served"],
                "answer_rate": round(bucket["answered"] / issued, 4) if bucket["issued"] else None,
                "reask_rate": round(bucket["reasked"] / issued, 4) if bucket["issued"] else None,
                "latency": _distribution(bucket["answer_latency"]),
                "gave_up_after": _distribution(bucket["wait_gave_up"]),
            }
        return result

    tokens = list(batches.values())
    by_day = {}
    for row in rows:
        if row.get("event") in ("issued", "answered", "merged", "reasked", "unanswered"):
            day = time.strftime("%Y-%m-%d", time.localtime(row["ts"]))
            by_day.setdefault(day, _Counter())[row["event"]] += 1
    models = _Counter(t["model"] for t in tokens if t["model"])
    return {
        "totals": {
            "events": len(rows), "calls": sum(1 for c in calls.values() if {e["event"] for e in c["events"]} & {"issued", "merged"}),
            "token_batches": len(tokens),
            "prompt_tokens": sum(t["prompt_tokens"] for t in tokens) if tokens else None,
            "completion_tokens": sum(t["completion_tokens"] for t in tokens) if tokens else None,
            "total_tokens": sum(t["total_tokens"] for t in tokens) if tokens else None,
            "avg_tokens_per_batch": round(sum(t["total_tokens"] for t in tokens) / len(tokens), 1) if tokens else None,
            "models": dict(models),
        },
        "by_task_name": grouped(lambda c: c["task_name"]),
        "by_document": grouped(lambda c: c["task_id"]),
        "by_day": {day: dict(counter) for day, counter in sorted(by_day.items())},
    }
