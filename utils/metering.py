from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict
from typing import Any

_METER_LOCK = threading.Lock()
METER_DIR = os.environ.get("METER_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "output", "metering")

_API_LEDGER = "api_usage.jsonl"
_MODEL_LEDGER = "model_usage.jsonl"


def _ledger_path(name: str) -> str:
    return os.path.join(METER_DIR, name)


def record_api(endpoint: str, method: str, status_code: int,
               elapsed_ms: int, caller: str = "") -> None:
    record = {
        "ts": time.time(),
        "endpoint": endpoint,
        "method": method,
        "status": status_code,
        "elapsed_ms": int(elapsed_ms),
        "caller": caller,
    }
    with _METER_LOCK:
        os.makedirs(METER_DIR, exist_ok=True)
        with open(_ledger_path(_API_LEDGER), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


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


def _read_ledger(name: str) -> list[dict]:
    path = _ledger_path(name)
    if not os.path.isfile(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out



def task_usage(task_id: str) -> dict:
    answered = set()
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
    return {
        "answered_requests": len(answered) if records else None,
        "agent_tokens": None,
        "deployment_calls": deployment_calls,
        "deployment_tokens": sum(deployment_tokens) if deployment_tokens else None,
        "deployment_token_calls": len(deployment_tokens),
    }

def summary(since_ts: float | None = None) -> dict[str, Any]:
    api_rows = _read_ledger(_API_LEDGER)
    model_rows = _read_ledger(_MODEL_LEDGER)
    if since_ts is not None:
        api_rows = [r for r in api_rows if r.get("ts", 0) >= since_ts]
        model_rows = [r for r in model_rows if r.get("ts", 0) >= since_ts]

    api_by_endpoint: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "errors": 0, "total_ms": 0, "max_ms": 0})
    for row in api_rows:
        key = f'{row.get("method", "?")} {row.get("endpoint", "?")}'
        bucket = api_by_endpoint[key]
        bucket["calls"] += 1
        if row.get("status", 0) >= 400:
            bucket["errors"] += 1
        ms = row.get("elapsed_ms", 0)
        bucket["total_ms"] += ms
        bucket["max_ms"] = max(bucket["max_ms"], ms)
    for bucket in api_by_endpoint.values():
        bucket["avg_ms"] = (round(bucket["total_ms"] / bucket["calls"], 1)
                            if bucket["calls"] else 0)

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

    totals = {
        "api_calls": len(api_rows),
        "api_errors": sum(1 for r in api_rows if r.get("status", 0) >= 400),
        "model_calls": len(model_rows),
        "model_ok": sum(1 for r in model_rows if r.get("ok")),
        "model_tokens": sum(r.get("total_tokens") or 0 for r in model_rows
                            if isinstance(r.get("total_tokens"), (int, float))),
        "model_ms": sum(r.get("elapsed_ms", 0) for r in model_rows),
    }
    return {"totals": totals,
            "api_by_endpoint": dict(api_by_endpoint),
            "model_by_task": result_models}
