from __future__ import annotations

import json
import time
from pathlib import Path

from .task_manager import Task


FULL_PIPELINE_PLAN = (
    "Locate sequence, structure and measurement pages",
    "Extract structures and confirm endpoints",
    "Extract measurements",
    "Prepare results for review",
)

_RESULT_COUNTS = {
    "structure_records_count": "structures",
    "sequence_records_count": "sequences",
    "assay_records_count": "measurements",
}


def execution_status(task: Task, directory: Path) -> dict:
    from utils.metering import task_usage

    now_ms = int(time.time() * 1000)
    steps = {}
    child_started = (task.metadata or {}).get("child_started_at") or 0
    try:
        with (directory / "task_steps.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                key = (row["step"], row["started_at_ms"])
                steps[key] = row
    except FileNotFoundError:
        pass

    timeline = {}
    for (name, started), entry in sorted(steps.items(), key=lambda item: item[0][1]):
        state = entry["status"]
        elapsed = entry.get("elapsed_ms")
        if state == "running":
            if task.status not in {"running", "awaiting_perception"} or started < child_started * 1000 - 1000:
                state = "interrupted"
            else:
                elapsed = max(0, now_ms - started)
        step = timeline.setdefault(name, {"name": name, "status": state, "elapsed_ms": None, "attempts": 0})
        step["status"] = state
        step["attempts"] += 1
        if elapsed is not None:
            step["elapsed_ms"] = (step["elapsed_ms"] or 0) + elapsed

    params = task.params or {}
    counts = {name: params[key] for key, name in _RESULT_COUNTS.items() if key in params}
    counts.update({
        name: len(params[key])
        for key, name in (
            ("detected_sequence_pages", "sequence_pages"),
            ("detected_structure_pages", "structure_pages"),
            ("detected_assay_pages", "measurement_pages"),
        )
        if isinstance(params.get(key), list)
    })
    return {
        "plan": list(FULL_PIPELINE_PLAN) if task.type == "full_pipeline" else [],
        "steps": list(timeline.values()),
        "result_counts": counts,
        "usage": task_usage(task.id),
    }
