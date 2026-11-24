from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_PIPELINE_LOCK_PATH = (
    PROJECT_ROOT / "frontend" / "backend" / "data" / "tasks" / ".full_pipeline.lock"
)


@contextlib.contextmanager
def _pipeline_slot():
    """The vision model serves one call at a time; concurrent pipelines
    starve each other, so full pipelines hold this slot one at a time."""
    _PIPELINE_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_PIPELINE_LOCK_PATH, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def _load_job(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError("Job payload must be a JSON object")
    return payload


async def _run_job(job: dict) -> None:
    from . import main

    task_id = str(job.get("task_id") or "")
    task_name = str(job.get("task_name") or "")
    args = job.get("args") or []
    kwargs = job.get("kwargs") or {}
    if not task_id:
        raise ValueError("Missing task_id")
    if not isinstance(args, list):
        raise ValueError("Job args must be a list")
    if not isinstance(kwargs, dict):
        raise ValueError("Job kwargs must be an object")

    task_record = main.task_manager.get(task_id)
    if task_record is not None and task_record.status in {"completed", "failed", "canceled"}:
        return

    if task_record is not None and "assemble_markush" in (task_record.params or {}):
        os.environ['BCI_MARKUSH_ASSEMBLY'] = '1' if task_record.params['assemble_markush'] else '0'

    from utils.perception_provider import set_provider, set_task_id
    if task_record is not None:
        set_provider((task_record.params or {}).get('perception_provider')
                     or os.environ.get('PERCEPTION_PROVIDER') or 'gemma')
    set_task_id(task_id)
    main._install_perception_wait_hooks()

    if task_name == "auto_detect_plan":
        await main.launch_auto_detect_task(task_id, *args, **kwargs)
    elif task_name == "structure_extraction":
        await main.launch_structure_task(task_id, *args, **kwargs)
    elif task_name == "bioactivity_extraction":
        await main.launch_assay_task(task_id, *args, **kwargs)
    elif task_name == "data_merge":
        await main.launch_merge_task(task_id, *args, **kwargs)
    elif task_name == "sar_recovery":
        await main.launch_sar_recovery_task(task_id, *args, **kwargs)
    elif task_name == "full_pipeline":
        if task_record is not None:
            main.task_manager.update(
                task_id, message="Waiting for a free pipeline slot")
        with _pipeline_slot():
            await main.launch_full_pipeline_task(task_id, *args, **kwargs)
    else:
        main.task_manager.update(
            task_id,
            status="failed",
            progress=1.0,
            message="Unknown queued task type",
            error=f"Unsupported task_name: {task_name}",
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one BioChemInsight queue job in an isolated child process.")
    parser.add_argument("--job-file", required=True)
    args = parser.parse_args()
    job = _load_job(args.job_file)
    import traceback

    code = 0
    try:
        asyncio.run(_run_job(job))
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        code = 1
    # Daemon worker threads (OCR polling, model transport) abort loudly
    # during interpreter shutdown; every terminal state is already in
    # Redis at this point, so exit without joining them.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    raise SystemExit(main())
