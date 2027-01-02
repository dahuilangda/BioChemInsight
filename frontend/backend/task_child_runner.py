from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def _load_job(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError("Job payload must be a JSON object")
    return payload


async def _run_job(job: dict) -> None:
    from .task_manager import TERMINAL_STATUSES, create_task_manager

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

    task_record = create_task_manager().get(task_id)
    if task_record is None or task_record.status in TERMINAL_STATUSES:
        return

    if "assemble_markush" in (task_record.params or {}):
        os.environ['BCI_MARKUSH_ASSEMBLY'] = '1' if task_record.params['assemble_markush'] else '0'

    from utils.perception_provider import set_provider, set_task_id
    set_provider((task_record.params or {}).get('perception_provider')
                 or os.environ.get('PERCEPTION_PROVIDER') or 'deployment')
    set_task_id(
        task_id, connection=task_record.metadata.get("connection", ""),
        page_review_layout=task_record.metadata.get("page_review_layout", 1),
    )

    from . import main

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
        await main.launch_full_pipeline_task(task_id, *args, **kwargs)
    elif task_name == "patent_import":
        await main.launch_patent_import(task_id, *args, **kwargs)
    elif task_name == "results_export":
        await main.launch_results_export(task_id, *args, **kwargs)
    else:
        main.task_manager.update(
            task_id,
            status="failed",
            progress=1.0,
            message="Unknown queued task type",
            error=f"Unsupported task_name: {task_name}",
        )


def _die_with_parent() -> None:
    import ctypes
    import signal

    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGTERM, 0, 0, 0)
    except (OSError, AttributeError):
        return
    if os.getppid() == 1:
        os._exit(1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one BioChemInsight queue job in an isolated child process.")
    parser.add_argument("--job-file", required=True)
    args = parser.parse_args()
    _die_with_parent()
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
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    raise SystemExit(main())
