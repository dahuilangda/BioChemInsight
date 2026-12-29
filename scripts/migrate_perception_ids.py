from __future__ import annotations

import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.perception_provider import _digest, request_dir, set_task_id

_HOST_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _host(path: str) -> str:
    return path.replace("/app/output", _HOST_ROOT + "/output", 1) if path else path


def _read(path: str):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _current_id(record: dict, extras: list[str]) -> str:
    set_task_id(str(record.get("task_id") or ""), connection=str(record.get("connection") or ""))
    sheet = _host(record.get("sheet") or "")
    return _digest(record.get("prompt", ""), sheet or None, record.get("context"), [_host(path) for path in extras],
                   record.get("response_schema"), record.get("task_name", ""))


def _copy(source: str, destination: str) -> None:
    shutil.copyfile(_host(source), _host(destination))


def migrate() -> dict:
    base = request_dir()
    requests_dir = os.path.join(base, "requests")
    answers_dir = os.path.join(base, "answers")
    os.makedirs(answers_dir, exist_ok=True)
    answered = {name[:-5] for name in os.listdir(answers_dir) if name.endswith(".json")}
    copied_answers = rewritten = skipped = merged_dropped = 0
    ghosts: list[str] = []
    for name in sorted(os.listdir(requests_dir)):
        if not name.endswith(".json"):
            continue
        old_id = name[:-5]
        path = os.path.join(requests_dir, name)
        record = _read(path)
        if record is None:
            continue
        sheet = os.path.join(requests_dir, f"{old_id}.png")
        extras = list(record.get("extra_sheets") or [])
        if record.get("members"):
            ghosts += [path, sheet]
            merged_dropped += 1
            continue
        new_id = _current_id(record, extras)
        if new_id == old_id:
            skipped += 1
            continue
        if old_id in answered:
            target = os.path.join(answers_dir, f"{new_id}.json")
            if not os.path.exists(target):
                shutil.copyfile(os.path.join(answers_dir, f"{old_id}.json"), target)
                copied_answers += 1
            ghosts += [path, sheet, *extras]
            continue
        if os.path.exists(os.path.join(requests_dir, f"{new_id}.json")):
            ghosts.append(path)
            continue
        if record.get("sheet"):
            record["sheet"] = os.path.join(requests_dir, f"{new_id}.png")
            _copy(sheet, record["sheet"])
        record["extra_sheets"] = [
            os.path.join(requests_dir, f"{new_id}_extra{i}{os.path.splitext(old)[1] or '.png'}")
            for i, old in enumerate(extras)
        ]
        for old, new in zip(extras, record["extra_sheets"]):
            _copy(old, new)
        record["request_id"] = new_id
        tmp = os.path.join(requests_dir, f".{new_id}.tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=1)
        os.replace(tmp, os.path.join(requests_dir, f"{new_id}.json"))
        ghosts += [path, sheet, *extras]
        rewritten += 1
    removed = 0
    for path in ghosts:
        try:
            os.remove(path)
            removed += 1
        except OSError:
            pass
    return {"copied_answers": copied_answers, "rewritten_requests": rewritten, "skipped": skipped,
            "merged_records_dropped": merged_dropped, "files_removed": removed}


def main() -> int:
    print(json.dumps(migrate()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
