"""Re-anchor perception requests and answers to content-addressed ids.

Ids were minted with task_id in the digest context, defeating
cross-task dedup; identity is task-agnostic now. This recomputes each
record's id under the new rule, copies answers to the new ids, and
rewrites pending requests (sheets renamed alongside, ghosted old-id
files removed). Record paths stay in container form; file access
rewrites the /app/output prefix to the host mount. Idempotent; run
while no pipeline child is writing requests.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.perception_provider import _digest, request_dir

_HOST_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _host(path: str) -> str:
    return path.replace("/app/output", _HOST_ROOT + "/output", 1) if path else path


def migrate() -> dict:
    base = request_dir()
    requests_dir = os.path.join(base, "requests")
    answers_dir = os.path.join(base, "answers")
    os.makedirs(answers_dir, exist_ok=True)
    answered = {name[:-5] for name in os.listdir(answers_dir)
                if name.endswith(".json")}
    copied_answers = rewritten = skipped = 0
    ghosts: list[str] = []
    seen_new_ids: set[str] = set()
    for name in sorted(os.listdir(requests_dir)):
        if not name.endswith(".json"):
            continue
        old_id = name[:-5]
        path = os.path.join(requests_dir, name)
        try:
            with open(path, "r", encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            continue
        new_id = _digest(record.get("prompt", ""), _host(record["sheet"]),
                         record.get("context"), record.get("extra_sheets"),
                         record.get("response_schema"),
                         record.get("task_name", ""))
        if old_id in answered:
            if new_id != old_id:
                target = os.path.join(answers_dir, f"{new_id}.json")
                if not os.path.exists(target):
                    shutil.copyfile(
                        os.path.join(answers_dir, f"{old_id}.json"), target)
                    copied_answers += 1
                seen_new_ids.add(new_id)
            else:
                skipped += 1
            continue
        if new_id == old_id:
            skipped += 1
            continue
        if new_id in seen_new_ids:
            ghosts.append(path)
            continue
        seen_new_ids.add(new_id)
        sheet = os.path.join(os.path.dirname(record["sheet"]),
                             f"{new_id}.png")
        shutil.copyfile(_host(record["sheet"]), _host(sheet))
        record["sheet"] = sheet
        extras = []
        for i, extra in enumerate(record.get("extra_sheets") or []):
            copy_path = os.path.join(
                os.path.dirname(extra),
                f"{new_id}_extra{i}{os.path.splitext(extra)[1] or '.png'}")
            shutil.copyfile(_host(extra), _host(copy_path))
            extras.append(copy_path)
        if extras:
            record["extra_sheets"] = extras
        record["request_id"] = new_id
        tmp = os.path.join(requests_dir, f".{new_id}.tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=1)
        os.replace(tmp, os.path.join(requests_dir, f"{new_id}.json"))
        ghosts.append(path)
        rewritten += 1
    for path in ghosts:
        os.remove(path)
    return {"copied_answers": copied_answers, "rewritten_requests": rewritten,
            "skipped": skipped, "ghosts_removed": len(ghosts)}


def main() -> int:
    print(json.dumps(migrate()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
