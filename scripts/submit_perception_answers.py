"""Submit perception answers from a directory of <request_id>.json
files, each holding one answer verbatim in its request's contract
shape. Writing goes through utils.perception_provider.answer_request,
the single writer for both API surfaces.

Usage: PERCEPTION_REQUEST_DIR=... python3 -I scripts/submit_perception_answers.py <dir>
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.perception_provider import answer_request


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: submit_perception_answers.py <answers-dir>")
        return 2
    directory = sys.argv[1]
    submitted = 0
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".json") or name.startswith("."):
            continue
        with open(os.path.join(directory, name), "r", encoding="utf-8") as fh:
            answer = fh.read()
        result = answer_request(name[:-5], answer)
        ok = result.get("answered") == name[:-5]
        submitted += ok
        if not ok:
            print(name, "->", result)
    print(json.dumps({"submitted": submitted}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
