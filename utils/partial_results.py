from __future__ import annotations

import json
import os
from pathlib import Path

STRUCTURES = 'structures'
ASSAYS = 'assays'
OMITTED_FIELDS = frozenset({'MOLBLOCK', 'DRAFT_MOLBLOCK', 'LOCAL_EVIDENCE_JSON'})
OMITTED_SUFFIX = '_RAW_RESPONSE'


def publish(output_dir, kind: str, payload) -> int:
    folder = Path(output_dir) / 'partial'
    folder.mkdir(parents=True, exist_ok=True)
    staging = folder / f'{kind}.json.tmp'
    staging.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding='utf-8')
    os.replace(staging, folder / f'{kind}.json')
    revision = revision_of(output_dir) + 1
    marker = folder / 'revision.tmp'
    marker.write_text(str(revision), encoding='utf-8')
    os.replace(marker, folder / 'revision')
    return revision


def slim(rows) -> list[dict]:
    return [
        {key: '' if isinstance(value, float) and value != value else value
         for key, value in row.items() if key not in OMITTED_FIELDS and not key.endswith(OMITTED_SUFFIX)}
        for row in rows or [] if isinstance(row, dict)
    ]


def load(output_dir, kind: str):
    try:
        return json.loads((Path(output_dir) / 'partial' / f'{kind}.json').read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None


def revision_of(output_dir, *, since: float | None = None) -> int:
    marker = Path(output_dir) / 'partial' / 'revision'
    try:
        if since and marker.stat().st_mtime < since:
            return 0
        return int(marker.read_text(encoding='utf-8').strip() or 0)
    except (OSError, ValueError):
        return 0
