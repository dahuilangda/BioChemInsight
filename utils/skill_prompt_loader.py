from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Mapping
import json
import re
from copy import deepcopy


REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_SKILLS_ROOT = REPO_ROOT / "model_skills"


def _strip_frontmatter(text: str) -> str:
    if not text.startswith("---\n"):
        return text.strip()

    end_marker = "\n---\n"
    end_index = text.find(end_marker, 4)
    if end_index == -1:
        return text.strip()
    return text[end_index + len(end_marker):].strip()


_TEMPLATE_TOKEN_RE = re.compile(r"\{\{[A-Z0-9_]+\}\}")
_INCLUDE_RE = re.compile(r"\{\{> ([a-z0-9_/]+)\}\}")
_INCLUDE_START = re.compile(r"\{\{\s*>")


@lru_cache(maxsize=None)
def load_skill_body(skill_name: str) -> str:
    skill_path = MODEL_SKILLS_ROOT / skill_name / "SKILL.md"
    if not skill_path.exists():
        raise FileNotFoundError(f"Skill file not found: {skill_path}")
    return _strip_frontmatter(skill_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _reference_text(skill_name: str, relative_path: str) -> str:
    reference_path = MODEL_SKILLS_ROOT / skill_name / relative_path
    if not reference_path.exists():
        raise FileNotFoundError(f"Skill reference not found: {reference_path}")
    return _strip_frontmatter(reference_path.read_text(encoding="utf-8")).strip()


@lru_cache(maxsize=None)
def load_skill_reference(skill_name: str, relative_path: str) -> str:
    return _expand_includes(skill_name, _reference_text(skill_name, relative_path), (relative_path,))


def _expand_includes(skill_name: str, text: str, chain: tuple[str, ...]) -> str:
    def expand(match: re.Match) -> str:
        relative_path = f"references/{match.group(1)}.md"
        if relative_path in chain:
            raise ValueError(f"Skill reference {skill_name}/{relative_path} is included again: {' -> '.join(chain)}")
        return _expand_includes(skill_name, _reference_text(skill_name, relative_path), (*chain, relative_path))

    expanded = _INCLUDE_RE.sub(expand, text)
    if _INCLUDE_START.search(expanded):
        raise ValueError(f"Skill reference {skill_name}/{chain[-1]} has a malformed include")
    return expanded


def render_skill_reference(
    skill_name: str,
    relative_path: str,
    variables: Mapping[str, object] | None = None,
) -> str:
    load_skill_body(skill_name)
    content = load_skill_reference(skill_name, relative_path)
    known = {f"{{{{{key}}}}}" for key in (variables or {})}
    unknown = [token for token in _TEMPLATE_TOKEN_RE.findall(content) if token not in known]
    if unknown:
        raise ValueError(
            f"Skill reference {skill_name}/{relative_path} has unsubstituted template "
            f"variables {unknown}; caller must provide values for them"
        )
    for key, value in (variables or {}).items():
        content = content.replace(f"{{{{{key}}}}}", "" if value is None else str(value))
    return content.strip()


@lru_cache(maxsize=None)
def load_skill_json(skill_name: str, relative_path: str) -> dict:
    skill_root = MODEL_SKILLS_ROOT / skill_name
    reference_path = skill_root / relative_path
    if not reference_path.exists():
        raise FileNotFoundError(f"Skill JSON reference not found: {reference_path}")
    return json.loads(reference_path.read_text(encoding="utf-8"))


def _deep_merge_dicts(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge_dicts(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


@lru_cache(maxsize=None)
def load_merged_skill_json(
    base_skill_name: str,
    base_relative_path: str,
    override_skill_name: str,
    override_relative_path: str,
) -> dict:
    base = load_skill_json(base_skill_name, base_relative_path)
    override = load_skill_json(override_skill_name, override_relative_path)
    if not isinstance(base, dict) or not isinstance(override, dict):
        raise ValueError("Merged skill JSON inputs must both be JSON objects.")
    return _deep_merge_dicts(base, override)
