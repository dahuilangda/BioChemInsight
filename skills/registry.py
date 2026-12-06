from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, field
from importlib import import_module


@dataclass
class Skill:
    name: str
    kind: str
    description: str
    handler: Callable[[dict], Awaitable[dict]]
    input_schema: dict = field(default_factory=dict)


_REGISTRY: dict[str, Skill] = {}


def register(
    name: str, kind: str, description: str, *, input_schema: dict | None = None
):
    if (
        not isinstance(name, str)
        or not name.isascii()
        or not name.isidentifier()
        or name != name.lower()
    ):
        raise ValueError("Skill name must be a lowercase ASCII identifier")
    if kind not in {"model", "chemistry", "external"}:
        raise ValueError(f"Unknown skill kind: {kind!r}")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("Skill description is required")
    if input_schema is not None and not isinstance(input_schema, dict):
        raise TypeError("Skill input schema must be an object")

    def decorator(handler):
        if name in _REGISTRY:
            raise ValueError(f"Skill already registered: {name}")
        if not inspect.iscoroutinefunction(handler):
            raise TypeError("Skill handler must be asynchronous")
        _REGISTRY[name] = Skill(
            name,
            kind,
            description,
            handler,
            deepcopy(input_schema) if input_schema is not None else {},
        )
        return handler

    return decorator


_FORMER_SKILL_NAMES = {
    'opsin_resolve': 'resolve_chemical_name',
    'pubchem_lookup': 'lookup_compound_by_name',
}


def canonical_skill_name(name: str) -> str:
    return _FORMER_SKILL_NAMES.get(name, name)


def get(name: str) -> Skill | None:
    return _REGISTRY.get(canonical_skill_name(name))


def listing() -> list[dict]:
    return [
        {
            "name": skill.name,
            "kind": skill.kind,
            "description": skill.description,
            "input_schema": deepcopy(skill.input_schema),
        }
        for skill in sorted(_REGISTRY.values(), key=lambda skill: skill.name)
    ]


_SKILL_MODULES = (
    "skills.activity_tables.skill",
    "skills.antibody_numbering.skill",
    "skills.cross_validate.skill",
    "skills.markush_assemble.skill",
    "skills.name_resolution.skill",
    "skills.peptide_notation.skill",
    "skills.seq_id_vision.skill",
    "skills.sequence_assembler.skill",
    "skills.variant_sites.skill",
)


def load_skills() -> None:
    for module_name in _SKILL_MODULES:
        import_module(module_name)
