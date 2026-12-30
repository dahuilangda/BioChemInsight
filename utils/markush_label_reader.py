from __future__ import annotations

from typing import Any


def dummy_points_from_raw(raw: Any):
    points, indices = [], []
    for index, atom in enumerate(raw.get("atom_sets") or []):
        if not isinstance(atom, dict):
            continue
        if "*" not in str(atom.get("atom_symbol") or ""):
            continue
        coord = atom.get("coords")
        if isinstance(coord, (list, tuple)) and len(coord) >= 2:
            try:
                points.append([float(coord[0]), float(coord[1])])
                indices.append(index)
            except (TypeError, ValueError):
                continue
    return points, indices


def rewrite_dummy_isotopes(smiles: str, numbers) -> str:
    import re
    if not smiles:
        return smiles
    ordered = list(numbers or [])

    def _sub(match):
        try:
            number = next(iterator)
        except StopIteration:
            return match.group(0)
        if number is None:
            return match.group(0)
        return f"[{int(number)}*]"

    if re.search(r"(?<!\d)\*", str(smiles)):
        return str(smiles)
    iterator = iter(ordered)
    return re.sub(r"\[\d+\*\]", _sub, str(smiles))
