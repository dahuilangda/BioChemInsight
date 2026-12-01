from collections.abc import Sequence
from dataclasses import dataclass
from heapq import nlargest

import numpy as np
from rdkit import Chem


def repeat_cut_candidates(mol: Chem.Mol) -> set[frozenset[int]]:
    adjacency = [[] for _ in mol.GetAtoms()]
    endpoints = []
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        index = len(endpoints)
        adjacency[begin].append((end, index))
        adjacency[end].append((begin, index))
        endpoints.append((begin, end))

    candidates = set()
    for fragment in Chem.GetMolFrags(mol):
        edges = sorted({edge for atom in fragment for _, edge in adjacency[atom]})
        if len(edges) > 96:
            continue
        for removed in (-1, *edges):
            entered = {}
            visits = []
            bridges = []

            def visit(atom, parent):
                start = len(visits)
                entered[atom] = start
                visits.append(atom)
                low = start
                for neighbor, edge in adjacency[atom]:
                    if edge == parent or edge == removed:
                        continue
                    if neighbor in entered:
                        low = min(low, entered[neighbor])
                    else:
                        child = len(visits)
                        child_low = visit(neighbor, edge)
                        low = min(low, child_low)
                        if child_low <= start or edge <= removed:
                            continue
                        bridges.append((child, len(visits)))
                return low

            for root in fragment:
                if root in entered:
                    continue
                begin_component = len(visits)
                bridges.clear()
                visit(root, -1)
                component = frozenset(visits[begin_component:])
                for begin_side, end_side in bridges:
                    side = frozenset(visits[begin_side:end_side])
                    for candidate in (side, component - side):
                        if removed == -1:
                            candidates.add(candidate)
                        else:
                            begin, end = endpoints[removed]
                            if (begin in candidate) != (end in candidate):
                                candidates.add(candidate)
    return candidates


@dataclass(frozen=True)
class RepeatBoundaryRanker:
    weights: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def from_parameters(cls, parameters: dict) -> "RepeatBoundaryRanker":
        arrays = tuple(np.asarray(parameters[key], dtype=float) for key in ("weights", "mean", "scale"))
        if any(a.shape != (9,) or not np.isfinite(a).all() for a in arrays) or (arrays[2] <= 0).any():
            raise ValueError("Invalid repeat boundary ranker parameters")
        return cls(*arrays)

    def score(self, inside, outside, boundary) -> float:
        gap = inside.mean() - outside.mean()
        total = len(inside) + len(outside)
        features = np.array([
            gap, gap * np.sqrt(len(inside) * len(outside) / total), np.mean(boundary),
            len(inside) / total, len(boundary), inside.mean(), inside.max(), inside.min(), inside.std(),
        ])
        return float(((features - self.mean) / self.scale) @ self.weights)


def rank_repeat_cut_candidates(
    mol: Chem.Mol, atom_scores: Sequence[float], *, limit: int | None = None,
    ranker: RepeatBoundaryRanker | None = None
) -> list[tuple[float, tuple[int, ...]]]:
    scores = np.asarray(atom_scores, dtype=float)
    if scores.shape != (mol.GetNumAtoms(),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite repeat membership score per atom")
    if limit is not None and limit < 0:
        raise ValueError("Candidate limit must be nonnegative")
    if limit == 0:
        return []

    atoms = set(range(len(scores)))
    bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in mol.GetBonds()] if ranker else []
    ranked = []
    for cut in repeat_cut_candidates(mol):
        indices = tuple(sorted(cut))
        inside, outside = scores[list(indices)], scores[sorted(atoms - cut)]
        if ranker is None:
            contrast = float(inside.mean() - outside.mean())
        else:
            boundary = [scores[a] - scores[b] if a in cut else scores[b] - scores[a]
                        for a, b in bonds if (a in cut) != (b in cut)]
            contrast = ranker.score(inside, outside, boundary)
        ranked.append((contrast, indices))
    if limit is not None:
        return nlargest(limit, ranked)
    return sorted(ranked, reverse=True)
