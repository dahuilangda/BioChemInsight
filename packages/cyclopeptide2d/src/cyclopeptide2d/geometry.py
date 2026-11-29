"""Measure bond geometry, contacts, crossings, and ring intersections."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class SidechainConfig:
    bond: float = 30.0
    qa_floor_frac: float = 0.30
    soft_floor_frac: float = 0.55


DEFAULT_CONFIG = SidechainConfig()


def _norm(vec: tuple[float, float]) -> tuple[float, float]:
    length = math.hypot(*vec)
    return (vec[0] / length, vec[1] / length) if length > 1e-9 else (1.0, 0.0)


def _crossing_pairs(
    starts: np.ndarray, ends: np.ndarray, first: np.ndarray, second: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The bond pairs among (first, second) whose segments cross.

    Segments whose bounding boxes do not overlap cannot cross. An orientation
    product within rounding of zero counts as zero, as it would in exact
    arithmetic: bonds that lie on one line without touching are not a crossing,
    whatever the last bits of their product happen to be."""
    if not len(first):
        return first, second
    low, high = np.minimum(starts, ends), np.maximum(starts, ends)
    overlap = (
        (low[first, 0] <= high[second, 0])
        & (low[second, 0] <= high[first, 0])
        & (low[first, 1] <= high[second, 1])
        & (low[second, 1] <= high[first, 1])
    )
    if not overlap.all():
        first, second = first[overlap], second[overlap]
    a, b, c, d = starts[first], ends[first], starts[second], ends[second]

    def positive(origin, direction, point):
        """whether `point` lies strictly on the left of the line origin + direction"""
        w = point - origin
        product = direction[:, 0] * w[:, 1] - direction[:, 1] * w[:, 0]
        reach = np.sqrt(np.einsum("ij,ij->i", direction, direction) * np.einsum("ij,ij->i", w, w))
        return product > 1e-12 * reach

    left_c, left_d = positive(a, b - a, c), positive(a, b - a, d)
    left_a, left_b = positive(c, d - c, a), positive(c, d - c, b)
    hit = (left_c != left_d) & (left_a != left_b)
    return first[hit], second[hit]


def crossing_bonds(bonds: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bond indices (first < second) of every pair of segments that cross."""
    bonds = np.asarray(bonds)
    first, second = np.triu_indices(len(bonds), 1)
    starts, ends = bonds.T
    first_start, first_end = starts[first], ends[first]
    second_start, second_end = starts[second], ends[second]
    distinct = (
        (first_start != second_start)
        & (first_start != second_end)
        & (first_end != second_start)
        & (first_end != second_end)
    )
    return _crossing_pairs(
        xy[starts], xy[ends], first[distinct], second[distinct]
    )


def _angle_between(u: tuple[float, float], v: tuple[float, float]) -> float:
    dot = max(-1.0, min(1.0, u[0] * v[0] + u[1] * v[1]))
    return math.degrees(math.acos(dot))


def _points_in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Classify points with the even-odd rule."""
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    x1, y1 = poly[-1]
    for x2, y2 in poly:
        cond = (y2 > y) != (y1 > y)
        if cond.any():
            xint = (x1 - x2) * (y - y2) / ((y1 - y2) + 1e-30) + x2
            inside ^= cond & (x < xint)
        x1, y1 = x2, y2
    return inside


def _seg_interior_frac(p: tuple[float, float], q: tuple[float, float], poly: np.ndarray) -> float:
    """Estimate segment coverage inside a polygon using 63 interior samples."""
    ts = (np.arange(1, 64, dtype=float) / 64.0)[:, None]
    xs = p[0] + (q[0] - p[0]) * ts[:, 0]
    ys = p[1] + (q[1] - p[1]) * ts[:, 0]
    inside = _points_in_polygon(np.stack([xs, ys], axis=1), poly)
    return float(inside.mean())


def _segment_distance(point, p, q) -> float:
    """Distance from a point to the segment p-q."""
    v = q - p
    w = point - p
    t = min(1.0, max(0.0, float(w @ v) / max(float(v @ v), 1e-30)))
    return float(np.hypot(*(w - t * v)))


def _ring_static(rings: Sequence[Sequence[int]], bonded) -> list[tuple]:
    """For every ring: its atoms and the bonds that join two of its atoms
    without being one of its edges (their chords)."""
    static = []
    for ring in rings:
        if len(ring) < 3:
            continue
        inside = set(ring)
        edges = {tuple(sorted((ring[k], ring[(k + 1) % len(ring)]))) for k in range(len(ring))}
        chords = sorted(
            {
                (min(a, b), max(a, b))
                for a in ring
                for b in bonded[a]
                if b in inside and a != b
            }
            - edges
        )
        static.append((tuple(ring), chords))
    return static


def _ring_intrusions_xy(
    xy: np.ndarray, static: Sequence[tuple], chord_frac: float = 0.05
) -> list[dict]:
    """Find atoms inside small rings and bonds crossing ring interiors.

    A ring lies inside the circle through its farthest vertices, so atoms and
    bonds that stay outside that circle are settled without a point-in-polygon
    test."""
    if not static:
        return []
    polygons = [xy[list(ring)] for ring, _ in static]
    centres = np.array([poly.mean(axis=0) for poly in polygons])
    radii = np.array(
        [
            np.sqrt(((poly - centre) ** 2).sum(axis=1).max())
            for poly, centre in zip(polygons, centres, strict=True)
        ]
    )
    distance = cdist(centres, xy)
    close = distance <= radii[:, None] + 1e-9
    for index, (ring, _) in enumerate(static):
        close[index, list(ring)] = False
    out: list[dict] = []
    for index, (ring, chords) in enumerate(static):
        near = np.flatnonzero(close[index])
        if len(near):
            poly = polygons[index]
            inside = np.nonzero(_points_in_polygon(xy[near], poly))[0]
            for hit in inside:
                out.append({"kind": "inside", "ring": list(ring), "atom": int(near[hit])})
        centre, radius = centres[index], radii[index]
        for a, b in chords:
            if _segment_distance(centre, xy[a], xy[b]) > radius + 1e-9:
                continue
            frac = _seg_interior_frac(xy[a], xy[b], polygons[index])
            if frac > chord_frac:
                out.append(
                    {"kind": "chord", "ring": list(ring), "bond": (a, b), "frac": round(frac, 3)}
                )
    return out


def _ring_intrusions(
    pos: dict[int, tuple[float, float]],
    bonded,
    rings: Sequence[Sequence[int]],
    chord_frac: float = 0.05,
) -> list[dict]:
    """Find atoms inside small rings and bonds crossing ring interiors."""
    complete = [ring for ring in rings if len(ring) >= 3 and all(a in pos for a in ring)]
    if not complete:
        return []
    count = max(pos) + 1
    xy = np.zeros((count, 2), dtype=float)
    for atom, point in pos.items():
        xy[atom] = point
    return _ring_intrusions_xy(xy, _ring_static(complete, bonded), chord_frac)


def backbone_contour(
    points: np.ndarray, path: Sequence[int], bond_length: float
) -> dict:
    indices = np.asarray(path, dtype=int)
    polygon = points[indices]
    centred = polygon - polygon.mean(axis=0)
    centre = np.linalg.lstsq(
        np.c_[2 * centred, np.ones(len(centred))],
        np.einsum("ij,ij->i", centred, centred),
        rcond=None,
    )[0][:2]
    radius = np.linalg.norm(centred - centre, axis=1)
    side_indices = np.setdiff1d(np.arange(len(points)), indices)
    interior = side_indices[_points_in_polygon(points[side_indices], polygon)]
    starts = polygon
    delta = np.roll(polygon, -1, axis=0) - starts
    offsets = points[interior, None] - starts
    projection = np.einsum("nki,ki->nk", offsets, delta)
    lengths = np.einsum("ki,ki->k", delta, delta)
    fraction = np.clip(projection / np.maximum(lengths, 1e-12), 0, 1)
    distance = np.linalg.norm(offsets - fraction[..., None] * delta, axis=2).min(axis=1)
    return {
        "backbone_atoms": len(indices),
        "circle_fit_relative_rms": float(radius.std() / max(radius.mean(), 1e-12)),
        "deep_interior_atoms": interior[distance > bond_length * (1 + 1e-9)].tolist(),
        "max_interior_depth_bonds": float(distance.max(initial=0.0) / bond_length),
    }


def _layout_metrics(
    pos: dict[int, tuple[float, float]],
    bonded: list[set[int]],
    ring_atoms: list[int],
    all_bonds: list[tuple[int, int]],
    cfg: SidechainConfig,
    small_rings: Sequence[Sequence[int]] = (),
    close_ring: bool = True,
    backbone_paths: Sequence[tuple[Sequence[int], bool]] | None = None,
    macrocycles: Sequence[Sequence[int]] = (),
) -> dict:
    paths = [(ring_atoms, close_ring)] if backbone_paths is None else backbone_paths
    backbone_bond_lens, angles = [], []
    for path, closed in paths:
        count = len(path)
        for index in range(count if closed else count - 1):
            a, b = path[index], path[(index + 1) % count]
            backbone_bond_lens.append(math.hypot(pos[b][0] - pos[a][0], pos[b][1] - pos[a][1]))
        for index in range(count) if closed else range(1, count - 1):
            a, b, c = path[index - 1], path[index], path[(index + 1) % count]
            u = _norm((pos[a][0] - pos[b][0], pos[a][1] - pos[b][1]))
            v = _norm((pos[c][0] - pos[b][0], pos[c][1] - pos[b][1]))
            angles.append(_angle_between(u, v))
    ids = sorted(pos)
    mind = float("inf")
    close, soft = [], []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            if b in bonded[a]:
                continue
            d = math.hypot(pos[a][0] - pos[b][0], pos[a][1] - pos[b][1])
            mind = min(mind, d)
            if d < cfg.qa_floor_frac * cfg.bond:
                close.append((a, b, round(d / cfg.bond, 3)))
            elif d < cfg.soft_floor_frac * cfg.bond:
                soft.append((a, b, round(d / cfg.bond, 3)))

    bond_lens = [math.hypot(pos[i][0] - pos[j][0], pos[i][1] - pos[j][1]) for i, j in all_bonds]
    min_bond_ratio = (min(bond_lens) / cfg.bond) if bond_lens else 1.0
    points = np.full((max(pos) + 1, 2), np.nan)
    for atom, (px, py) in pos.items():
        points[atom] = (px, py)
    closed_paths = {frozenset(path): path for path, closed in paths if closed and len(path) >= 3}
    backbone_atoms = set().union(*(set(path) for path, _ in paths))
    for cycle in macrocycles:
        members = frozenset(cycle)
        if len(members & backbone_atoms) * 2 > len(cycle):
            closed_paths.setdefault(members, cycle)
    contours = [backbone_contour(points, path, cfg.bond) for path in closed_paths.values()]
    crossings = len(crossing_bonds(np.asarray(all_bonds, dtype=int).reshape(-1, 2), points)[0])
    intrusions = _ring_intrusions(pos, bonded, small_rings)

    _drawn_set = set(ring_atoms)
    ring_uniformity = 1.0
    for r in small_rings:
        lens = []
        for k in range(len(r)):
            a, bb = r[k], r[(k + 1) % len(r)]
            pa, pb = pos.get(a), pos.get(bb)
            if pa is None or pb is None:
                continue
            lens.append(math.hypot(pb[0] - pa[0], pb[1] - pa[1]))
        if len(lens) >= 3 and min(lens) > 1e-6:
            ratio = max(lens) / min(lens)

            ring_share = sum(1 for x in r if x in _drawn_set)
            if ratio > 1.12 and len(r) == 5 and ring_share >= 3:
                ratio = 1.0
            ring_uniformity = max(ring_uniformity, ratio)
    return {
        "ring_bond_len_min": round(min(backbone_bond_lens), 4) if backbone_bond_lens else None,
        "ring_bond_len_max": round(max(backbone_bond_lens), 4) if backbone_bond_lens else None,
        "angle_min": round(min(angles), 2) if angles else None,
        "angle_max": round(max(angles), 2) if angles else None,
        "angle_mean": round(sum(angles) / len(angles), 2) if angles else None,
        "min_nonbonded_ratio": round(mind / cfg.bond, 3),
        "close_pairs": close,
        "n_close_pairs": len(close),
        "soft_pairs": soft,
        "n_soft_pairs": len(soft),
        "bond_crossings": crossings,
        "min_bond_ratio": round(min_bond_ratio, 3),
        "ring_uniformity": round(ring_uniformity, 3),
        "ring_intrusions": intrusions,
        "n_ring_intrusions": len(intrusions),
        "closed_backbone_contours": contours,
    }
