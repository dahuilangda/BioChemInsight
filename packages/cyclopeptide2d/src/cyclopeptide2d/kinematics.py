"""Generate initial residue poses from connection directions."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .accelerator import SearchScorer
    from .solver import PoseProblem


@dataclass
class PortSeed:
    score: float
    poses: np.ndarray
    signs: tuple[int, ...]


def _rotation(angle: float) -> np.ndarray:
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, -sine], [sine, cosine]])


def _ports(problem: PoseProblem, residue: int, sign: int, adjacency):
    frame = problem.frames[residue]
    local = problem.local
    ns = [a for a in adjacency[frame.n_atom] if problem.owner[a] == residue]
    cs = [a for a in adjacency[frame.c_atom] if problem.owner[a] == residue]
    vectors = (local[cs] - local[frame.c_atom]) * [1, sign]
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    output = -vectors.sum(axis=0)
    outgoing = math.atan2(output[1], output[0])
    if not problem.interface_atoms[frame.n_atom]:
        incoming = ()
    elif len(ns) == 1:
        ray = (local[ns[0]] - local[frame.n_atom]) * [1, sign]
        angle = math.acos(np.clip(frame.port_cosines[(frame.n_atom, ns[0])], -1, 1))
        base = math.atan2(ray[1], ray[0])
        incoming = (base + angle, base - angle)
    else:
        vectors = (local[ns] - local[frame.n_atom]) * [1, sign]
        vectors /= np.linalg.norm(vectors, axis=1)[:, None]
        incoming_vector = -vectors.sum(axis=0)
        incoming = (math.atan2(incoming_vector[1], incoming_vector[0]),)
    return incoming, outgoing


def _select_diverse(candidates, count):
    """Select candidates by score and differences in reflection signs and poses."""
    if len(candidates) <= count:
        return candidates
    pool = candidates[: max(count * 4, 16)]
    chosen = list(range(max(1, count // 2)))
    while len(chosen) < count:
        best_index, best_key = None, None
        for index, cand in enumerate(pool):
            if index in chosen:
                continue
            signs = sum(1 for c in chosen if pool[c].signs != cand.signs)
            poses = min(float(np.mean(np.abs(cand.poses - pool[c].poses))) for c in chosen)
            key = (signs, poses, -cand.score)
            if best_key is None or key > best_key:
                best_index, best_key = index, key
        chosen.append(best_index)
    return [pool[i] for i in chosen]


def _atom_penalty(coordinates, placed, ni, ci, overlap):
    if len(placed) >= 48:
        lo = coordinates.min(axis=0) - overlap
        hi = coordinates.max(axis=0) + overlap
        x, y = placed.T
        indices = np.flatnonzero((x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1]))
        if not len(indices):
            return 0.0
    else:
        indices = slice(None)
    delta = coordinates[:, None] - placed[indices]
    gap = np.einsum("...i,...i->...", delta, delta)
    np.sqrt(gap, out=gap)
    np.subtract(overlap, gap, out=gap)
    np.maximum(gap, 0, out=gap)
    if isinstance(indices, slice):
        gap[ni, ci] = 0
    else:
        gap[ni, indices == ci] = 0
    np.square(gap, out=gap)
    return 80 * float(gap.sum())


def _segment_bounds(segments):
    a, b = segments[:, 0], segments[:, 1]
    return np.minimum(a, b), np.maximum(a, b)


def _segment_penalties(
    new_segments, placed_segments, margin=0.02, weight=500.0, *, placed_bounds=None
):
    """Crossing and clearance cost of new bonds against placed bonds.

    The seed loop's atom-overlap term cannot see an X crossing: two bonds
    may cross with every atom far from the other bond. Returns the summed
    penalty for one extension.
    """
    if not len(new_segments) or not len(placed_segments):
        return 0.0
    a = new_segments[:, 0]
    b = new_segments[:, 1]
    c = placed_segments[:, 0]
    d = placed_segments[:, 1]
    first_lo = np.minimum(a, b) - margin
    first_hi = np.maximum(a, b) + margin
    new_lo, new_hi = first_lo.min(axis=0), first_hi.max(axis=0)
    placed_lo, placed_hi = (
        _segment_bounds(placed_segments) if placed_bounds is None else placed_bounds
    )
    near = (
        (placed_lo[:, 0] <= new_hi[0])
        & (placed_lo[:, 1] <= new_hi[1])
        & (placed_hi[:, 0] >= new_lo[0])
        & (placed_hi[:, 1] >= new_lo[1])
    )
    if not near.any():
        return 0.0
    c, d = c[near], d[near]
    second_lo, second_hi = placed_lo[near], placed_hi[near]
    possible = (
        (first_lo[:, None, 0] <= second_hi[None, :, 0])
        & (first_lo[:, None, 1] <= second_hi[None, :, 1])
        & (first_hi[:, None, 0] >= second_lo[None, :, 0])
        & (first_hi[:, None, 1] >= second_lo[None, :, 1])
    )
    first, second = np.nonzero(possible)
    if not len(first):
        return 0.0
    a, b = a[first], b[first]
    c, d = c[second], d[second]

    def cross(v, w):
        return v[..., 0] * w[..., 1] - v[..., 1] * w[..., 0]

    ab = b - a
    cd = d - c
    ac = c - a
    c1 = cross(ab, ac)
    c2 = cross(ab, d - a)
    c3 = cross(cd, -ac)
    c4 = cross(cd, b - c)
    crossing = ((c1 > 0) != (c2 > 0)) & ((c3 > 0) != (c4 > 0))

    def point_segment(p, u, v, scale):
        vx, vy = v[..., 0], v[..., 1]
        px, py = p[..., 0], p[..., 1]
        ux, uy = u[..., 0], u[..., 1]
        t = np.clip(((px - ux) * vx + (py - uy) * vy) / scale, 0, 1)
        dx, dy = px - (ux + t * vx), py - (uy + t * vy)
        return dx * dx + dy * dy

    ab_scale = np.maximum(ab[..., 0] ** 2 + ab[..., 1] ** 2, 1e-12)
    cd_scale = np.maximum(cd[..., 0] ** 2 + cd[..., 1] ** 2, 1e-12)
    d_a = point_segment(a, c, cd, cd_scale)
    d_b = point_segment(b, c, cd, cd_scale)
    d_c = point_segment(c, a, ab, ab_scale)
    d_d = point_segment(d, a, ab, ab_scale)
    distance = np.minimum(np.minimum(d_a, d_b), np.minimum(d_c, d_d))
    distance = np.sqrt(np.where(crossing, 0.0, distance))
    gap = np.maximum(margin - distance, 0)
    penalties = np.zeros(possible.shape, dtype=gap.dtype)
    penalties[first, second] = gap**2
    return weight * float(np.sum(penalties))


def port_seeds(
    problem: PoseProblem,
    *,
    width: int = 512,
    count: int = 8,
    overlap: float = 0.88,
    diverse: bool = True,
    deadline: float | None = None,
    crossing_penalty: float = 0.0,
    scorer: SearchScorer | None = None,
) -> list[PortSeed]:
    """Search residue connection directions and propose initial poses.

    Levels stop at the deadline and the surviving beam is used as is: a
    partial beam still beats an abandoned layout."""
    if width < 1 or count < 1 or overlap <= 0:
        raise ValueError("Beam width, seed count and overlap threshold must be positive")
    frames, native = problem.frames, problem.local
    adjacency = [[] for _ in range(problem.n)]
    for a, b in problem.bonds:
        adjacency[a].append(b)
        adjacency[b].append(a)
    ports = {
        (k, sign): _ports(problem, k, sign, adjacency) for k in range(problem.k) for sign in (1, -1)
    }
    target = problem.initial.reshape(-1, 3)
    remaining = [sum(f.span + 1 for f in frames[k + 1 :]) for k in range(problem.k)]

    atom_rows = np.empty(problem.n, dtype=np.intp)
    frame_edges = [[] for _ in frames]
    for frame in frames:
        atom_rows[frame.atoms] = np.arange(len(frame.atoms))
    for a, b in problem.bonds:
        owner = problem.owner[a]
        if owner == problem.owner[b]:
            frame_edges[owner].append((atom_rows[a], atom_rows[b]))
    frame_bond_rows = [np.asarray(edges, dtype=np.intp).reshape(-1, 2) for edges in frame_edges]
    atom_offsets = np.cumsum([0, *(len(frame.atoms) for frame in frames)])
    first_n_row = atom_rows[frames[0].n_atom]
    reflected = {1: native, -1: native * [1, -1]}
    beam = []
    for sign in (1, -1):
        pose = target[0].copy()
        placed = reflected[sign][frames[0].atoms] @ _rotation(pose[2]).T + pose[:2]
        beam.append(
            (
                0.0,
                0.0,
                [pose],
                [sign],
                placed,
                frame_bond_rows[0],
            )
        )
    for k in range(1, problem.k):
        if deadline is not None and time.monotonic() > deadline:
            break
        candidates = []
        use_gpu = scorer is not None and scorer.device != "cpu" and len(beam) >= 32
        frame_bonds = frame_bond_rows[k]
        frame = frames[k]
        ni = atom_rows[frame.n_atom]
        ci = atom_offsets[k - 1] + atom_rows[frames[k - 1].c_atom]
        parent_segments = []
        parent_scores = []
        placed_by_parent = np.asarray([state[4] for state in beam])
        heading = np.asarray([state[2][-1][2] + ports[k - 1, state[3][-1]][1] for state in beam])
        nitrogen = placed_by_parent[:, ci] + np.column_stack((np.cos(heading), np.sin(heading)))
        directions = [(sign, incoming) for sign in (1, -1) for incoming in ports[k, sign][0]]
        if not directions:
            break
        incoming_angles = np.asarray([incoming for _, incoming in directions])
        angles = heading[:, None] + math.pi - incoming_angles
        cos, sin = np.cos(angles), np.sin(angles)
        rotations = np.stack((cos, sin, -sin, cos), axis=-1).reshape(*angles.shape, 2, 2)
        local_frames = np.asarray([reflected[sign][frame.atoms] for sign, _ in directions])
        rotated = local_frames @ rotations
        centres = nitrogen[:, None] - rotated[:, :, ni]
        all_coordinates = rotated + centres[:, :, None]
        target_costs = 0.10 * np.sum((centres - target[k, :2]) ** 2, axis=-1)
        closure_costs = np.zeros_like(angles)
        if problem.ring:
            exits = angles + np.asarray([ports[k, sign][1] for sign, _ in directions])
            next_n = all_coordinates[:, :, atom_rows[frame.c_atom]] + np.stack(
                (np.cos(exits), np.sin(exits)), axis=-1
            )
            reach = np.linalg.norm(next_n - placed_by_parent[:, first_n_row, None], axis=-1)
            closure_costs = 300 * np.maximum(reach - remaining[k], 0) ** 2
        joining_mask = (beam[0][-1] != ci).all(axis=1) if crossing_penalty > 0.0 else None
        for parent, (score, contact_score, _poses, _signs, placed, bond_rows) in enumerate(beam):
            placed_segments = (
                placed[bond_rows] if crossing_penalty > 0.0 and len(bond_rows) else None
            )
            if placed_segments is not None:
                joining = np.array([[placed[ci], nitrogen[parent]]])
                joining_cost = _segment_penalties(
                    joining, placed_segments[joining_mask], margin=crossing_penalty
                )
                contact_score += joining_cost
                score += joining_cost
                if use_gpu and len(frame_bonds):
                    parent_segments.append(placed_segments)
            if use_gpu:
                parent_scores.append((score, contact_score))
                continue
            placed_bounds = None if placed_segments is None else _segment_bounds(placed_segments)
            for direction, (sign, _) in enumerate(directions):
                centre = centres[parent, direction]
                angle = angles[parent, direction]
                coordinates = all_coordinates[parent, direction]
                target_cost = target_costs[parent, direction]
                closure_cost = closure_costs[parent, direction]
                entry = (parent, centre, angle, sign, coordinates, ci)
                atom_cost = _atom_penalty(coordinates, placed, ni, ci, overlap)
                segment_cost = (
                    _segment_penalties(
                        coordinates[frame_bonds],
                        placed_segments,
                        margin=crossing_penalty,
                        placed_bounds=placed_bounds,
                    )
                    if placed_segments is not None
                    else 0.0
                )
                value = score + atom_cost + target_cost + 0.015 * (sign == -1)
                value += segment_cost
                value += closure_cost
                candidates.append((value, contact_score + atom_cost + segment_cost, *entry))
        if use_gpu:
            per_parent = len(directions)
            parents = np.repeat(np.arange(len(beam)), per_parent)
            costs = scorer.costs(
                all_coordinates.reshape(-1, len(frame.atoms), 2),
                placed_by_parent,
                parents,
                ni,
                np.full(len(parents), ci),
                overlap,
                frame_bonds,
                parent_segments or None,
                crossing_penalty,
            ).reshape(len(beam), per_parent, 2)
            for parent, (score, contacts) in enumerate(parent_scores):
                for direction, (sign, _) in enumerate(directions):
                    atom, segment = map(float, costs[parent, direction])
                    value = score + atom + target_costs[parent, direction] + 0.015 * (sign == -1)
                    value += segment
                    value += closure_costs[parent, direction]
                    candidates.append(
                        (
                            value,
                            contacts + atom + segment,
                            parent,
                            centres[parent, direction],
                            angles[parent, direction],
                            sign,
                            all_coordinates[parent, direction],
                            ci,
                        )
                    )
        candidates.sort(
            key=(lambda state: state[0]) if problem.ring else (lambda state: (state[1], state[0]))
        )
        next_beam = []
        for value, contacts, parent, centre, angle, sign, coordinates, ci in candidates[:width]:
            _, _, poses, signs, placed, bond_rows = beam[parent]
            next_beam.append(
                (
                    value,
                    contacts,
                    poses + [np.r_[centre, angle]],
                    signs + [sign],
                    np.vstack([placed, coordinates]),
                    np.vstack((bond_rows, [[ci, len(placed) + ni]], frame_bonds + len(placed))),
                )
            )
        beam = next_beam
    ranked = []
    target = problem.initial.reshape(-1, 3)
    for score, _contacts, poses, signs, _placed, _bond_rows in beam[: max(count * 4, 16)]:
        poses_arr = np.array(poses)
        if poses_arr.shape[0] < problem.k:
            poses_arr = np.vstack([poses_arr, target[poses_arr.shape[0] :]])
            signs = tuple(signs) + (1,) * (problem.k - len(signs))
        ranked.append(PortSeed(float(score), poses_arr, tuple(signs)))
    if problem.crosslinks:
        for seed in ranked:
            pose = seed.poses
            for a, b in problem.crosslinks:
                pa = (
                    _rotation(pose[problem.owner[a], 2]) @ problem.local[a]
                    + pose[problem.owner[a], :2]
                )
                pb = (
                    _rotation(pose[problem.owner[b], 2]) @ problem.local[b]
                    + pose[problem.owner[b], :2]
                )
                stretch = max(0.0, float(np.linalg.norm(pa - pb)) - 1.0)
                seed.score += 200.0 * stretch**2
        ranked.sort(key=lambda seed: seed.score)
    return _select_diverse(ranked, count) if diverse else ranked[:count]
