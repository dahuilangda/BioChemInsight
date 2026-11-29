"""Generate initial residue poses from connection directions."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.distance import cdist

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
    return float(_atom_penalties(coordinates[None], placed, ni, ci, overlap)[0])


def _atom_penalties(coordinates, placed, ni, ci, overlap):
    indices = np.arange(len(placed))
    if len(placed) >= 48:
        lo = coordinates.min(axis=(0, 1)) - overlap
        hi = coordinates.max(axis=(0, 1)) + overlap
        indices = indices[np.all((placed >= lo) & (placed <= hi), axis=1)]
    gap = cdist(coordinates.reshape(-1, 2), placed[indices], "sqeuclidean")
    gap = gap.reshape(*coordinates.shape[:2], len(indices))
    np.sqrt(gap, out=gap)
    np.subtract(overlap, gap, out=gap)
    np.maximum(gap, 0, out=gap)
    gap[:, ni, indices == ci] = 0
    np.square(gap, out=gap)
    return 80 * gap.reshape(len(coordinates), -1).sum(axis=1)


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
    costs = _segment_costs(
        new_segments[None], placed_segments, margin, weight, placed_bounds=placed_bounds
    )
    return float(costs[0])


def _segment_costs(new_segments, placed_segments, margin, weight=500.0, *, placed_bounds=None):
    count, bonds = new_segments.shape[:2]
    if not bonds or not len(placed_segments):
        return np.zeros(count)
    segments = new_segments.reshape(-1, 2, 2)
    a, b = segments[:, 0], segments[:, 1]
    c, d = placed_segments[:, 0], placed_segments[:, 1]
    first_lo = np.minimum(a, b) - margin
    first_hi = np.maximum(a, b) + margin
    new_lo, new_hi = first_lo.min(axis=0), first_hi.max(axis=0)
    placed_lo, placed_hi = (
        _segment_bounds(placed_segments) if placed_bounds is None else placed_bounds
    )
    near = np.all((placed_lo <= new_hi) & (placed_hi >= new_lo), axis=1)
    if not near.any():
        return np.zeros(count)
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
        return np.zeros(count)
    costs = _segment_pair_costs(a[first], b[first], c[second], d[second], margin)
    return weight * np.bincount(first // bonds, weights=costs, minlength=count)


def _joining_segment_costs(start, end, placed_segments, margin, weight=500.0):
    c, d = placed_segments[:, :, 0], placed_segments[:, :, 1]
    lower = np.minimum(start, end)[:, None] - margin
    upper = np.maximum(start, end)[:, None] + margin
    possible = np.all((lower <= np.maximum(c, d)) & (upper >= np.minimum(c, d)), axis=2)
    parent, segment = np.nonzero(possible)
    costs = _segment_pair_costs(start[parent], end[parent], c[parent, segment], d[parent, segment], margin)
    return weight * np.bincount(parent, weights=costs, minlength=len(start))


def _segment_pair_costs(a, b, c, d, margin):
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
    return gap**2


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
    bond_rows = frame_bond_rows[0]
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
            )
        )
    for k in range(1, problem.k):
        if deadline is not None and time.monotonic() > deadline:
            break
        use_gpu = scorer is not None and scorer.device != "cpu" and len(beam) >= 32
        frame_bonds = frame_bond_rows[k]
        frame = frames[k]
        ni = atom_rows[frame.n_atom]
        ci = atom_offsets[k - 1] + atom_rows[frames[k - 1].c_atom]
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
        joining_mask = (bond_rows != ci).all(axis=1)
        parent_scores = np.asarray([state[:2] for state in beam])
        costs = np.zeros((*angles.shape, 2))
        placed_segments = (
            placed_by_parent[:, bond_rows] if crossing_penalty > 0.0 and len(bond_rows) else None
        )
        if placed_segments is not None:
            joining_costs = _joining_segment_costs(
                placed_by_parent[:, ci], nitrogen, placed_segments[:, joining_mask], crossing_penalty
            )
            parent_scores += joining_costs[:, None]
        if not use_gpu:
            for parent, placed in enumerate(placed_by_parent):
                coordinates = all_coordinates[parent]
                costs[parent, :, 0] = _atom_penalties(coordinates, placed, ni, ci, overlap)
                if placed_segments is not None:
                    costs[parent, :, 1] = _segment_costs(
                        coordinates[:, frame_bonds], placed_segments[parent], crossing_penalty
                    )
        else:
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
                placed_segments if len(frame_bonds) else None,
                crossing_penalty,
            ).reshape(costs.shape)
        atom_costs, segment_costs = costs[..., 0], costs[..., 1]
        signs = np.asarray([sign for sign, _ in directions])
        values = parent_scores[:, :1] + atom_costs + target_costs + 0.015 * (signs == -1)
        values += segment_costs
        values += closure_costs
        contacts = parent_scores[:, 1:] + atom_costs + segment_costs
        ranked_indices = (
            np.argsort(values.ravel(), kind="stable")
            if problem.ring
            else np.lexsort((values.ravel(), contacts.ravel()))
        )
        next_beam = []
        for index in ranked_indices[:width]:
            parent, direction = divmod(index, len(directions))
            _, _, poses, parent_signs, placed = beam[parent]
            centre = centres[parent, direction]
            next_beam.append(
                (
                    values[parent, direction],
                    contacts[parent, direction],
                    poses + [np.r_[centre, angles[parent, direction]]],
                    parent_signs + [int(signs[direction])],
                    np.vstack([placed, all_coordinates[parent, direction]]),
                )
            )
        offset = atom_offsets[k]
        bond_rows = np.vstack((bond_rows, [[ci, offset + ni]], frame_bonds + offset))
        beam = next_beam
    ranked = []
    target = problem.initial.reshape(-1, 3)
    for score, _contacts, poses, signs, _placed in beam[: max(count * 4, 16)]:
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
