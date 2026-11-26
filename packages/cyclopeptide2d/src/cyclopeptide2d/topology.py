"""Resolve intersecting bonds through constrained separating half-planes."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize

from .geometry import crossing_bonds

if TYPE_CHECKING:
    from .solver import PoseProblem


@dataclass(frozen=True)
class HalfPlanes:
    atoms: np.ndarray
    sides: np.ndarray
    margin: float = 0.10


def crossing_pairs(bonds, xy):
    first, second = crossing_bonds(np.asarray(bonds), np.asarray(xy))
    return np.column_stack((first, second))


def half_plane_derivatives(xy, planes: HalfPlanes):
    """Signed-height constraints of `planes` at Cartesian positions `xy`, with the
    derivative of each with respect to its three atoms.

    Returns (values, rows, atoms, gx, gy): entry e of row rows[e] differentiates
    with respect to the position of atom atoms[e] by (gx[e], gy[e])."""
    if not len(planes.atoms):
        return np.zeros(0), np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0), np.zeros(0)
    ia, ib, ip = planes.atoms.T
    a, b, p = xy[ia], xy[ib], xy[ip]
    v, w = b - a, p - a
    length = np.maximum(np.linalg.norm(v, axis=1), 1e-12)
    height = (v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]) / length
    sides = planes.sides

    def perpendicular(vector):
        return np.column_stack((-vector[:, 1], vector[:, 0]))

    ga = perpendicular(p - b) / length[:, None] + height[:, None] * v / length[:, None] ** 2
    gb = -perpendicular(w) / length[:, None] - height[:, None] * v / length[:, None] ** 2
    gp = perpendicular(v) / length[:, None]
    count = len(ia)
    gradients = np.concatenate((ga, gb, gp)) * np.tile(sides, 3)[:, None]
    return (
        sides * height - planes.margin,
        np.tile(np.arange(count), 3),
        np.concatenate((ia, ib, ip)),
        gradients[:, 0],
        gradients[:, 1],
    )


def half_plane_constraints(problem: PoseProblem, x, planes: HalfPlanes, *, jacobian=False):
    xy, rotation = problem.coordinates(x)
    if not len(planes.atoms):                 # no separating half planes in play
        return np.zeros((0, 3 * problem.k)) if jacobian else np.zeros(0)
    ia, ib, ip = planes.atoms.T
    a, b, p = xy[ia], xy[ib], xy[ip]
    v, w = b - a, p - a
    length = np.maximum(np.linalg.norm(v, axis=1), 1e-12)
    height = (v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]) / length
    if not jacobian:
        return planes.sides * height - planes.margin

    def perpendicular(vector):
        return np.column_stack((-vector[:, 1], vector[:, 0]))

    ga = perpendicular(p - b) / length[:, None] + height[:, None] * v / length[:, None] ** 2
    gb = -perpendicular(w) / length[:, None] - height[:, None] * v / length[:, None] ** 2
    gp = perpendicular(v) / length[:, None]
    rows = np.tile(np.arange(len(ia)), 3)
    atoms = np.concatenate((ia, ib, ip))
    gradients = np.concatenate((ga, gb, gp)) * np.tile(planes.sides, 3)[:, None]
    base = rows * (3 * problem.k) + 3 * problem.owner[atoms]
    result = np.zeros(len(ia) * 3 * problem.k)
    np.add.at(
        result,
        np.concatenate((base, base + 1, base + 2)),
        np.concatenate(
            (gradients[:, 0], gradients[:, 1], (gradients * rotation[atoms]).sum(axis=1))
        ),
    )
    return result.reshape(len(ia), 3 * problem.k)


def separation_options(problem: PoseProblem, x, pairs, *, width=4):
    beam = [(0.0, [], [])]
    for first, second in pairs:
        a, b = problem.bonds[first]
        c, d = problem.bonds[second]
        options = []
        for start, end, points in ((a, b, (c, d)), (c, d, (a, b))):
            for side in (-1.0, 1.0):
                atoms = np.array([(start, end, point) for point in points])
                planes = HalfPlanes(atoms, np.full(2, side))
                slack = half_plane_constraints(problem, x, planes)
                jac = half_plane_constraints(problem, x, planes, jacobian=True)
                if np.any((slack < 0) & (np.linalg.norm(jac, axis=1) < 1e-10)):
                    continue
                cost = float(np.minimum(slack, 0) @ np.minimum(slack, 0))
                options.append((cost, atoms.tolist(), [side, side]))
        if not options:
            return []
        candidates = [
            (cost + value, atoms + extra, sides + signs)
            for cost, atoms, sides in beam
            for value, extra, signs in options
        ]
        beam = sorted(candidates, key=lambda item: item[0])[:width]
    return [HalfPlanes(np.array(atoms, dtype=int), np.array(sides)) for _, atoms, sides in beam]


def repair_crossings(problem: PoseProblem, x, *, rounds=4, maxiter=200, deadline=None):
    current = x.copy()
    rank = problem.defect_rank(current)[0]
    report = {"trials": [], "accepted": [], "converged": False}
    radius = max(10.0, sum(frame.span + 1 for frame in problem.frames))

    def stereo_min(z):
        slack = problem.stereo_slack(z)
        return float(slack.min()) if slack.size else 0.0

    for round_index in range(rounds):
        xy, _ = problem.coordinates(current)
        pairs = crossing_pairs(problem.bonds, xy)
        if not len(pairs) and stereo_min(current) >= -1e-6:
            report["converged"] = True
            break
        if deadline is not None and time.monotonic() >= deadline:
            report["error"] = "deadline_exceeded"
            break
        best = None
        for planes in separation_options(problem, current, pairs, width=8):
            if deadline is not None and time.monotonic() >= deadline:
                break
            reference = current.copy()

            def objective(z, reference=reference):
                energy, gradient = problem.objective(z)
                change = z - reference
                return energy + 0.1 * float(change @ change), gradient + 0.2 * change

            scaled_maxiter = maxiter
            if deadline is not None:
                scaled_maxiter = max(
                    40, min(maxiter, int(max(0.0, deadline - time.monotonic()) / 0.05))
                )
            fit_constraints = [
                {"type": "eq", "fun": problem.closure, "jac": problem.closure_jac},
                {"type": "ineq", "fun": problem.angle_slack, "jac": problem.angle_slack_jac},
                *problem.stereo_constraints(),
            ]
            if len(planes.atoms):
                fit_constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda z, planes=planes: half_plane_constraints(problem, z, planes),
                        "jac": lambda z, planes=planes: half_plane_constraints(
                            problem, z, planes, jacobian=True
                        ),
                    }
                )
            fit = minimize(
                objective,
                reference,
                method="SLSQP",
                jac=True,
                bounds=[(-radius, radius), (-radius, radius), (None, None)] * problem.k,
                constraints=fit_constraints,
                options={"maxiter": scaled_maxiter, "ftol": 1e-9},
            )
            link_error = float(np.abs(problem.closure(fit.x)).max())
            angle_slack = float(problem.angle_slack(fit.x).min())
            plane_slack_values = half_plane_constraints(problem, fit.x, planes)
            plane_slack = (
                float(plane_slack_values.min()) if plane_slack_values.size else 0.0
            )
            stereo_slack = stereo_min(fit.x)
            # the half-plane margin keeps 0.08 clearance at the looser
            # tolerance, well above the zero distance a crossing needs
            feasible = link_error < 1e-7 and min(angle_slack, plane_slack, stereo_slack) >= -0.02
            candidate_rank = problem.defect_rank(fit.x)[0]
            report["trials"].append(
                {
                    "round": round_index,
                    "iterations": int(fit.nit),
                    "feasible": feasible,
                    "max_link_error": link_error,
                    "min_angle_slack": angle_slack,
                    "min_half_plane_slack": plane_slack,
                    "min_stereo_slack": stereo_slack,
                    "defect_rank": list(candidate_rank),
                }
            )
            if feasible and candidate_rank < rank and (best is None or candidate_rank < best[0]):
                best = (candidate_rank, fit.x.copy(), planes)
                if candidate_rank[:3] == (0, 0, 0) and stereo_slack >= -1e-6:
                    break
        if best is None:
            report["error"] = "no_feasible_topology_improvement"
            break
        rank, current, planes = best
        report["accepted"].append(
            {
                "round": round_index,
                "defect_rank": list(rank),
                "half_planes": planes.atoms.tolist(),
                "sides": planes.sides.tolist(),
            }
        )
    xy, _ = problem.coordinates(current)
    report["remaining_crossings"] = len(crossing_pairs(problem.bonds, xy))
    report["min_stereo_slack"] = stereo_min(current)
    report["converged"] = (
        report["remaining_crossings"] == 0 and report["min_stereo_slack"] >= -1e-6
    )
    return current, report
