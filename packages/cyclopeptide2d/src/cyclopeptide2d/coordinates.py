"""Cartesian atoms and rigid ring systems in one coordinate chart."""

import math

import numpy as np


class RigidCoordinates:
    def __init__(self, reference, templates, *, fixed=()):
        self.reference = reference.copy()
        self.fixed = set(fixed)
        self.owner = np.arange(len(reference))
        self.groups = []
        ring_atoms = set()
        for ids, template in templates:
            order = np.argsort(ids)
            ids = np.asarray(ids, dtype=int)[order]
            template = np.asarray(template)[order]
            ring_atoms.update(ids)
            self.owner[ids] = ids[0]
            if self.fixed.intersection(ids):
                self.fixed.update(ids)
            target = reference[ids]
            centre = target.mean(axis=0)
            native = template - template.mean(axis=0)
            best = None
            for sign in (1, -1):
                local = native * [1, sign]
                u, _, vt = np.linalg.svd(local.T @ (target - centre))
                if np.linalg.det(u @ vt) < 0:
                    u[:, -1] *= -1
                rotation = u @ vt
                error = float(np.sum((local @ rotation + centre - target) ** 2))
                if best is None or error < best[0]:
                    best = error, local, rotation
            _, local, rotation = best
            if self.fixed.intersection(ids):
                continue
            self.reference[ids] = local @ rotation + centre
            self.groups.append((ids, local, centre, math.atan2(rotation[0, 1], rotation[0, 0])))
        self.free = np.asarray(
            sorted(set(range(len(reference))) - ring_atoms - self.fixed), dtype=int
        )
        values = list(self.reference[self.free].ravel())
        self.bodies = []
        for ids, local, centre, angle in self.groups:
            self.bodies.append((ids, local, len(values)))
            values.extend((*centre, angle))
        self.initial = np.asarray(values)
        self.last = None
        # Where a Cartesian derivative at an atom lands in the chart: free atoms
        # own two coordinates, the atoms of a ring body share its three.
        self._free_slot = np.full(len(reference), -1, dtype=int)
        self._free_slot[self.free] = np.arange(len(self.free))
        self._offsets = np.array([offset for _, _, offset in self.bodies], dtype=int)
        if self.bodies:
            self._body_atoms = np.concatenate([ids for ids, _, _ in self.bodies]).astype(int)
            self._body_local = np.concatenate([local for _, local, _ in self.bodies])
            self._starts = np.cumsum([0] + [len(ids) for ids, _, _ in self.bodies[:-1]])
            self._body_of_atom = np.full(len(reference), -1, dtype=int)
            self._body_of_atom[self._body_atoms] = np.repeat(
                np.arange(len(self.bodies)), [len(ids) for ids, _, _ in self.bodies]
            )
        else:
            self._body_atoms = np.empty(0, dtype=int)
            self._body_local = np.empty((0, 2))
            self._starts = np.empty(0, dtype=int)
            self._body_of_atom = np.full(len(reference), -1, dtype=int)
        self._rotated = np.empty((0, 2))
        self._derivative = np.zeros((len(reference), 2))

    def coordinates(self, values):
        if self.last is None or not np.array_equal(self.last, values):
            self.xy = self.reference.copy()
            self.xy[self.free] = values[: 2 * len(self.free)].reshape(-1, 2)
            if self.bodies:
                # every ring body at once: x, y and angle of each, then its atoms
                x, y, angle = (values[self._offsets + part] for part in (0, 1, 2))
                co, si = np.cos(angle), np.sin(angle)
                body = self._body_of_atom[self._body_atoms]
                lx, ly = self._body_local[:, 0], self._body_local[:, 1]
                self._rotated = np.stack(
                    (lx * co[body] - ly * si[body], lx * si[body] + ly * co[body]), axis=1
                )
                self.xy[self._body_atoms] = self._rotated + np.stack((x[body], y[body]), axis=1)
                self._derivative = np.zeros((len(self.reference), 2))
                self._derivative[self._body_atoms, 0] = -self._rotated[:, 1]
                self._derivative[self._body_atoms, 1] = self._rotated[:, 0]
            self.last = values.copy()
        return self.xy

    def pullback(self, jacobian, values):
        self.coordinates(values)
        rows = jacobian.reshape(-1, len(self.reference), 2)
        result = np.zeros((len(rows), len(values)))
        result[:, : 2 * len(self.free)] = rows[:, self.free].reshape(len(rows), 2 * len(self.free))
        if self.bodies:
            # a body moves by the sum of the derivatives at its atoms, and turns
            # by their moment about its centre
            gathered = rows[:, self._body_atoms]
            result[:, self._offsets] = np.add.reduceat(gathered[:, :, 0], self._starts, axis=1)
            result[:, self._offsets + 1] = np.add.reduceat(gathered[:, :, 1], self._starts, axis=1)
            moment = (gathered * self._derivative[self._body_atoms]).sum(axis=2)
            result[:, self._offsets + 2] = np.add.reduceat(moment, self._starts, axis=1)
        return result

    def scatter(self, rows, atoms, gx, gy, count, values):
        """Dense Jacobian in chart coordinates from Cartesian entries.

        Entry e belongs to row rows[e] and differentiates with respect to the
        position of atom atoms[e] by (gx[e], gy[e]). The result has `count`
        rows; entries of one row that reach the same coordinate are summed."""
        self.coordinates(values)
        width = len(self.initial)
        base = np.asarray(rows, dtype=int) * width
        columns, weights = [], []
        free = self._free_slot[atoms] >= 0
        if free.any():
            slot = 2 * self._free_slot[atoms[free]]
            columns += [base[free] + slot, base[free] + slot + 1]
            weights += [gx[free], gy[free]]
        # fixed atoms sit in no body and own no coordinate: they get no entry
        body = self._body_of_atom[atoms] >= 0
        if body.any():
            offset = self._offsets[self._body_of_atom[atoms[body]]]
            moment = self._derivative[atoms[body]]
            gx_body, gy_body = gx[body], gy[body]
            columns += [base[body] + offset, base[body] + offset + 1, base[body] + offset + 2]
            weights += [
                gx_body,
                gy_body,
                gx_body * moment[:, 0] + gy_body * moment[:, 1],
            ]
        if not columns:
            return np.zeros((count, width))
        return np.bincount(
            np.concatenate(columns), weights=np.concatenate(weights), minlength=count * width
        ).reshape(count, width)

    def bounds(self, radius):
        bounds = [(-radius, radius)] * (2 * len(self.free))
        bounds.extend(
            bound
            for _ in self.bodies
            for bound in ((-radius, radius), (-radius, radius), (None, None))
        )
        return bounds
