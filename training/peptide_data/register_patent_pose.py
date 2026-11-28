from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import minimize

from .wedge_pixels import wedge_class


@dataclass(frozen=True)
class WedgeCheck:
    start: int
    end: int
    expected: int
    observed: int


@dataclass(frozen=True)
class PatentPose:
    pixel_coordinates: NDArray[np.float64]
    bond_ink_error_px: float
    wedges: tuple[WedgeCheck, ...]


def register_patent_pose(molecule: Chem.Mol, ink: NDArray[np.floating]) -> PatentPose | None:
    if ink.ndim != 2:
        raise ValueError("Expected a two-dimensional ink image")
    if not molecule.GetNumConformers() or not molecule.GetNumAtoms():
        return None
    pose = molecule.GetConformer().GetPositions()[:, :2] * [1, -1]
    extent = np.ptp(pose, axis=0)
    if not np.isfinite(pose).all() or extent.min() < 0.1:
        return None
    points = (pose - pose.min(axis=0)) / extent
    plain_bonds = []
    wedges = []
    for bond in molecule.GetBonds():
        stereo = bond.GetIntProp("_MolFileBondStereo") if bond.HasProp("_MolFileBondStereo") else 0
        first, last = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if stereo in (1, 6):
            wedges.append((first, last, 5 if stereo == 1 else 6))
        elif stereo == 0 and bond.GetBondType() == Chem.BondType.SINGLE:
            plain_bonds.append((first, last))
    if len(plain_bonds) < 5 or not wedges:
        return None

    foreground = ink > 0.5
    y, x = np.nonzero(foreground)
    if not x.size:
        return None
    origin = np.array([x.min(), y.min()], dtype=float)
    extent = np.array([x.max(), y.max()], dtype=float) - origin
    if extent.min() < 10:
        return None

    segments = points[np.asarray(plain_bonds)]
    ratios = np.linspace(0.3, 0.7, 7)[None, :, None]
    samples = (segments[:, :1] * (1 - ratios) + segments[:, 1:] * ratios).reshape(-1, 2)
    distance = distance_transform_edt(~foreground)

    def transform(xy, parameters):
        return origin + extent * parameters[:2] + xy * extent * np.exp(parameters[2:])

    def energy(parameters):
        pixels = transform(samples, parameters)
        offsets = map_coordinates(distance, pixels[:, ::-1].T, order=1, mode="constant", cval=20)
        return float(np.minimum(offsets, 10).mean())

    parameters = np.zeros(4)
    offsets = np.array(list(product((-1, 0, 1), repeat=4)))
    for step in (0.04, 0.015, 0.006):
        parameters = min(parameters + step * offsets, key=energy)
    refined = minimize(
        energy,
        parameters,
        method="Powell",
        bounds=[(value - 0.01, value + 0.01) for value in parameters],
        options={"maxiter": 45, "xtol": 0.0005},
    )
    parameters = min((parameters, refined.x), key=energy)
    pixels = transform(points, parameters)
    checks = tuple(
        WedgeCheck(first, last, expected, wedge_class(ink, pixels[first], pixels[last]))
        for first, last, expected in wedges
    )
    return PatentPose(pixels, energy(parameters), checks)
