import numpy as np
from rdkit import Chem

from cyclopeptide2d.solver import PoseProblem, peptide_frames


def test_contact_cache_respects_both_margins():
    molecule = Chem.MolFromSmiles("O=C1N[C@@H](CC)C(=O)N[C@@H](CO)C(=O)N[C@@H](C)1")
    frames, order, _ = peptide_frames(molecule)
    problem = PoseProblem(molecule, frames, order)
    xy, _ = problem.coordinates(problem.initial)

    narrow = problem.contact_candidates(xy, 0.01, 0.01)
    wide = problem.contact_candidates(xy, 2.0, 3.0)
    fresh = PoseProblem(molecule, frames, order).contact_candidates(xy, 2.0, 3.0)

    for small, cached, uncached in zip(narrow, wide, fresh, strict=True):
        assert len(small) < len(cached)
        np.testing.assert_array_equal(cached, uncached)
