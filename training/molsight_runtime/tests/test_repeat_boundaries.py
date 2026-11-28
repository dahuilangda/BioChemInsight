import pytest
from rdkit import Chem

from repeat_boundaries import rank_repeat_cut_candidates, repeat_cut_candidates


def test_bridge_cuts_keep_each_member_set_connected():
    molecule = Chem.MolFromSmiles("CCC.C")
    assert repeat_cut_candidates(molecule) == {
        frozenset((0,)),
        frozenset((1,)),
        frozenset((2,)),
        frozenset((0, 1)),
        frozenset((1, 2)),
    }


def test_ring_requires_two_cut_bonds():
    molecule = Chem.MolFromSmiles("C1CC1")
    assert repeat_cut_candidates(molecule) == {
        frozenset((0,)),
        frozenset((1,)),
        frozenset((2,)),
        frozenset((0, 1)),
        frozenset((0, 2)),
        frozenset((1, 2)),
    }


def test_rank_repeat_cut_candidates_uses_atom_order_and_a_fixed_limit():
    molecule = Chem.MolFromSmiles("CCC.C")
    scores = [0.8, 0.7, 0.1, 0.0]
    ranked = rank_repeat_cut_candidates(molecule, scores)
    assert [indices for _, indices in ranked] == [(0, 1), (0,), (1,), (1, 2), (2,)]
    assert rank_repeat_cut_candidates(molecule, scores, limit=2) == ranked[:2]
    assert rank_repeat_cut_candidates(molecule, scores, limit=0) == []


def test_rank_repeat_cut_candidates_rejects_unaligned_and_nonfinite_scores():
    molecule = Chem.MolFromSmiles("CC")
    with pytest.raises(ValueError, match="one finite"):
        rank_repeat_cut_candidates(molecule, [0.2])
    with pytest.raises(ValueError, match="one finite"):
        rank_repeat_cut_candidates(molecule, [0.2, float("nan")])
