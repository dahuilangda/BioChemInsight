from rdkit import Chem

from repeat_boundaries import repeat_cut_candidates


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
