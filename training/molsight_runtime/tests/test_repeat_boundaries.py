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


def test_rank_prediction_stream_keeps_rejected_records():
    import json

    from rank_repeat_boundaries import rank_predictions

    molecule = Chem.MolFromSmiles("CCC")
    row = {
        "id": "valid",
        "molfile": Chem.MolToMolBlock(molecule),
        "atoms": [{"repeat_membership_score": score} for score in (0.9, 0.8, 0.1)],
    }
    inputs = [row, {"id": "invalid"}, {**row, "id": "unaligned", "atoms": []}]
    result = list(rank_predictions(map(json.dumps, inputs), limit=1))

    assert [record["id"] for record in result] == ["valid", "invalid", "unaligned"]
    assert result[0]["candidates"][0]["atoms"] == (0, 1)
    assert result[1]["error"] == "missing_molfile"
    assert result[2]["error"] == "Expected one finite repeat membership score per atom"


def test_fitted_ranking_can_change_candidate_order():
    from repeat_boundaries import RepeatBoundaryRanker

    molecule = Chem.MolFromSmiles("CCC")
    scores = [0.9, 0.8, 0.1]
    ranker = RepeatBoundaryRanker.from_parameters(
        {"weights": [0, 0, 0, -1, 0, 0, 0, 0, 0], "mean": [0] * 9, "scale": [1] * 9}
    )

    assert rank_repeat_cut_candidates(molecule, scores, limit=1)[0][1] == (0, 1)
    assert len(rank_repeat_cut_candidates(molecule, scores, limit=1, ranker=ranker)[0][1]) == 1
