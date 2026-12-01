import torch

from training.peptide_data import spatial_recovery
from training import molsight_hybrid


class Head:
    def read(self, encoded, points, image_size):
        return points.flatten().tolist()


def test_single_peak_recovery_requires_unique_structure(monkeypatch):
    points = torch.arange(3).reshape(1, 3, 1)
    scores = torch.tensor([0.9, 0.2, 0.3])

    def decode(_, retained):
        text = {(0, 2): "CC", (0, 1): "CO"}.get(tuple(retained))
        return {"parse_success": text is not None, "smiles": text}

    monkeypatch.setattr(spatial_recovery, "decode_visible", decode)
    assert spatial_recovery.recover_visible(Head(), None, points, scores, 768, 1)["smiles"] == "CC"
    assert spatial_recovery.recover_visible(Head(), None, points, scores, 768, 2) is None


def test_carbon_hydrogen_recovery_preserves_bonds_and_requires_one_candidate():
    points = torch.tensor([[[0.25, 0.5], [0.75, 0.5]]])

    def categorical(values, count):
        return torch.nn.functional.one_hot(torch.tensor(values), count).float().unsqueeze(0)

    states = {
        "elements": categorical([6, 6], 119),
        "charge": categorical([8, 8], 17),
        "isotope": categorical([0, 0], 513),
        "radicals": categorical([0, 0], 9),
        "aromatic": categorical([0, 0], 2),
        "hydrogens": categorical([4, 3], 9),
        "aliases": categorical([0, 0], 1),
        "joint_bonds": categorical([[0, 1], [1, 0]], 9),
        "double_defined": categorical([[0, 0], [0, 0]], 2),
    }
    baseline = spatial_recovery.decode_visible(points, states)
    recovered = spatial_recovery.decode_with_carbon_hydrogen_recovery(points, states)
    assert not baseline["parse_success"]
    assert recovered["smiles"] == "CC"
    assert recovered["raw_graph"]["edges"] == baseline["raw_graph"]["edges"]
    assert recovered["hydrogen_recovery"] == {"atom": 0, "before": 4, "after": 3}
    assert states["hydrogens"].argmax(-1).tolist() == [[4, 3]]
    ambiguous = {**states, "hydrogens": categorical([4, 4], 9)}
    assert not spatial_recovery.decode_with_carbon_hydrogen_recovery(points, ambiguous)["parse_success"]


def test_repaired_peptide_requires_connectivity_agreement_with_complete_ar(monkeypatch):
    monkeypatch.setattr(molsight_hybrid, "peptide_graph", lambda _: True)
    monkeypatch.setattr(molsight_hybrid, "complete_ar", lambda text, terminated: text if terminated else None)
    visual = {"parse_success": True, "smiles": "C[C@H](O)F", "hydrogen_recovery": {"atom": 1}}
    revised = molsight_hybrid.select_prediction("C[C@@H](O)F", True, visual, "peptide_visible")
    assert revised["smiles"] == visual["smiles"]
    assert revised["reason"] == "AR_connectivity_matches_recovered_peptide"
    different = molsight_hybrid.select_prediction("CC(O)Cl", True, visual, "peptide_visible")
    assert different["smiles"] == "CC(O)Cl"
    preserved = molsight_hybrid.select_prediction("C[C@@H](O)F", True, visual, "preserve_ar")
    assert preserved["branch"] == "molsight_ar"
