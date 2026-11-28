import torch

from training.peptide_data import spatial_recovery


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
