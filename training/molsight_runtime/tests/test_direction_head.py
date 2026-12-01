from pathlib import Path

import pytest
import torch
from molsight.direction import load_direction_head, predict_bond_directions
from molsight.prepared import file_hash
from torch import nn


def test_direction_head_uses_only_single_bonds_with_smiles_atom_order():
    class Head(nn.Module):
        def forward(self, values):
            difference = values[:, 0, 0] - values[:, 1, 0]
            return torch.stack((torch.zeros_like(difference), difference, -difference), dim=1)

    scores = predict_bond_directions(Head(), torch.tensor([[2.0], [0.0], [1.0]]), [0, 1, 2], "CC=O")

    assert [(a, b) for a, b, _ in scores] == [(0, 1)]
    probability = scores[0][2]
    assert sum(probability) == pytest.approx(1)
    assert probability[1] == max(probability)


def test_direction_artifact_rejects_another_backbone(tmp_path: Path):
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"backbone")
    head = nn.Sequential(nn.Flatten(), nn.Linear(8, 4), nn.GELU(), nn.Linear(4, 3))
    artifact = tmp_path / "direction.pth"
    torch.save({"checkpoint_sha256": file_hash(checkpoint), "head": head.state_dict()}, artifact)

    loaded = load_direction_head(artifact, checkpoint, device=torch.device("cpu"))
    torch.testing.assert_close(loaded(torch.ones(2, 2, 4)), head(torch.ones(2, 2, 4)))
    checkpoint.write_bytes(b"another")
    with pytest.raises(ValueError, match="matching backbone"):
        load_direction_head(artifact, checkpoint, device=torch.device("cpu"))
