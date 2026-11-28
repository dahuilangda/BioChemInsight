from types import SimpleNamespace

import pytest
import torch

from molsight import routed_helm

pytest.importorskip("peptidecore")


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("image_pos_embed", torch.zeros(1, 1, 1, 1))
        self.image_encoder = torch.nn.Identity()
        self.tokenizer = SimpleNamespace(stoi={})

    def get_image_features(self, images):
        return self.image_encoder(images)

    def image_positions(self, _):
        return self.image_pos_embed


def test_routes_by_image_and_falls_back_on_invalid_helm(monkeypatch):
    general, specialist = Model(), Model()
    head = torch.nn.Linear(2, len(routed_helm.DOMAINS))
    head.weight.data.zero_()
    head.bias.data.zero_()
    head.weight.data[-1, 0] = 10
    router = {
        "domains": routed_helm.DOMAINS,
        "mean": torch.zeros(2),
        "scale": torch.ones(2),
        "model": head.state_dict(),
        "threshold": 0.9,
    }
    calls = []

    def predict(model, images, *, image_features):
        values = images.flatten().tolist()
        assert torch.equal(images, image_features)
        calls.append((model, values))
        text = (
            ["PEPTIDE1{A.G.K}$PEPTIDE1,PEPTIDE1,3:R2-1:R1$$$V2.0", "PEPTIDE"]
            if model is specialist
            else ["CC"] * len(values)
        )
        return {"smiles": text, "terminated": [True] * len(values)}

    monkeypatch.setattr(routed_helm, "predict_images", predict)
    rows = routed_helm.RoutedHelm(general, specialist, router).predict(
        torch.tensor([0.0, 1.0, 2.0]).reshape(3, 1, 1, 1)
    )
    assert [row["source"] for row in rows] == ["general", "helm", "general"]
    assert calls == [(specialist, [1.0, 2.0]), (general, [0.0, 2.0])]
    assert rows[1]["smiles"] != "CC"
