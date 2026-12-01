from types import SimpleNamespace

import pytest
import torch

from molsight import routed_helm

pytest.importorskip("peptidecore")

from peptidecore import extended_library, from_helm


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


@pytest.mark.parametrize("extended, accepts_helm", [(False, True), (False, False), (True, True)])
def test_routes_by_image_and_falls_back_on_invalid_helm(monkeypatch, extended, accepts_helm):
    general, specialist = Model(), Model()
    library = extended_library() if extended else None
    helm = (
        "PEPTIDE1{[pentanoyl].D.[cyclohexyl-aa-4port].[dF].R.W.K.[am]}"
        "$PEPTIDE1,PEPTIDE1,2:R3-7:R3$$$V2.0"
        if extended or not accepts_helm
        else "PEPTIDE1{A.G.K}$PEPTIDE1,PEPTIDE1,3:R2-1:R1$$$V2.0"
    )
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
        text = [helm, "PEPTIDE"] if model is specialist else ["CC"] * len(values)
        return {"smiles": text, "terminated": [True] * len(values)}

    monkeypatch.setattr(routed_helm, "predict_images", predict)
    rows = routed_helm.RoutedHelm(general, specialist, router, library=library).predict(
        torch.tensor([0.0, 1.0, 2.0]).reshape(3, 1, 1, 1)
    )
    expected_sources = ["general", "helm" if accepts_helm else "general", "general"]
    fallback = [0.0, 2.0] if accepts_helm else [0.0, 1.0, 2.0]
    assert [row["source"] for row in rows] == expected_sources
    assert calls == [(specialist, [1.0, 2.0]), (general, fallback)]
    assert rows[1]["smiles"] == (from_helm(helm, library=library).smiles if accepts_helm else "CC")
    calls.clear()
    both = routed_helm.RoutedHelm(general, specialist, router, library=library).predict(
        torch.tensor([0.0, 1.0, 2.0]).reshape(3, 1, 1, 1), include_baseline=True
    )
    assert [row["baseline_smiles"] for row in both] == ["CC"] * 3
    assert [row["baseline_terminated"] for row in both] == [True] * 3
    assert [row["smiles"] for row in both] == [row["smiles"] for row in rows]
    assert calls == [(specialist, [1.0, 2.0]), (general, [0.0, 1.0, 2.0])]
