import numpy as np
import pytest
from cyclopeptide2d import frames
from peptidecore import from_helm

from training.peptide_data.engine_corpus import _worker, has_near_circular_backbone


@pytest.mark.parametrize(
    ("atoms", "deviation", "rejected"),
    [(8, 0.001, False), (9, 0.001, True), (9, 0.03, False), (44, 0.251, False)],
)
def test_circular_backbone_screen(atoms, deviation, rejected):
    report = {
        "metrics": {
            "closed_backbone_contours": [
                {"backbone_atoms": atoms, "circle_fit_relative_rms": deviation}
            ]
        }
    }
    assert has_near_circular_backbone(report) is rejected



def test_worker_rejects_a_geometrically_valid_regular_ring(tmp_path, monkeypatch):
    def regular(count):
        angles = 2 * np.pi * np.arange(count) / count
        radius = 1.5 / (2 * np.sin(np.pi / count))
        return radius * np.column_stack((np.cos(angles), np.sin(angles)))

    monkeypatch.setattr(frames, "_small_cycle_template", regular)
    helm = "PEPTIDE1{P.V.P.V}$PEPTIDE1,PEPTIDE1,4:R2-1:R1$$$V2.0"
    chemistry = from_helm(helm)
    result = _worker((0, chemistry.smiles, helm, "test", 0, 15, str(tmp_path)))
    assert result["engine_report"]["qa_pass"]
    assert result["status"] == "failed"
    assert result["reason"] == "near_circular_backbone"
    assert not list(tmp_path.iterdir())
