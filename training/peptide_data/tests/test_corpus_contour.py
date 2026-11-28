import pytest

from training.peptide_data.engine_corpus import has_near_circular_backbone


@pytest.mark.parametrize(
    ("atoms", "deviation", "rejected"),
    [(17, 0.001, False), (18, 0.001, True), (18, 0.03, False), (44, 0.251, False)],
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
