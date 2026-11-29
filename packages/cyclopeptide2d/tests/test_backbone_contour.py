import numpy as np
import pytest

from cyclopeptide2d.geometry import DEFAULT_CONFIG, _layout_metrics, backbone_contour


def test_contour_distinguishes_a_circle_and_irregular_ring():
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.stack((10 * np.cos(angles), 10 * np.sin(angles)), axis=1)
    points = np.concatenate((ring, [[0, 0], [9.9, 0], [12, 0]]))

    circular = backbone_contour(points, range(24), 1.0)
    irregular = backbone_contour(points * [1.4, 0.6], range(24), 1.0)
    shifted = backbone_contour(points + [30, -15], range(24), 1.0)

    assert circular["circle_fit_relative_rms"] == pytest.approx(0.0, abs=1e-10)
    assert irregular["circle_fit_relative_rms"] > 0.15
    assert shifted["circle_fit_relative_rms"] == pytest.approx(
        circular["circle_fit_relative_rms"], abs=1e-10
    )
    assert circular["deep_interior_atoms"] == [24]
    assert circular["max_interior_depth_bonds"] > 9


def test_contour_ignores_rounding_at_one_bond_depth():
    points = np.array([[0, 0], [4, 0], [4, 4], [0, 4],
                       [2, np.nextafter(1.0, 2.0)], [2, 1.01]])

    contour = backbone_contour(points, range(4), 1.0)

    assert contour["deep_interior_atoms"] == [5]
    assert contour["max_interior_depth_bonds"] == pytest.approx(1.01)


def test_crosslink_cycle_is_screened_for_an_open_backbone():
    angles = np.linspace(0, 2 * np.pi, 18, endpoint=False)
    positions = dict(enumerate(zip(10 * np.cos(angles), 10 * np.sin(angles), strict=True)))
    ring = tuple(positions)
    path = ring[:14]
    adjacency = [{(i - 1) % 18, (i + 1) % 18} for i in ring]
    bonds = [(i, (i + 1) % 18) for i in ring]

    metrics = _layout_metrics(
        positions,
        adjacency,
        list(path),
        bonds,
        DEFAULT_CONFIG,
        backbone_paths=[(path, False)],
        macrocycles=[ring],
    )

    assert len(metrics["closed_backbone_contours"]) == 1
    assert metrics["closed_backbone_contours"][0]["backbone_atoms"] == 18
    assert metrics["closed_backbone_contours"][0]["circle_fit_relative_rms"] == pytest.approx(
        0.0, abs=1e-10
    )
