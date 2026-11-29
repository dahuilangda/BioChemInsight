import numpy as np
import pytest

from cyclopeptide2d.accelerator import SearchScorer, _segment_cost
from cyclopeptide2d.kinematics import _atom_penalty, _joining_segment_costs, _segment_penalties


def test_cpu_device_does_not_require_cuda():
    scorer = SearchScorer("cpu")
    assert scorer.device == "cpu"
    assert scorer.gpu_batches == 0


def test_gpu_scores_match_cpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(11)
    new = rng.normal(size=(35, 8, 2))
    placed = rng.normal(size=(5, 25, 2))
    parents = np.arange(35) % len(placed)
    bonds = np.array([[0, 1], [2, 3], [1, 4], [5, 6]])
    segments = placed[:, np.array([[0, 1], [3, 4], [4, 5], [7, 8], [9, 10]])]
    ci = np.arange(35) % placed.shape[1]
    ni = 1
    scorer = SearchScorer("cuda")
    actual = scorer.costs(new, placed, parents, ni, ci, 0.88, bonds, segments, 0.25)

    expected = []
    for i, parent in enumerate(parents):
        gap = np.maximum(0.88 - np.linalg.norm(new[i, :, None] - placed[parent], axis=-1), 0)
        gap[ni, ci[i]] = 0
        expected.append(
            (
                80 * np.sum(gap**2),
                _segment_penalties(
                    new[i, bonds],
                    segments[parent],
                    margin=0.25,
                ),
            )
        )
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-5)
    assert scorer.gpu_batches == 1


def test_multi_device_shards_preserve_order_and_parent_mapping(monkeypatch):
    scorer = SearchScorer("cpu")
    scorer.devices = ("cuda:1", "cuda:0")
    parents = np.repeat([2, 0, 3, 1], 40)
    new = np.broadcast_to(np.arange(len(parents))[:, None, None], (len(parents), 128, 2))
    placed = np.broadcast_to(np.arange(4)[:, None, None], (4, 128, 2))
    ci = np.zeros(len(parents), dtype=int)
    seen = set()

    def score(
        device, coordinates, placed, parents, ni, ci, overlap, bonds, segments, margin, pairs
    ):
        seen.add(device)
        return np.column_stack((coordinates[:, 0, 0], placed[parents, 0, 0]))

    monkeypatch.setattr(scorer, "_device_costs", score)
    try:
        actual = scorer.costs(new, placed, parents, 0, ci, 0.88, [], None, 0)
    finally:
        scorer.close()
    np.testing.assert_array_equal(actual, np.column_stack((np.arange(len(parents)), parents)))
    assert seen == scorer.used_devices == {"cuda:0", "cuda:1"}
    assert scorer.gpu_batches == 1


def test_two_cuda_devices_match_single_device_scores():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("Two CUDA devices are required")
    rng = np.random.default_rng(19)
    coordinates = rng.normal(size=(128, 128, 2))
    placed = rng.normal(size=(4, 128, 2))
    parents = np.tile([3, 0, 2, 1], 32)
    ci = np.arange(len(parents)) % placed.shape[1]
    bonds = np.array([[0, 1], [2, 3]])
    segments = placed[:, bonds]
    inputs = coordinates, placed, parents, 1, ci, 0.88, bonds, segments, 0.25
    single = SearchScorer("cuda:0")
    dual = SearchScorer("cuda:1,0")
    try:
        expected = single.costs(*inputs)
        actual = dual.costs(*inputs)
    finally:
        dual.close()
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-5)
    assert dual.used_devices == {"cuda:0", "cuda:1"}


def test_cuda_does_not_count_disjoint_nearly_collinear_bonds_as_crossing():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    new = torch.tensor(
        [[[[-1.559500575, 6.787138939], [-2.163105488, 7.584422588]]]],
        dtype=torch.float32, device="cuda",
    )
    placed = torch.tensor(
        [[[[-0.352290809, 5.192571640], [0.251314074, 4.395287991]]]],
        dtype=torch.float32, device="cuda",
    )
    assert _segment_cost(new, placed, 0.25).item() == 0.0


def test_atom_broad_phase_matches_exhaustive_contacts():
    rng = np.random.default_rng(42)
    new = rng.normal(size=(8, 2))
    placed = rng.normal(size=(100, 2)) * 5
    placed[19] = new[0]
    gap = np.maximum(0.88 - np.linalg.norm(new[:, None] - placed, axis=-1), 0)
    gap[0, 19] = 0
    assert _atom_penalty(new, placed, 0, 19, 0.88) == pytest.approx(80 * np.sum(gap**2))


def test_batch_dispatch_starts_largest_layouts_on_separate_devices(monkeypatch):
    from threading import Barrier
    from types import SimpleNamespace

    from cyclopeptide2d import api

    devices = ("cuda:0", "cuda:1")
    monkeypatch.setattr(api, "SearchScorer", lambda _: SimpleNamespace(devices=devices))
    start_large = Barrier(2)

    def draw(molecule, *, device, **kwargs):
        atoms = molecule.GetNumAtoms()
        if atoms >= 8:
            start_large.wait(timeout=5)
        return api.LayoutResult(molecule, {"device": device, "atoms": atoms, **kwargs})

    monkeypatch.setattr(api, "_depict_molecule", draw)
    results = api.depict_many(
        ("C" * n for n in (9, 3, 8, 4)), device="cuda:all", seed=17, maxiter=20, time_budget=2
    )
    assert [item.report["atoms"] for item in results] == [9, 3, 8, 4]
    assert {results[i].report["device"] for i in (0, 2)} == set(devices)
    assert all(
        (item.report["seed"], item.report["maxiter"], item.report["time_budget"]) == (17, 20, 2)
        for item in results
    )


def test_cpu_batch_preserves_input_slots_after_size_ordering():
    from rdkit import Chem

    from cyclopeptide2d import depict_many

    short = "NCC(=O)NCC(=O)O"
    long = "NCC(=O)NCC(=O)NCC(=O)NCC(=O)O"
    inputs = [short, "*", long]
    serial = depict_many(inputs, report_invalid=True)
    parallel = depict_many(iter(inputs), cpu_workers=2, report_invalid=True)

    assert parallel[1].report == serial[1].report == {
        "qa_pass": False,
        "error": "input_contains_unresolved_atoms",
    }
    for index in (0, 2):
        expected, actual = serial[index], parallel[index]
        assert expected.accepted and actual.accepted
        assert Chem.MolToSmiles(actual.molecule) == Chem.MolToSmiles(expected.molecule)
        np.testing.assert_array_equal(
            actual.molecule.GetConformer().GetPositions(),
            expected.molecule.GetConformer().GetPositions(),
        )


def test_joining_segment_costs_match_independent_parent_scores():
    rng = np.random.default_rng(17)
    start, end = rng.uniform(-1, 1, (2, 16, 2))
    placed = rng.uniform(-1, 1, (16, 6, 2, 2))
    expected = [
        _segment_penalties(np.stack((a, b))[None], segments, margin=0.25)
        for a, b, segments in zip(start, end, placed, strict=True)
    ]
    np.testing.assert_array_equal(_joining_segment_costs(start, end, placed, 0.25), expected)
    np.testing.assert_array_equal(_joining_segment_costs(start, end, placed[:, :0], 0.25), np.zeros(16))
