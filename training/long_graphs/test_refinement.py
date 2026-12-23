import json
from types import SimpleNamespace

import pytest
import torch

from training.long_graphs.features import load, save_points
from training.long_graphs.frontier import position_loss
from training.long_graphs.oracle import coordinate_errors
from training.long_graphs.train import digest
from utils.MolNexTR.atom_refinement import AtomRefinement, bond_geometry


def test_geometry_pairs_wedge_directions_and_masks_padding():
    points = torch.tensor([[[1., 2.], [4., 2.], [9., 9.]]])
    scores = torch.zeros(1, 7, 3, 3)
    scores[0, 5, 0, 1] = scores[0, 6, 1, 0] = 100
    valid = torch.tensor([[True, True, False]])
    geometry = bond_geometry(points, scores, valid).view(1, 3, 6, 6)
    assert geometry[0, 0, 4, 0] == geometry[0, 1, 5, 0] == 1
    assert geometry[0, 0, 4, 1] == -geometry[0, 1, 5, 1] > 0
    assert not geometry[0, 2].any()
    torch.testing.assert_close(bond_geometry(points + 5, scores, valid), geometry.flatten(2))


def test_refinement_is_bounded_and_order_equivariant():
    torch.manual_seed(7)
    refiner = AtomRefinement(16, 8, 64)
    hidden = torch.randn(2, 9, 16, requires_grad=True)
    image = torch.randn(2, 16, 8, requires_grad=True)
    scores = torch.randn(2, 7, 3, 3, requires_grad=True)
    positions = torch.tensor([[1, 3, 8], [2, 5, 0]])
    points = torch.rand(2, 3, 2)
    initial = refiner(hidden, positions, image, points, scores)
    torch.testing.assert_close(initial, points, atol=0, rtol=0)
    torch.nn.init.normal_(refiner.output[-1].weight, std=.1)
    refined = refiner(hidden, positions, image, points, scores)
    assert (refined - points).abs().max() <= 1 / 63
    assert torch.equal(refined[1, 2], points[1, 2])
    result = refiner(hidden, positions.flip(1), image, points.flip(1), scores.flip((2, 3)))
    torch.testing.assert_close(refined, result.flip(1))
    refined.sum().backward()
    for tensor in (hidden, scores, image):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
    assert not scores.grad[1, :, 2].any()
    assert not hidden.grad[1, 0].any()


def test_subcell_loss_uses_emitted_positions_and_excludes_padding():
    refiner = AtomRefinement(8, 4, 8)
    tokenizer = SimpleNamespace(offset=5, maxx=8)
    positions = torch.tensor([[3, 0]])
    labels = torch.tensor([[1, 3, 7, 16, 2]])
    xy = [torch.tensor([[2 / 7, 3 / 7], [0., 0.]])]
    scores = torch.zeros(1, 7, 2, 2)
    grid, hidden = torch.zeros(1, 9, 4), torch.zeros(1, 5, 8)
    assert position_loss(refiner, tokenizer, grid, labels, hidden, positions, scores, xy) == 0
    labels[0, 2] += 1
    loss = position_loss(refiner, tokenizer, grid, labels, hidden, positions, scores, xy)
    assert loss.item() == pytest.approx(.45)
    loss.backward()
    assert refiner.output[-1].bias.grad[0] > 0


def test_coordinate_errors_use_grid_units():
    truth = torch.tensor([[0., 0.], [.5, .05]])
    moved = torch.tensor([[.3, .4], [.5, 0.]])
    errors = coordinate_errors(moved, truth, 10)
    assert errors == dict(atoms=2, distance=pytest.approx(5.5), beyond_half=1)


def test_coordinates_are_bound_to_feature_manifest(tmp_path):
    model = tmp_path / 'model'
    model.write_bytes(b'base')
    sample = (torch.ones(2), torch.ones(2), torch.arange(8), torch.tensor([3, 6]), torch.zeros(2, 2))
    torch.save([sample], tmp_path / 'part.pt')
    info = dict(data='rows', model=digest(model), count=1, files=['part.pt'])
    (tmp_path / 'manifest.json').write_text(json.dumps(info))
    for invalid in (torch.rand(1, 2), torch.full((2, 2), torch.nan)):
        save_points(tmp_path, info, [invalid])
        with pytest.raises(ValueError, match='Invalid coordinate'):
            load(tmp_path, model, with_points=True)
    xy = torch.rand(2, 2)
    save_points(tmp_path, info, [xy])
    assert len(load(tmp_path, model)[0][0]) == len(sample)
    torch.testing.assert_close(load(tmp_path, model, with_points=True)[0][0], (*sample, xy))
    info['data'] = 'other'
    (tmp_path / 'manifest.json').write_text(json.dumps(info))
    with pytest.raises(ValueError, match='Coordinate targets'):
        load(tmp_path, model, with_points=True)
