import pytest
import torch

from utils.MolNexTR.image_pose import ImageAtomPose
from training.long_graphs.pose_loss import (
    PoseAccuracy,
    cell_targets,
    offset_targets,
    pose_loss,
)


def test_cell_targets_name_the_cell_and_weight_its_neighbourhood():
    points = torch.tensor([[[.5, .5], [0., 0.]]])
    cells, near = cell_targets(points, 16)
    assert cells.tolist() == [[8 * 16 + 8, 0]]
    assert near.shape == (1, 2, 16, 16) and near[0, 0, 8, 8] == 1
    assert near[0, 0, 9, 8] == pytest.approx(torch.exp(torch.tensor(-1 / (2 * 1.5 ** 2))).item())
    assert near[0, 0, 12, 8] < .05 and near[0, 1, 0, 0] == 1


def test_offset_targets_are_the_sub_cell_remainder():
    points = torch.tensor([[[8.25 / 16, 8.75 / 16], [.5, .5]]])
    delta = offset_targets(points, 16)
    assert delta[0, 0].tolist() == pytest.approx([-.25, .25]) and delta[0, 1].tolist() == pytest.approx([-.5, -.5])


def test_loss_is_zero_for_a_correct_prediction_and_positive_otherwise():
    points = torch.tensor([[[.513, .487], [.252, .748]]])
    cells, _ = cell_targets(points, 16)
    scores = torch.full((1, 2, 256), -torch.inf).scatter_(2, cells[..., None], 0.).reshape(1, 2, 16, 16).requires_grad_(True)
    offset = torch.atanh(offset_targets(points, 16) / .5).requires_grad_(True)
    total, cell, regression = pose_loss(scores, offset, points, 16)
    assert cell.item() < 1e-5 and regression.item() < 1e-5 and total.item() < 1e-4
    wrong_scores = torch.zeros_like(scores, requires_grad=True)
    wrong_offset = torch.zeros_like(offset, requires_grad=True)
    total, cell, _regression = pose_loss(wrong_scores, wrong_offset, points, 16)
    assert cell.item() > 5.
    total.backward()
    assert wrong_scores.grad.abs().sum() > 0 and wrong_offset.grad.abs().sum() > 0


def test_padding_atoms_do_not_contribute_to_the_loss():
    points = torch.tensor([[[.5, .5], [.2, .8]]])
    scores = torch.zeros(1, 2, 16, 16)
    scores[0, 1] = -torch.inf
    torch.testing.assert_close(pose_loss(scores, None, points, 16)[1], pose_loss(scores[:, :1], None, points[:, :1], 16)[1])


def test_pose_head_learns_to_attend_near_the_true_cells():
    torch.manual_seed(11)
    pose = ImageAtomPose(32, 48, refine=True)
    atoms, image = torch.randn(2, 3, 32), torch.randn(2, 96, 96, 48)
    points = torch.tensor([[[.52, .48], [.11, .91], [.75, .30]], [[.05, .05], [.5, .5], [.95, .95]]])
    grid = torch.stack(torch.meshgrid((torch.arange(96.) + .5) / 96, (torch.arange(96.) + .5) / 96, indexing='ij'), -1)
    optimizer = torch.optim.AdamW(pose.parameters(), lr=3e-3)
    for _ in range(300):
        keys = pose.key(torch.cat((image.flatten(1, 2), grid.flatten(0, 1).expand(2, -1, -1)), -1))
        queries = pose.query(atoms)
        scores = (queries @ keys.transpose(1, 2) / (96 ** .5)).unflatten(-1, (96, 96))
        cells = scores.flatten(-2).argmax(-1)
        offset = pose.offset(torch.cat((queries, keys.gather(1, cells.unsqueeze(-1).expand(-1, -1, 96))), -1))
        optimizer.zero_grad()
        pose_loss(scores, offset, points, 96)[0].backward()
        optimizer.step()
    with torch.no_grad():
        prob = scores.flatten(-2).softmax(-1).reshape(2, 3, 96, 96)
        cells, _ = cell_targets(points, 96)
        rows, columns = cells.divide(96, rounding_mode='floor'), cells.remainder(96)
        near = sum(prob[b, a, max(0, r - 2):r + 3, max(0, c - 2):c + 3].sum() for b in range(2) for a in range(3)
                   for r, c in [(int(rows[b, a]), int(columns[b, a]))]) / 6
    assert near > .03 and near < .5


def test_accuracy_metric_counts_within_tolerance():
    metric = PoseAccuracy(96)
    metric.update(torch.tensor([[[.5, .5]]]), torch.tensor([[48 * 96 + 48]]), torch.tensor([[[0., 0.]]]))
    result = metric.compute()
    assert result['within_1'] == 1. and result['median'] < 1.
