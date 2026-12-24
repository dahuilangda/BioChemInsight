from types import SimpleNamespace

import pytest
import torch

from training.long_graphs.branch_data import atom_initials, batch_states, branch_targets
from training.long_graphs.branch_train import calibrate, density, image_errors, objective
from training.long_graphs.test_neighborhood import decoder
from utils.MolNexTR.bond_neighborhood import BondNeighborhood
from utils.MolNexTR.branch_decoder import BranchDecoder


def sample():
    vocab = SimpleNamespace(offset=10, maxx=16, maxy=16,
                            stoi={'(': 3, ')': 4, '=': 5, '#': 6, '[': 7, ']': 8})
    tokens = torch.tensor([1, 9, 10, 26, 9, 12, 26, 3, 5, 9, 12, 28, 4, 9, 14, 26, 2])
    indices = torch.tensor([3, 6, 11, 15])
    edges = torch.tensor([[0, 1, 0, 0], [1, 0, 2, 1], [0, 2, 0, 0], [0, 1, 0, 0]])
    points = torch.tensor([[.45, 0], [2., 0], [2., 2], [4., 0]]) / 15
    return tokens, indices, edges, points, vocab


def test_unvisited_endpoints_follow_actual_branch_order():
    labels, indices, edges, points, vocab = sample()
    args = labels, indices, edges, points, vocab
    steps, first, action, count, offsets = branch_targets(labels, *args, teacher=True)
    assert torch.equal(steps, indices)
    assert first.all()
    assert action.tolist() == [9, 3, 4, 2]
    assert count.tolist() == [1, 2, 0, 0]
    assert density(offsets, 11).sum(1).tolist() == [1, 2, 0, 0]
    _, first, action, count, _ = branch_targets(labels, *args, teacher=False)
    assert first.all()
    assert action.tolist() == [-100, 3, 4, -100]
    assert count.tolist() == [1, 2, 0, 0]


def test_neighboring_cells_can_identify_the_same_visited_atom():
    labels, indices, edges, points, vocab = sample()
    tokens = torch.tensor([1, 9, 10, 26, 9, 11, 26, 9, 12, 26, 2])
    args = labels, indices, edges, points, vocab
    _, first, _, count, _ = branch_targets(tokens, *args, teacher=False)
    assert first.tolist() == [True, False, True]
    assert count[-1] == 2
    points[1, 0] = 1.55 / 15
    _, first, _, count, _ = branch_targets(tokens[3:], *args, teacher=False)
    assert first.tolist() == [False, True]
    assert count[-1] == 3
    with pytest.raises(ValueError, match='Atom positions'):
        branch_targets(tokens, *args, teacher=True)


def test_action_uses_the_first_character_of_the_atom():
    vocab = SimpleNamespace(stoi={']': 8, '[': 7, 'C': 9, 'l': 6, 'B': 4, 'r': 5})
    labels = torch.tensor([1, 9, 6, 10, 26, 4, 5, 12, 28, 7, 9, 8, 13, 30, 2])
    initials = atom_initials(labels, torch.tensor([4, 8, 13]), vocab)
    assert initials.tolist() == [9, 4, 7]


def test_density_splits_subcell_targets_and_ignores_padding():
    positions = torch.tensor([[[.25, 1.5], [-100., -100.], [10., 1.]]])
    target = density(positions, 5).view(5, 5)
    torch.testing.assert_close(target[2:4, 3:], torch.tensor([[.375, .375], [.125, .125]]))
    assert target.sum() == 1


def test_branch_updates_are_causal_and_keep_coordinate_logits():
    torch.manual_seed(173)
    head = decoder(True, True, True)
    head.neighborhood = BondNeighborhood(head.tokenizer, 8, 16, coverage=True, calibrated=True, branch=True)
    grid = head.neighborhood
    branch = grid.branch
    grid.branch = None
    memory = torch.randn(2, 4, 32)
    local = torch.randn(2, 8, 8, 8)
    labels = torch.tensor([[1, 5, 12, 29, 2, 0, 0, 0], [1, 5, 10, 26, 6, 12, 28, 2]])
    original = head(memory, labels, None, local_features=local)[0]
    grid.branch = branch
    torch.testing.assert_close(head(memory, labels, None, local_features=local)[0], original)
    with torch.no_grad():
        grid.branch.action[-1].weight.normal_(std=.25)
    result = head(memory, labels, None, local_features=local)[0]
    torch.testing.assert_close(result[..., 10:], original[..., 10:], rtol=0, atol=0)
    torch.testing.assert_close(result[..., :10].logsumexp(-1), original[..., :10].logsumexp(-1))
    changes = (result != original).any(-1)
    assert changes.nonzero().tolist() == [[0, 3], [1, 3], [1, 6]]
    updates = []
    hook = grid.register_forward_hook(lambda _, args, outputs: updates.append(outputs[0]))
    head.decode(memory, beam_size=1, n_best=1, labels=labels, max_length=7, local_features=local)
    hook.remove()
    assert [len(x) for x in updates] == [2] * 4 + [1] * 3
    for i, logits in enumerate(updates):
        torch.testing.assert_close(logits[:, 0], result[-len(logits):, i], rtol=1e-5, atol=1e-5)


def test_branch_training_keeps_base_decoder_frozen():
    head = decoder(True, True, True).requires_grad_(False)
    labels, indices, edges, points, _ = sample()
    data = [(torch.randn(4, 32), torch.randn(8, 8, 8), labels, (labels, indices, edges, points))]
    *values, batch = batch_states(head, data, True)
    assert batch.tolist() == [0] * 4
    module = BranchDecoder(10, 16, 96, 11)
    loss, stats = objective(module, [v.float() if v.is_floating_point() else v for v in values], .4)
    assert stats[1] == 4
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters())
    assert all(p.grad is None for p in head.parameters())
    with pytest.raises(ValueError, match='calibrated'):
        BondNeighborhood(head.tokenizer, 8, 16, branch=True)


def test_calibration_counts_errors_per_image_and_omits_missing_indices():
    gain = torch.tensor([.85, .3, .85, .1])
    logits = torch.tensor([[0., 2.], [0., 3.], [2., 0.], [3., 0.]])
    action = torch.tensor([0, 1, 1, 0])
    index = torch.tensor([3, 0, 3, 2])
    errors = image_errors(gain, logits, action, index)
    torch.testing.assert_close(errors, torch.tensor([[.3, 0.], [.1, 0.], [.85, 2.]]))
    response = calibrate(errors, 4.)
    values = response(torch.tensor([.1, .85]))
    assert values[0] < values[1]
