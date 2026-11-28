import pytest
import torch

from molsight_multitask.edges import apply_reviewed_directions, chemical_edge_sums


def test_reviewed_direction_loss_adds_conditional_supervision():
    topology = torch.tensor([[[-100, 1], [1, -100]]])
    reviewed = topology.clone()
    apply_reviewed_directions(reviewed[0], [(0, 1, 5)])
    assert reviewed[0].tolist() == [[-100, 5], [6, -100]]

    logits = torch.randn(1, 2, 2, 7, requires_grad=True)
    plain = chemical_edge_sums(logits, topology)["loss_sum"]
    exact = chemical_edge_sums(logits, reviewed)["loss_sum"]
    conditional = torch.stack([logits[0, 0, 1, [1, 5, 6]], logits[0, 1, 0, [1, 5, 6]]])
    expected = torch.nn.functional.cross_entropy(conditional, torch.tensor([1, 2]))
    torch.testing.assert_close(exact - plain, expected)
    (exact - plain).backward()
    assert logits.grad[0, 0, 1, 5] < 0 and logits.grad[0, 1, 0, 6] < 0


def test_review_requires_existing_single_bond_and_unique_annotation():
    targets = torch.tensor([[-100, 1, 2], [1, -100, 0], [2, 0, -100]])
    with pytest.raises(ValueError, match="distinct single bond"):
        apply_reviewed_directions(targets.clone(), [(0, 2, 5)])
    with pytest.raises(ValueError, match="distinct single bond"):
        apply_reviewed_directions(targets.clone(), [(0, 1, 5), (1, 0, 6)])
