import math

import pytest
import torch

from molsight_multitask.edges import apply_reviewed_directions, chemical_edge_sums


def test_reviewed_plain_single_supervises_the_plain_drawing_class():
    targets = torch.tensor([[-100, 1], [1, -100]])
    logits = torch.zeros(1, 2, 2, 7, requires_grad=True)
    reviewed = apply_reviewed_directions(targets.clone(), (), ordinary_singles=[(0, 1)])
    chemical = chemical_edge_sums(logits, targets[None])["loss_sum"]
    drawing = chemical_edge_sums(logits, reviewed[None])["loss_sum"]

    assert float((drawing - chemical).detach()) == pytest.approx(math.log(3))
    (drawing - chemical).backward()
    assert logits.grad[0, 0, 1, 1] < 0
    assert logits.grad[0, 0, 1, 5] > 0
    assert logits.grad[0, 0, 1, 6] > 0


def test_plain_and_wedge_annotations_cannot_share_a_bond():
    targets = torch.tensor([[-100, 1], [1, -100]])
    with pytest.raises(ValueError, match="distinct single bond"):
        apply_reviewed_directions(targets, [(0, 1, 5)], ordinary_singles=[(1, 0)])
