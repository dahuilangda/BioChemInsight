from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from sparse_causal_loss import sparse_causal_loss


class Model(torch.nn.Linear):
    def forward(self, hidden, logits_to_keep):
        self.projected_positions = logits_to_keep.tolist()
        return SimpleNamespace(logits=super().forward(hidden[:, logits_to_keep, :]))


@pytest.mark.parametrize("denominator", [None, 9, torch.tensor(9)])
def test_sparse_projection_matches_dense_loss_and_gradients(denominator):
    torch.manual_seed(74)
    model = Model(5, 11, bias=False)
    hidden = torch.randn(2, 6, 5, requires_grad=True)
    labels = torch.tensor([[-100, -100, -100, 5, 8, -100], [-100, 3, -100, -100, 2, 5]])
    parameters = hidden, model.weight
    logits = F.linear(hidden[:, :-1], model.weight).flatten(0, 1)
    reduction = "mean" if denominator is None else "sum"
    expected = F.cross_entropy(logits, labels[:, 1:].flatten(), reduction=reduction)
    if denominator is not None:
        expected = expected / denominator
    loss = sparse_causal_loss(
        model, {"hidden": hidden, "labels": labels}, num_items_in_batch=denominator
    )
    assert model.projected_positions == [0, 2, 3, 4]
    torch.testing.assert_close(loss, expected)
    for actual, wanted in zip(
        torch.autograd.grad(loss, parameters),
        torch.autograd.grad(expected, parameters),
        strict=True,
    ):
        torch.testing.assert_close(actual, wanted)


@pytest.mark.parametrize("denominator", [None, 0, 9])
def test_fully_masked_batch_has_zero_loss_and_gradients(denominator):
    model = Model(5, 11, bias=False)
    hidden = torch.randn(2, 6, 5, requires_grad=True)
    labels = torch.full((2, 6), -100, dtype=torch.long)
    labels[:, 0] = 3
    loss = sparse_causal_loss(
        model, {"hidden": hidden, "labels": labels}, num_items_in_batch=denominator
    )
    assert model.projected_positions == []
    assert loss.item() == 0
    for gradient in torch.autograd.grad(loss, (hidden, model.weight)):
        assert not gradient.any()
