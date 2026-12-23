import math

import pytest
import torch

from training.long_graphs.bonds import pair_loss
from training.long_graphs.cached import check_encoder


def test_directed_wedges_and_nonedges_use_inference_probabilities():
    edges = torch.tensor([[0, 5, 0], [6, 0, 1], [0, 1, 0]])
    scores = torch.randn(1, 7, 3, 3, dtype=torch.double, requires_grad=True)
    loss = pair_loss(scores, [edges])
    p = scores.softmax(1)[0]
    expected = -sum(((p[a, i, j] + p[b, j, i]) / 2).log()
                    for i, j, a, b in [(0, 1, 5, 6), (0, 2, 0, 0), (1, 2, 1, 1)]) / 2
    assert loss.item() == pytest.approx(expected.item())
    loss.backward()
    assert not scores.grad[0].diagonal(dim1=1, dim2=2).any()
    assert scores.grad[0, 0, 0, 2] < 0
    assert scores.grad[0, 5, 0, 1] < 0
    assert scores.grad[0, 6, 1, 0] < 0


def test_padding_does_not_contribute_to_pair_loss():
    scores = torch.zeros(2, 7, 3, 3, requires_grad=True)
    loss = pair_loss(scores, [torch.tensor([[0, 2], [2, 0]]), torch.zeros(1, 1, dtype=torch.long)])
    assert loss.item() == pytest.approx(math.log(7))
    loss.backward()
    assert not scores.grad[1].any()
    assert not scores.grad[0, :, 2].any()
    assert not scores.grad[0, :, :, 2].any()


def test_feature_cache_rejects_modified_encoder(tmp_path):
    path = tmp_path / 'model.pt'
    encoder = torch.nn.Linear(3, 4)
    torch.save({'encoder': encoder.state_dict()}, path)
    check_encoder(encoder, path)
    with torch.no_grad():
        encoder.bias[0] += 1
    with pytest.raises(ValueError, match='encoder'):
        check_encoder(encoder, path)
