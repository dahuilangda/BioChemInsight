import math
import random
from types import SimpleNamespace

import pytest
import torch

from training.long_graphs.bonds import pair_loss
from training.long_graphs.cached import batch_groups, batches, check_encoder
from training.long_graphs.train import configure_length
from utils.MolNexTR.components import decode_limits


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


@pytest.mark.parametrize('prefix', ['', 'module.'])
def test_feature_cache_rejects_modified_encoder(tmp_path, prefix):
    path = tmp_path / 'model.pt'
    encoder = torch.nn.Linear(3, 4)
    torch.save({'encoder': {prefix + k: v for k, v in encoder.state_dict().items()}}, path)
    check_encoder(encoder, path)
    with torch.no_grad():
        encoder.bias[0] += 1
    with pytest.raises(ValueError, match='encoder'):
        check_encoder(encoder, path)


def test_training_and_inference_share_graph_limits():
    model = SimpleNamespace(_args=SimpleNamespace())
    assert configure_length(model, None) == (960, 240)
    assert configure_length(model, 1728) == (1728, 512)
    assert decode_limits(model._args) == (1728, 512)
    assert decode_limits(model._args, 'nodes') == (384, 240)
    with pytest.raises(ValueError):
        configure_length(model, 0)


def test_long_sequences_share_attention_budget_without_truncation():
    samples = [(i, None, range(length), range(200)) for i, length in
               enumerate([960] * 24 + [1200] * 9 + [1728] * 7)]
    groups = batch_groups(samples, 12, 1728, 512)
    epoch = batches(groups, random.Random(3))
    assert epoch == batches(groups, random.Random(3))
    assert sorted(row[0] for batch in epoch for row in batch) == list(range(len(samples)))
    for batch in epoch:
        assert len(batch) * max(len(row[2]) for row in batch) ** 2 <= 12 * 960 ** 2
    with pytest.raises(ValueError, match='1200 tokens'):
        batch_groups(samples, 12, 960, 240)
    with pytest.raises(ValueError, match='200 atoms'):
        batch_groups(samples, 12, 1728, 180)
