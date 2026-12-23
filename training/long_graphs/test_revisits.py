import json
import math

import pytest
import torch

from training.long_graphs.revisits import load_prefixes, pair_penalty, repeated_points
from training.long_graphs.train import digest
from utils.MolNexTR.tokenization import NodeTokenizer


@pytest.fixture
def tokenizer():
    vocab = NodeTokenizer(input_size=4, sep_xy=True)
    vocab.fit_atom_symbols(['C'])
    return vocab


def test_repeated_points_require_both_axes(tokenizer):
    tokens = [1, 5, 6, 11, 5, 7, 11, 5, 6, 12, 5, 6, 11, 5, 6, 11, 2]
    assert repeated_points(tokens, tokenizer) == [12, 15]
    assert not repeated_points([1, 5, 6, 14, 5, 6, 14, 2, 0], tokenizer)


@pytest.mark.parametrize('margin', [0., 1000.])
def test_penalty_uses_causal_joint_probability(tokenizer, margin):
    labels = torch.tensor([[1, 5, 6, 11, 5, 6, 11, 0, 0, 0], [1, 5, 7, 10, 5, 8, 12, 5, 7, 10]])
    logits = torch.zeros(2, 9, len(tokenizer))
    logits[0, 4, 6] = logits[0, 5, 11] = margin
    logits[1, 7, 7] = logits[1, 8, 10] = margin
    loss = pair_penalty(logits.requires_grad_(), labels, torch.tensor([6, 9]), tokenizer)
    if not margin:
        assert loss.item() == pytest.approx(-math.log(15 / 16))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert logits.grad.gt(0).nonzero().tolist() == [[0, 4, 6], [0, 5, 11], [1, 7, 7], [1, 8, 10]]
    assert not logits.grad[0, 4, 10:].any() and not logits.grad[1, 8, :10].any()


def test_first_repeat_requires_bound_features_and_distinct_targets(tmp_path, tokenizer):
    path = tmp_path / 'traces.jsonl'
    tokens = [1, 5, 6, 11, 5, 6, 11, 5, 6, 11, 2]
    path.write_text(json.dumps(dict(data='train', index=0, tokens=tokens)))
    meta = dict(model='candidate', traces=digest(path), stats=dict(usable=1))
    path.with_suffix('.json').write_text(json.dumps(meta))
    target = torch.tensor([1, 5, 6, 11, 5, 7, 11, 2])
    datasets = {'train': [(1, 2, target, torch.tensor([3, 6]))]}
    prefixes, _ = load_prefixes(path, 'candidate', datasets, tokenizer, 8)
    assert prefixes[0][2].tolist() == tokens[:7]
    with pytest.raises(ValueError, match='checkpoint'):
        load_prefixes(path, 'other', datasets, tokenizer, 8)
    with pytest.raises(ValueError, match='training example'):
        load_prefixes(path, 'candidate', {}, tokenizer, 8)
    target[5] = 6
    with pytest.raises(ValueError, match='Ambiguous'):
        load_prefixes(path, 'candidate', datasets, tokenizer, 8)
    path.write_text('')
    with pytest.raises(ValueError, match='checksum'):
        load_prefixes(path, 'candidate', datasets, tokenizer, 8)
