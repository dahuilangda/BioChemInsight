from types import SimpleNamespace

import pytest
import torch

from training.long_graphs.continuation import objective, scores
from training.long_graphs.rollout import load_rollouts, rollout_targets
from training.long_graphs.train import digest
from utils.MolNexTR.atom_pointer import atom_cells
from utils.MolNexTR.bond_affinity import BondAffinity, BondContinuation


def tokenizer(size):
    return SimpleNamespace(offset=size, is_atom=lambda i: i in (1, 2, 3, 5, 7))


def chain():
    labels = torch.tensor([1, 5, 10, 22, 5, 11, 21, 6, 15, 19, 2])
    positions = torch.tensor([3, 6, 9])
    edges = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    tokenizer = SimpleNamespace(offset=10, maxx=8, maxy=8)
    return labels, positions, edges, tokenizer


def test_supervise_only_unique_unvisited_neighbors_after_divergence():
    labels, positions, edges, tokenizer = chain()
    for source, token in ((labels, 2), (torch.tensor([1, 6, 15, 19, 5, 11, 21, 2]), 0)):
        generated = source.clone()
        generated[1] = 7
        steps, start, end = rollout_targets(generated, labels, positions, edges, tokenizer)
        assert steps.tolist() == [6]
        assert start.tolist() == [1]
        assert end.tolist() == [token]
    for prefix in ([], labels.tolist(), [1, 5, 10, 22, 7, 11, 21],
                   [1, 7, 10, 22, 6, 15, 19, 5, 11, 21, 2],
                   [1, 7, 10, 22, 5, 10, 22, 5, 11, 21, 2]):
        tokens = torch.tensor(prefix, dtype=torch.long)
        assert not len(rollout_targets(tokens, labels, positions, edges, tokenizer)[0])


@pytest.mark.parametrize('ambiguity', ['overlap', 'branch', 'double'])
def test_no_continuation_label_for_ambiguous_action(ambiguity):
    labels, positions, edges, tokenizer = chain()
    generated = labels.clone()
    generated[1] = 7
    if ambiguity == 'overlap':
        labels[8:10] = labels[5:7]
    elif ambiguity == 'branch':
        labels = torch.cat((labels[:-1], torch.tensor([5, 13, 23, 2])))
        positions = torch.tensor([3, 6, 9, 12])
        edges = torch.nn.functional.pad(edges, (0, 1, 0, 1))
        edges[1, 3] = edges[3, 1] = 1
    else:
        edges[1, 2] = edges[2, 1] = 2
    assert not len(rollout_targets(generated, labels, positions, edges, tokenizer)[0])


def test_trajectory_integrity(tmp_path):
    path = tmp_path / 'example.jsonl'
    row = '{"index": 0, "tokens": [1, 5, 10, 22, 2]}\n'
    path.write_text(row)
    meta = dict(sha256=digest(path), count=1)
    assert load_rollouts(tmp_path, 'example', meta, 1, 10, 26)[0].tolist() == [1, 5, 10, 22, 2]
    path.write_text(row + row)
    with pytest.raises(ValueError, match='Changed'):
        load_rollouts(tmp_path, 'example', meta, 1, 10, 26)
    meta.update(sha256=digest(path), count=2)
    with pytest.raises(ValueError, match='index'):
        load_rollouts(tmp_path, 'example', meta, 1, 10, 26)


def test_cached_actions_start_unchanged_and_learn_only_on_open_edges():
    torch.manual_seed(4)
    layer = BondContinuation(tokenizer(8))
    states = torch.randn(3, 28)
    states[:, 16:20] = torch.tensor([[1., 0., .9, .8], [1., 1., .9, .8], [0., 0., .9, .8]])
    updated, base = scores(layer, states)
    torch.testing.assert_close(updated, base)
    objective(layer, (states, torch.tensor([2, 3, 4]), torch.ones(3)), torch.arange(3)).backward()
    torch.optim.SGD(layer.parameters(), lr=.1).step()
    updated, _ = scores(layer, states)
    torch.testing.assert_close(updated[1:], base[1:])
    assert updated[0].log_softmax(-1)[2] > base[0].log_softmax(-1)[2]


def test_continuation_is_causal_in_incremental_decode():
    torch.manual_seed(3)
    layer = BondAffinity(8, 8, 8, 10, continuation=BondContinuation(tokenizer(10)))
    with torch.no_grad():
        layer.continuation.fusion[-1].weight.normal_()
    inputs = chain()[0][None]
    cells, valid = atom_cells(inputs, 10, 8, 8)
    anchors = torch.rand(1, 64, 4)
    keys = torch.rand(1, 3, 64)
    values = torch.rand(1, 64, 64)
    logits = torch.randn(1, inputs.size(1), 26)
    scale = torch.full((1, 1, 1), .6)
    weights = torch.eye(inputs.size(1))[None]
    full = layer(logits, inputs, cells, valid, weights, scale, 10, anchors, keys, values)
    for end in range(1, inputs.size(1) + 1):
        step = slice(end - 1, end)
        result = layer(logits[:, step], inputs[:, :end], cells[:, :end], valid[:, :end],
                       weights[:, step, :end], scale, 10, anchors, keys, values)
        torch.testing.assert_close(result, full[:, step])
        if not valid[0, end - 1]:
            torch.testing.assert_close(result[..., :10], logits[:, step, :10])


def test_policy_observes_transition_bias_before_choosing_a_label():
    layer = BondAffinity(8, 2, 2, 4, continuation=BondContinuation(tokenizer(4)))
    logits = torch.zeros(1, 1, 8)
    tokens = torch.tensor([[1, 4, 6]])
    cells, valid = atom_cells(tokens, 4, 2, 2)
    weights = torch.tensor([[[0., 0., 1.]]])
    scale = torch.ones(1, 1, 1)
    anchors = torch.ones(1, 4, 2)
    keys = torch.tensor([[[0., 0., 0., 5.]]])
    values = torch.rand(1, 4, 64)
    bias = torch.randn(1, 1, 4)
    captured = []
    layer.continuation.register_forward_pre_hook(lambda module, inputs: captured.append(inputs))
    result = layer(logits, tokens, cells, valid, weights, scale, 4, anchors, keys, values, symbol_bias=bias)
    prior, evidence, state, actions = captured[0]
    torch.testing.assert_close(actions, prior + bias)
    torch.testing.assert_close(result[..., :4], actions)
    features = torch.cat((prior, evidence, state, actions), -1)
    with torch.no_grad():
        layer.continuation.fusion[-1].weight.normal_()
    learned = layer(logits, tokens, cells, valid, weights, scale, 4, anchors, keys, values, symbol_bias=bias)
    updated, _ = scores(layer.continuation, features)
    torch.testing.assert_close(learned[..., :4], updated)


def test_atom_scores_preserve_branch_probabilities():
    torch.manual_seed(17)
    layer = BondContinuation(tokenizer(8))
    with torch.no_grad():
        layer.fusion[-1].weight.normal_()
    prior, evidence, actions = torch.randn(3, 2, 7, 8)
    state = torch.rand(2, 7, 4)
    delta = layer(prior, evidence, state, actions)
    assert delta[..., layer.indices].abs().sum() > 0
    assert not delta[..., [0, 4, 6]].count_nonzero()
    updated = (actions + delta).softmax(-1)
    previous = actions.softmax(-1)
    torch.testing.assert_close(updated[..., [0, 4, 6]], previous[..., [0, 4, 6]])
    torch.testing.assert_close(updated[..., layer.indices].sum(-1), previous[..., layer.indices].sum(-1))


def test_generated_loss_ignores_competing_syntax():
    layer = BondContinuation(tokenizer(8))
    states = torch.randn(3, 28)
    targets = torch.tensor([1, 5, 7])
    batch = states, targets, torch.ones(3)
    index = torch.arange(3)
    value = objective(layer, batch, index, conditional=True)
    states[:, -2] += 30
    torch.testing.assert_close(value, objective(layer, batch, index, conditional=True))
    assert objective(layer, batch, index) > value
