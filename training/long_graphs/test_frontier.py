from types import SimpleNamespace

import pytest
import torch

from training.long_graphs import span_metrics
from training.long_graphs.bonds import pair_nll
from training.long_graphs.frontier import coordinate_support, frontier_loss, remaining_neighbors, span_weights
from training.long_graphs.span_metrics import decoded_score, score, validate_series


def test_returns_to_branch_parent_and_excludes_seen_ring_neighbors():
    edges = torch.tensor([[
        [0, 1, 0, 1, 1, 0],
        [1, 0, 1, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 1, 0],
        [1, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ]])
    neighbors = remaining_neighbors(edges)[0]
    assert [row.nonzero().flatten().tolist() for row in neighbors] == [
        [], [1, 3, 4], [2], [3, 4], [4], [],
    ]


def example():
    tokenizer = SimpleNamespace(offset=5, maxx=8, maxy=8, sep_xy=True)
    labels = torch.tensor([[1, 3, 8, 16, 3, 8, 17, 3, 11, 19, 2, 0]])
    positions = torch.tensor([[3, 6, 9, 0]])
    edges = torch.tensor([[[0, 5, 1, 0], [6, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]])
    return tokenizer, labels, positions, edges


def test_coordinate_support_respects_sampled_column_and_occupied_cells():
    tokenizer, labels, positions, edges = example()
    columns, rows, active = coordinate_support(tokenizer, labels, labels, positions, edges)
    assert active.tolist() == [[False, True, True, False]]
    assert columns[0, 1].nonzero().flatten().tolist() == [2, 3, 4, 5, 6, 7]
    assert rows[0, 1].nonzero().flatten().tolist() == [4, 5]
    assert columns[0, 2].nonzero().flatten().tolist() == [5, 6, 7]
    inputs = labels.clone()
    inputs[0, 5] += 1
    _, moved, _ = coordinate_support(tokenizer, labels, inputs, positions, edges)
    assert moved[0, 1].nonzero().flatten().tolist() == [3, 4, 5]
    labels[0, 6] = labels[0, 3]
    _, shared, _ = coordinate_support(tokenizer, labels, labels, positions, edges)
    assert shared[0, 1, 3]


def test_frontier_gradients_skip_roots_symbols_and_padding():
    tokenizer, labels, positions, edges = example()
    logits = torch.zeros(1, 11, 21, requires_grad=True)
    loss = frontier_loss(logits, tokenizer, labels, labels, positions, edges)
    loss.backward()
    grad = logits.grad[0]
    assert torch.isfinite(grad).all()
    assert grad.any(-1).nonzero().flatten().tolist() == [4, 5, 7, 8]
    assert grad[4, 8] < 0 and grad[4, 11] < 0
    assert grad[5, 16] > 0 and grad[5, 17] < 0
    assert grad[7, 8] > 0 and grad[7, 11] < 0
    assert not grad[:, :5].any()
    loss = frontier_loss(logits, tokenizer, labels, labels, positions, torch.zeros_like(edges))
    assert loss.item() == 0


def test_span_weights_follow_bonds_and_the_later_endpoint():
    tokenizer, labels, positions, edges = example()
    weights = span_weights(labels, positions, edges, 1.)
    expected = torch.ones_like(weights)
    expected[0, 0, 2] = expected[0, 2, 0] = 36 / 19
    torch.testing.assert_close(weights, expected)
    torch.testing.assert_close(span_weights(labels * 2, positions, edges, 1.), expected)
    torch.testing.assert_close(span_weights(labels, positions, edges * 0, 1.), torch.ones_like(weights))
    logits = torch.zeros(1, 11, 21, requires_grad=True)
    base = frontier_loss(logits, tokenizer, labels, labels, positions, edges)
    weighted = frontier_loss(logits, tokenizer, labels, labels, positions, edges, weights)
    original, = torch.autograd.grad(base, logits)
    updated, = torch.autograd.grad(weighted, logits)
    assert updated[0, 7, 11] < original[0, 7, 11] < 0
    assert original[0, 4, 8] < updated[0, 4, 8] < 0
    assert not updated[0, :4].any()


def test_span_weights_preserve_bond_directions_and_exclude_padding():
    _, labels, positions, edges = example()
    weights = span_weights(labels, positions, edges, 1.)
    valid = positions.ne(0)
    pairs = (valid[:, :, None] & valid[:, None, :]).triu(1)
    scores = torch.zeros(1, 7, 4, 4, requires_grad=True)
    loss = pair_nll(scores, edges, pairs, weights)
    loss.backward()
    gradient = scores.grad[0]
    torch.testing.assert_close(gradient[5, 0, 1], gradient[6, 1, 0])
    torch.testing.assert_close(gradient[1, 0, 2], gradient[5, 0, 1] * weights[0, 0, 2])
    assert gradient[0, 1, 2] < 0
    assert not gradient[:, 3].any() and not gradient[:, :, 3].any()


def test_span_scores_separate_coordinate_and_bond_errors():
    tokenizer, labels, indices, truth = example()
    row = dict(a=0, b=2)
    target = labels[0], indices[0, :3], truth[0, :3, :3]
    tokens = labels[0, 1:].clone()
    edges = target[-1].clone()
    result = score(row, target, tokens, edges, tokenizer)
    assert result['local_coord'] == result['correct'] == result['full'] == 1
    tokens[7] -= 2
    result = score(row, target, tokens, edges, tokenizer)
    assert not result['local_coord'] and result['full']
    tokens[7] += 1
    edges[0, 2] = edges[2, 0] = 2
    result = score(row, target, tokens, edges, tokenizer)
    assert result['local_coord'] and result['connected'] and not result['correct']
    assert not result['full'] and result['matched'] == 1 and result['bonds'] == 2
    with pytest.raises(ValueError, match='bonded'):
        score(dict(a=1, b=2), target, tokens, edges, tokenizer)


def test_decoded_span_uses_element_position_and_bond_direction():
    target = dict(coords=[[0., 0.], [.5, .5], [1., 1.]], symbols=['C', 'N', 'O'])
    truth = torch.tensor([[0, 1, 5], [1, 0, 0], [6, 0, 0]])
    prediction = dict(chartok_coords=dict(coords=[[1., 1.], [0., 0.]], symbols=['O', 'C']),
                      edges=[[0, 6], [5, 0]])
    row = dict(a='0', b='2')
    assert decoded_score(row, target, truth, prediction, 64) == dict(n=1, aligned=1, connected=1, correct=1)
    prediction['edges'] = [[0, 5], [6, 0]]
    assert decoded_score(row, target, truth, prediction, 64) == dict(n=1, aligned=1, connected=1, correct=0)
    prediction['chartok_coords']['symbols'][0] = 'N'
    assert decoded_score(row, target, truth, prediction, 64) == dict(n=1, aligned=0, connected=0, correct=0)
    empty = dict(chartok_coords=dict(coords=[], symbols=[]), edges=[])
    assert decoded_score(row, target, truth, empty, 64) == dict(n=1, aligned=0, connected=0, correct=0)


def test_decoded_span_keeps_rejections_in_denominator(monkeypatch):
    monkeypatch.setattr(span_metrics, 'read_image', lambda row: None)
    result = dict(predicted_smiles='', quality_issues=['molnextr_decode_atom_limit_exceeded:321'])
    tokenizer = SimpleNamespace(sequence_to_smiles=lambda labels: dict(coords=[[0., 0.], [1., 1.]]))
    model = SimpleNamespace(tokenizer={'chartok_coords': tokenizer},
                            predict_images=lambda images, return_graph: [result])
    rows = [dict(SMILES='CC', a=0, b=1)]
    targets = [(torch.tensor([1]), [0, 1], torch.tensor([[0, 1], [1, 0]]))]
    stats, = span_metrics.decode(model, rows, targets)
    assert stats['n'] == stats['rejected'] == 1
    assert stats['rejection/molnextr_decode_atom_limit_exceeded'] == 1
    assert stats['exact'] == stats['aligned'] == stats['correct'] == 0
    result.clear()
    with pytest.raises(ValueError, match='Missing decoded graph'):
        list(span_metrics.decode(model, rows, targets))


def test_endpoint_uses_predicted_x_and_never_reads_target_coordinates():
    tokenizer, labels, indices, truth = example()
    tokenizer.continuous_coords = False
    tokenizer.output_constraint = True
    tokenizer.sep_id = 21
    tokenizer.get_output_mask = lambda t: [i < 13 for i in range(22)] if t == 9 else [False] * 22
    inputs = []

    def head(memory, context, lengths, local_features):
        inputs.append(context.clone())
        scores = torch.zeros(*context.shape, 22)
        scores[:, :, 21] = 3
        scores[:, :, 9] = 2
        scores[:, :, 18] = 1
        return scores, None, None

    head.tokenizer = tokenizer
    model = SimpleNamespace(
        device='cpu', decoder=SimpleNamespace(decoder={'chartok_coords': head}),
        encoder=lambda images: (images, [None, images]), _args=SimpleNamespace(batch_invariant_embedding=True),
    )
    rows = [dict(a=1, b=0), dict(a=0, b=2)]
    target = labels[0], indices[0, :3], truth[0, :3, :3]
    first, second = span_metrics.locate(model, rows, [torch.zeros(1)] * 2, [target] * 2)
    assert first['endpoint_near'] and not second['endpoint_near']
    for index, start in enumerate((5, 8)):
        torch.testing.assert_close(inputs[0][index, :start], labels[0, :start])
        assert not inputs[0][index, start:].any()
        assert inputs[1][index, start] == 9
        assert not inputs[1][index, start + 1:].any()


def test_next_atom_requires_branch_and_label_before_coordinates():
    tokenizer = SimpleNamespace(offset=5, maxx=8, maxy=8, sep_xy=True, continuous_coords=False,
                                output_constraint=False)
    inputs = []
    emissions = torch.tensor([[3, 8, 17, 0], [4, 3, 8, 17], [4, 2, 8, 17], [4, 3, 8, 20]])

    def head(memory, context, lengths, local_features):
        step = len(inputs)
        inputs.append(context.clone())
        scores = torch.zeros(*context.shape, 21)
        scores[torch.arange(4), 3 + step, emissions[:, step]] = 1
        return scores, None, None

    head.tokenizer = tokenizer
    model = SimpleNamespace(
        device='cpu', decoder=SimpleNamespace(decoder={'chartok_coords': head}),
        encoder=lambda images: (images, [None, images]), _args=SimpleNamespace(batch_invariant_embedding=True),
    )
    bond = torch.tensor([[0, 1], [1, 0]])
    plain = torch.tensor([1, 3, 8, 16, 3, 8, 17, 2]), torch.tensor([3, 6]), bond
    branch = torch.tensor([1, 3, 8, 16, 4, 3, 8, 17, 2]), torch.tensor([3, 7]), bond
    targets = [plain, branch, branch, branch]
    scores = list(span_metrics.locate(model, [dict(a=0, b=1)] * 4, [torch.zeros(1)] * 4, targets,
                                      predict_label=True))
    assert [s['label_exact'] for s in scores] == [1, 1, 0, 1]
    assert [s['endpoint_near'] for s in scores] == [1, 1, 0, 0]
    for step, context in enumerate(inputs):
        assert not context[:, 4 + step:].any()
        torch.testing.assert_close(context[:, 4:4 + step], emissions[:, :step])


def test_span_metrics_require_complete_matched_groups():
    row = dict(source='s1', split='dev', SMILES='CCC', a=0, b=1, factor=1.)
    pair = [row, dict(row, factor=2.)]
    validate_series(pair)
    with pytest.raises(ValueError, match='duplicate'):
        validate_series([*pair, row])
    with pytest.raises(ValueError, match='matched'):
        validate_series([*pair, dict(row, source='s2')])
    with pytest.raises(ValueError, match='endpoints'):
        validate_series([row, dict(row, factor=2., a=2)])
