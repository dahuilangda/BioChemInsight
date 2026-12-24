from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from training.long_graphs import affinity, density, pointer, transition
from training.long_graphs.test_history import Tokenizer
from utils.MolNexTR.atom_transition import AtomTransition, coverage_features, displacement_bias
from utils.MolNexTR.components import TransformerDecoderAR


def test_coverage_tracks_completed_atoms_past_the_estimate():
    valid = torch.tensor([[False, True, False, True], [False, False, True, False]])
    total = torch.tensor([1., 2.]).view(-1, 1, 1)
    progress = coverage_features(valid, total, 4)
    count = torch.tensor([[0., 1., 1., 2.], [0., 0., 1., 1.]])
    torch.testing.assert_close(progress[..., 0].exp(), (count + 1) / (total[..., 0] + 1))
    torch.testing.assert_close(progress[..., 1].sinh(), total[..., 0] - count)
    for i in range(4):
        torch.testing.assert_close(coverage_features(valid[:, :i + 1], total, 1), progress[:, i:i + 1])


def test_transition_targets_follow_branches_and_ring_closures():
    labels = torch.tensor([[1, 5, 12, 29, 5, 11, 30, 6, 7, 13, 31, 5, 14, 27, 2, 0]])
    indices = torch.tensor([[3, 6, 10, 13, 0]])
    edges = torch.zeros(1, 5, 5, dtype=torch.long)
    for i, j in [(0, 1), (0, 2), (0, 3), (2, 3)]:
        edges[0, i, j] = edges[0, j, i] = 1
    parents, cells = transition.targets(Tokenizer(), labels, indices, edges)
    assert parents.tolist() == [[0, 0, -100, 3, 3, -100, 3, 3, 3, -100, 10, 10, -100, -100, -100, -100]]
    assert cells.tolist() == [[35, 35, -100, 20, 20, -100, 53, 53, 53, -100, 65, 65, -100, -100, -100, -100]]


@torch.no_grad()
def test_sparse_attenuation_bounds_saturated_atom_and_bond_updates():
    module = AtomTransition(Tokenizer(), 16, 8, adaptive=True, coverage=True)
    module.strength.weight.zero_()
    module.strength.bias.fill_(100.)
    module.output[-1].bias.fill_(1.)
    logits = torch.zeros(3, 1, len(Tokenizer()))
    hidden = torch.zeros(3, 1, 16)
    tokens = torch.ones(3, 1, dtype=torch.long)
    image = torch.zeros(3, module.channels, 16 * 16)
    prior = torch.zeros(3, 1, 16, 16)
    scale = torch.full((3, 1, 1), 1e-8)
    limit = torch.tensor([0., .25, 1.]).view(3, 1, 1)
    symbols, bonds, _, _ = module(logits, hidden, tokens, image, prior, scale, scale, limit)
    torch.testing.assert_close(symbols[..., :10], limit.expand(-1, -1, 10))
    torch.testing.assert_close(bonds, limit.expand_as(hidden))


def test_displacement_uses_the_whole_parent_distribution():
    anchors = torch.tensor([[0, 1, 3]])
    weights = torch.tensor([[[0., .75, .25], [0., 0., 0.]]], requires_grad=True)
    logits = torch.arange(14.).square().view(1, 2, 7).requires_grad_()
    bias = displacement_bias(logits, anchors, weights)
    expected = logits[0, 0, 2:6] * .75 + logits[0, 0, :4] * .25
    torch.testing.assert_close(bias[0, 0], expected)
    torch.testing.assert_close(bias[0, 1], torch.zeros(4))
    bias.sum().backward()
    assert weights.grad.abs().sum() and logits.grad.abs().sum()


def test_forecast_uses_emitted_parent_and_directed_bond():
    indices = torch.tensor([[3, 6, 9, 0]])
    labels = torch.tensor([[1, 5, 10, 41, 5, 16, 31, 6, 25, 26, 2]])
    inputs = labels.clone()
    inputs[0, 2] += 1
    edges = torch.zeros(1, 4, 4, dtype=torch.long)
    edges[0, 0, 1] = edges[0, 1, 0] = 4
    edges[0, 0, 2], edges[0, 2, 0] = 5, 6
    kind, x, y = transition.forecast_targets(Tokenizer(), labels, inputs, indices, edges)
    assert kind.tolist() == [[0, 4, 5, -100]]
    assert x.tolist() == [[-100, 20, 29, -100]]
    assert y.tolist() == [[-100, 5, 0, -100]]


def test_forecast_loss_without_bonds_only_scores_valid_roots():
    labels = torch.tensor([[1, 5, 10, 41, 2]])
    indices = torch.tensor([[3, 0]])
    edges = torch.zeros(1, 2, 2, dtype=torch.long)
    truth = transition.forecast_targets(Tokenizer(), labels, labels, indices, edges)
    prediction = tuple(torch.randn(1, 5, k, requires_grad=True) for k in (7, 31, 31))
    loss = transition.forecast_loss(prediction, truth, indices)
    torch.testing.assert_close(loss, -prediction[0][0, 1].log_softmax(-1)[0])
    loss.backward()
    assert all(p.grad.count_nonzero() == 0 for p in prediction[1:])


@pytest.mark.parametrize('adaptive,coverage,bounded,forecast,endpoint', [
    (False, False, False, False, False), (True, False, False, False, False), (True, True, False, False, False),
    (True, True, True, False, False), (True, True, True, True, False), (True, True, True, False, 'coordinates'),
    (True, True, True, False, 'symbols'),
])
def test_transition_training_and_incremental_decode_agree(adaptive, coverage, bounded, forecast, endpoint):
    torch.manual_seed(87)
    args = SimpleNamespace(
        encoder_dim=32, dec_hidden_size=16, enc_pos_emb=False, coord_bins=16,
        dec_num_layers=2, dec_attn_heads=2, hidden_dropout=0., attn_dropout=0.,
        max_relative_positions=0, batch_invariant_embedding=True,
    )
    head = TransformerDecoderAR(args, Tokenizer()).eval()
    decoder = torch.nn.ModuleDict({'chartok_coords': head})
    model = SimpleNamespace(_args=args, decoder=SimpleNamespace(decoder=decoder), device='cpu')
    features = torch.randn(2, 4, 32)
    local = torch.randn(2, 8, 8, 8)
    labels = torch.tensor([[1, 5, 12, 29, 2, 0, 0, 0], [1, 5, 13, 31, 6, 14, 32, 2]])
    indices = torch.tensor([[3, 0], [3, 6]])
    edges = torch.tensor([[[0, 0], [0, 0]], [[0, 1], [1, 0]]])
    with pytest.raises(ValueError, match='atom pointer'):
        transition.attach(model)
    density.attach(model)
    pointer.attach(model)
    base = head(features, labels, None, local_features=local)
    if bounded:
        with pytest.raises(ValueError, match='sparse decay'):
            transition.attach(model, bounded=True)
        args.sparse_decay = head.density.decay = 1.
    module = transition.attach(model, adaptive=adaptive, coverage=coverage and not bounded,
                               bounded=bounded, forecast=forecast)
    assert args.bounded_transition == bounded and args.transition_coverage == coverage
    assert set(module.parameters()) == {p for p in decoder.parameters() if p.requires_grad}
    initial = head(features, labels, None, local_features=local)
    torch.testing.assert_close(initial, base, atol=0, rtol=0)
    with torch.no_grad():
        module.output[-1].weight.normal_(std=.1)
        if coverage:
            module.coordinates.weight.normal_(std=.1)
    if endpoint:
        affinity.attach(model)
        if endpoint == 'symbols':
            affinity.attach_symbols(model)
    restored = TransformerDecoderAR(args, Tokenizer()).eval()
    restored.load_state_dict(head.state_dict())
    logits, _, hidden, parents, cells = restored(features, labels, None, local_features=local, return_transition=True)
    torch.testing.assert_close((logits, hidden), head(features, labels, None, local_features=local)[::2])
    if coverage:
        assert not torch.equal(logits[..., 10:], base[0][..., 10:])
        for sl in (slice(10, 26), slice(26, 42)):
            torch.testing.assert_close(logits[..., sl].logsumexp(-1), base[0][..., sl].logsumexp(-1))
    else:
        torch.testing.assert_close(logits[..., 10:], base[0][..., 10:])
    assert not torch.equal(logits[..., :10], base[0][..., :10])
    assert not torch.equal(hidden, base[2])
    assert parents[1, 4].isfinite().nonzero().flatten().tolist() == [0, 3]
    parent, cell = transition.targets(Tokenizer(), labels, indices, edges)
    loss = F.cross_entropy(parents.transpose(1, 2), parent) + F.cross_entropy(cells.transpose(1, 2), cell)
    if forecast:
        *normal, prediction = restored(features, labels, None, local_features=local, return_forecast=True)
        torch.testing.assert_close((normal[0], *normal[2:]), (logits, hidden, parents, cells))
        truth = transition.forecast_targets(Tokenizer(), labels, labels, indices, edges)
        loss = loss + transition.forecast_loss(prediction, truth, indices)
    (loss + logits.square().mean() + hidden.square().mean()).backward()
    for param in restored.transition.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    steps = []
    hook = restored.transition.register_forward_hook(lambda _, args, result: steps.append(result))
    restored.decode(features, beam_size=1, n_best=1, labels=labels, max_length=7, local_features=local)
    hook.remove()
    assert [len(s[0]) for s in steps] == [2] * 4 + [1] * 3
    for i, expected in enumerate((logits, hidden, parents, cells)):
        for step, result in enumerate(steps):
            observed = result[i][:, 0]
            target = expected[-len(observed):, step, :observed.size(-1)]
            torch.testing.assert_close(observed, target, atol=1e-5, rtol=1e-5)
