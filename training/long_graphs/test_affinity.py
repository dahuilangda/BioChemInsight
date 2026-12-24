import pytest
import torch

from training.long_graphs.affinity import affinity_loss, segment_targets, span_segments, symbol_targets
from training.long_graphs.affinity_decode import endpoint_loss
from utils.MolNexTR.bond_affinity import BondAffinity


def test_span_segments_follow_bonds_and_scale():
    points = torch.tensor([[0., 0.], [1., 0.], [1., 1.], [6., 1.]])
    edges = torch.tensor([[0, 1, 0, 0], [1, 0, 2, 0], [0, 2, 0, 1], [0, 0, 1, 0]])
    for scale in (1., .1):
        xy = points * scale
        torch.testing.assert_close(span_segments(xy, edges), xy[None, 2:])
    assert span_segments(points, torch.zeros_like(edges)).shape == (0, 2, 2)


def test_vertical_link_supervises_both_directions_without_padding():
    grid = torch.cartesian_prod(torch.arange(3.), torch.arange(5.))[None]
    line = torch.tensor([[[[1., 0.], [1., 4.]], [[0., 0.], [0., 0.]]]])
    mask = torch.tensor([[True, False]])
    indices, active, heat, trace = segment_targets(grid, line, mask)
    assert indices[active].tolist() == [5, 9]
    assert heat[0].eq(1).nonzero().flatten().tolist() == [5, 9]
    assert trace[0].eq(1).nonzero().flatten().tolist() == list(range(5, 10))
    reverse, _, flipped, support = segment_targets(grid, line.flip(2), mask)
    assert reverse[active].tolist() == [9, 5]
    torch.testing.assert_close((flipped, support), (heat, trace))


@pytest.mark.parametrize('present', [True, False])
def test_affinity_gradients_with_and_without_long_bonds(present):
    module = BondAffinity(8, 9, 11)
    local = torch.randn(2, 8, 8, 8)
    segments = torch.tensor([[[[.1, .2], [.9, .8]]], [[[0., 0.], [0., 0.]]]])
    valid = torch.tensor([[present], [False]])
    loss = affinity_loss(module, local, segments, valid)
    loss.backward()
    assert torch.isfinite(loss)
    for param in module.parameters():
        if param is not module.gain:
            assert param.grad is not None and torch.isfinite(param.grad).all()


@pytest.mark.parametrize('symbols,steps', [(False, [1, 2, 4, 5]), (True, [3, 6])])
def test_endpoint_loss_selects_the_required_steps(symbols, steps):
    logits = torch.randn(1, 7, 42, requires_grad=True)
    labels = torch.tensor([[1, 5, 13, 31, 6, 14, 32, 2]])
    indices = torch.tensor([[3, 6, 0]])
    edges = torch.tensor([[[0, 1, 0], [1, 0, 0], [0, 0, 0]]])
    endpoint_loss(logits, labels, indices, edges, 1., symbols=symbols).backward()
    assert logits.grad.abs().sum(-1).nonzero()[:, 1].tolist() == steps


def test_symbol_targets_skip_branch_tokens_and_keep_bracket_starts():
    labels = torch.tensor([1, 5, 10, 41, 4, 7, 6, 8, 25, 26, 2])
    indices = torch.tensor([3, 9])
    atom = torch.zeros(42, dtype=torch.bool)
    atom[[5, 6, 7]] = True
    target = symbol_targets(labels, indices, atom, 10, 16, 16)
    torch.testing.assert_close(target, torch.tensor([[-1., 1., 5.], [1., -1., 7.]]))
    for missing in ([5], [6, 7]):
        incomplete = atom.clone()
        incomplete[missing] = False
        with pytest.raises(ValueError, match='Missing atom label'):
            symbol_targets(labels, indices, incomplete, 10, 16, 16)


def test_no_evidence_is_applied_to_a_visited_destination():
    module = BondAffinity(8, 2, 2, 4)
    logits = torch.randn(1, 1, 8)
    tokens = torch.tensor([[1, 4, 6, 1, 5, 7]])
    cells = torch.tensor([[0, 0, 0, 0, 0, 3]])
    valid = torch.tensor([[False, False, True, False, False, True]])
    weights = torch.tensor([[[0., 0., 0., 0., 0., 1.]]])
    key = torch.tensor([[[5., 0., 0., 0.]]])
    values = torch.ones(1, 4, 64)
    anchors = torch.ones(1, 4, 2)
    scale = torch.ones(1, 1, 1)
    with torch.no_grad():
        module.symbols.readout.weight.fill_(1)
        module.symbols.readout.bias.zero_()
        result = module(logits, tokens, cells, valid, weights, scale, 4, anchors, key, values)
        torch.testing.assert_close(result, logits)
        valid[0, 2] = False
        result = module(logits, tokens, cells, valid, weights, scale, 4, anchors, key, values)
        assert (result[..., :4] > logits[..., :4]).all()
        torch.testing.assert_close(result[..., 4:], logits[..., 4:])
