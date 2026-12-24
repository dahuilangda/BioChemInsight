from types import SimpleNamespace

import pytest
import torch

from training.long_graphs.bond_coverage import objective as coverage_loss
from training.long_graphs.bond_coverage import pending_ends, trace_batch
from training.long_graphs.coordinate_gain import energy, fit_response
from training.long_graphs.neighborhood import collate, edge_targets, examples, objective
from training.long_graphs.test_history import Tokenizer
from utils.MolNexTR.bond_neighborhood import BondCoverage, BondNeighborhood, CoordinateGain
from utils.MolNexTR.components import TransformerDecoderAR


def decoder(enabled, coverage=False, calibrated=False):
    args = SimpleNamespace(
        encoder_dim=32, dec_hidden_size=16, enc_pos_emb=False, coord_bins=16, dec_num_layers=2,
        dec_attn_heads=2, hidden_dropout=0., attn_dropout=0., max_relative_positions=0,
        batch_invariant_embedding=True, long_context_start=0, atom_history=True, graph_density=True,
        atom_pointer=True, atom_transition=True, bond_neighborhood=enabled, bond_coverage=coverage,
        coordinate_gain=calibrated,
    )
    return TransformerDecoderAR(args, Tokenizer()).eval()


def test_bond_targets_use_both_endpoints_and_ignore_outside_neighbors():
    xy = torch.tensor([[[0., 1.], [1.25, 2.5], [8., 9.], [1., 2.]]])
    cells = torch.tensor([[1, 12, 89, 12]])
    edges = torch.tensor([[[0, 1, 0, 0], [1, 0, 2, 0], [0, 2, 0, 0], [0, 0, 0, 0]]])
    target = edge_targets(xy, edges, cells, 5, 10).view(4, 5, 5)
    torch.testing.assert_close(target[0, 3:, 3:], torch.tensor([[.375, .375], [.125, .125]]))
    assert target[1, 1, 1] == 1
    assert target.sum() == 2


def test_bond_scores_are_symmetric_at_image_boundaries():
    head = BondNeighborhood(SimpleNamespace(offset=3, maxx=7, maxy=9), 8, 16)
    field = torch.randn(1, 63, head.side ** 2)
    anchor = torch.arange(63)[None]
    cells, valid = head.window(anchor)
    scores = head.bonds(field, anchor, cells)
    batch, start, slot = valid.nonzero(as_tuple=True)
    end = cells[batch, start, slot]
    torch.testing.assert_close(scores[batch, start, slot], scores[batch, end, head.reverse[slot]])
    assert valid[0, 0].sum() == (head.radius + 1) ** 2
    assert (valid[0, 8] & cells[0, 8].eq(9)).sum() == 0


@pytest.mark.parametrize('coverage, calibrated', [(False, False), (True, False), (True, True)])
def test_coordinate_distribution_survives_batch_shrink_and_matches_training(coverage, calibrated):
    torch.manual_seed(914)
    head = decoder(True, coverage, calibrated)
    with torch.no_grad():
        if coverage:
            head.neighborhood.coverage.layers[-1].weight.normal_(std=.2)
        head.transition.parent_query.bias[head.transition.channels + 1] = 50.
    memory = torch.randn(2, 4, 32)
    local = torch.randn(2, 8, 8, 8)
    labels = torch.tensor([[1, 5, 12, 29, 2, 0, 0, 0], [1, 5, 10, 26, 6, 12, 28, 2]])
    logits = head(memory, labels, None, local_features=local)[0]
    steps = []
    hook = head.neighborhood.register_forward_hook(lambda _, args, out: steps.append(out[0]))
    head.decode(memory, beam_size=1, n_best=1, labels=labels, max_length=7, local_features=local)
    hook.remove()
    assert [len(x) for x in steps] == [2] * 4 + [1] * 3
    for step, scores in enumerate(steps):
        torch.testing.assert_close(scores[:, 0], logits[-len(scores):, step], atol=1e-5, rtol=1e-5)
    head.neighborhood = None
    original = head(memory, labels, None, local_features=local)[0]
    torch.testing.assert_close(logits[..., :10], original[..., :10], rtol=0, atol=0)
    for start, step in ((10, 4), (26, 5)):
        actual = logits[1, step, start:start + 16]
        prior = original[1, step, start:start + 16]
        assert not torch.equal(actual, prior)
        torch.testing.assert_close(actual.logsumexp(0), prior.logsumexp(0))


def test_training_uses_causal_decoder_states_and_masks_padding():
    torch.manual_seed(37)
    head = decoder(False)
    data = [
        (torch.randn(4, 32), torch.randn(8, 8, 8), torch.tensor([1, 5, 10, 26, 6, 12, 28, 2]),
         torch.tensor([3, 6]), torch.tensor([[0, 1], [1, 0]]), torch.tensor([[0., 0.], [.13, .12]])),
        (torch.randn(4, 32), torch.randn(8, 8, 8), torch.tensor([1, 5, 25, 41, 2]),
         torch.tensor([3]), torch.zeros(1, 1), torch.ones(1, 2)),
    ]
    rows = list(examples(head, data, 2, (20, 5)))
    assert rows[0][-1][0, 1] == 0
    assert rows[0][3].tolist() == [0, 34]
    module = BondNeighborhood(head.tokenizer, 8, 16)
    loss, metrics = objective(module, head.pointer.positions, collate(rows, 'cpu'))
    assert metrics[2] == 3
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters())
    assert all(p.grad is None for p in head.parameters())
    with pytest.raises(ValueError, match='limits'):
        list(examples(head, data, 1, (3, 5)))


def test_only_unambiguous_unvisited_endpoints_supervise_trajectories():
    cells = torch.tensor([0, 1, 2, 3, 3])
    bonds = torch.tensor([[0, 1, 1, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 1, 0],
                          [0, 0, 1, 0, 0], [0, 0, 0, 0, 0]])
    seen = torch.zeros(6, 5)
    seen[1, 1] = seen[2, 1] = seen[2, 2] = seen[3, 0] = 1
    anchors = torch.tensor([0, 0, 0, 2, 3, 4])
    assert pending_ends(cells, bonds, anchors, seen).tolist() == [-1, 2, -1, -1, -1, -1]


def test_coverage_trains_on_prefixes_without_overwriting_the_reference():
    torch.manual_seed(371)
    head = decoder(True).requires_grad_(False)
    with torch.no_grad():
        head.transition.parent_query.bias[head.transition.channels + 1] = 50.
    tokens = torch.tensor([1, 5, 10, 26, 6, 10, 26, 2])
    batch = [(torch.randn(4, 32), torch.randn(8, 8, 8), tokens, torch.tensor([0, 17]),
              torch.tensor([[0, 1], [1, 0]]))]
    states = trace_batch(head, batch)
    assert states[-1].tolist() == [False, True]
    assert states[-2][-1].item() == 17
    head.neighborhood.coverage = BondCoverage()
    loss = coverage_loss(head, states, .35)
    loss.backward()
    assert torch.isfinite(loss)
    assert head.neighborhood.coverage.layers[-1].weight.grad.abs().sum() > 0
    assert head.neighborhood.gain.grad is None


def test_replay_calibration_preserves_low_density_logits():
    graph = torch.tensor([[.48, 1.], [.8, 2.]], dtype=torch.double)
    replay = torch.tensor([[.1, .02], [.2, .5]], dtype=torch.double)
    gain = CoordinateGain().double()
    fit_response(gain, graph, replay, 1e8)
    response = gain(torch.tensor([0., .1, .2, .48, .8, 1.], dtype=torch.double))
    assert response.isfinite().all()
    assert (response.diff() >= 0).all()
    assert response[2] < .001
    assert response[3] > .95
    for invalid in (replay[:0], replay * 0, replay * torch.nan, -replay):
        with pytest.raises(ValueError, match='evidence'):
            fit_response(gain, graph, invalid, 1.)


def test_energy_measures_only_completed_atoms_and_removes_the_hook():
    torch.manual_seed(35)
    head = decoder(True, True)
    with torch.no_grad():
        head.transition.parent_query.bias[head.transition.channels + 1] = 50.
    memory = torch.randn(2, 4, 32)
    local = torch.randn(2, 8, 8, 8)
    labels = torch.tensor([[1, 5, 12, 29, 2, 0, 0, 0], [1, 5, 10, 26, 6, 12, 28, 2]])
    stats = energy(head, memory, local, labels)
    assert stats.shape == (2, 2)
    assert stats[0, 1] == 0
    assert stats[1, 1] > 0
    torch.testing.assert_close(stats[:1], energy(head, memory[:1], local[:1], labels[:1, :5]))
    assert not head.neighborhood._forward_hooks
