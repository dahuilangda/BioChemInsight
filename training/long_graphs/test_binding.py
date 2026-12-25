from typing import ClassVar

import pytest
import torch

from training.long_graphs.binding_data import (
    BindingBatch,
    batch_states,
    binding_targets,
)
from training.long_graphs.binding_split import split
from training.long_graphs.binding_train import link_targets, objective
from training.long_graphs.test_history import Tokenizer
from training.long_graphs.test_neighborhood import decoder
from utils.MolNexTR.atom_binding import AtomBinding
from utils.MolNexTR.components import TransformerDecoderAR


class Vocabulary(Tokenizer):
    stoi: ClassVar = {'C': 4, 'c': 5, 'N': 6, '[': 7, ']': 8, '(': 9}

    def is_atom(self, i):
        return i in (4, 5, 6, 7)


def build(binding=True):
    args = decoder(True, True, True).args
    args.branch_decoder = True
    args.adaptive_transition = True
    args.transition_coverage = True
    args.bounded_transition = True
    args.bond_affinity = True
    args.endpoint_symbols = True
    args.atom_binding = binding
    return TransformerDecoderAR(args, Vocabulary()).eval()


def test_spans_keep_the_first_symbol_until_both_axes_finish():
    binding = AtomBinding(Vocabulary(), 16, 96, 11)
    tokens = torch.tensor([[1, 4, 11, 27, 9, 7, 6, 8, 12, 28, 5, 13, 29]])
    ready, source, initial = binding.spans(tokens)
    assert ready.nonzero()[:, 1].tolist() == [0, 3, 4, 9, 12]
    assert source[0, 5:9].tolist() == [4] * 4
    assert initial[0, 5:9].tolist() == [7] * 4
    assert initial[0, 10:12].tolist() == [5, 5]


def test_joint_prediction_preserves_syntax_and_aromatic_odds():
    torch.manual_seed(921)
    binding = AtomBinding(Vocabulary(), 16, 96, 3)
    logits = torch.randn(3, 10)
    inputs = [torch.rand(3, n) for n in (96, 9, 9, 9, 9)]
    inputs[1][:, 0] = -1.
    probs = torch.rand(3, 9, 2).softmax(-1)
    labels = torch.randint(4, 7, (3, 9, 2))
    with torch.no_grad():
        binding.fusion[-1].weight.normal_()
    delta, links, local, _ = binding.predict(*inputs, probs, labels, torch.randn(3, 16), logits)
    updated = binding.adjust_symbols(logits, delta, torch.ones(3, 1))
    assert links[:, 0].isneginf().all() and not local[:, 0].any()
    torch.testing.assert_close(updated.logsumexp(1), logits.logsumexp(1))
    torch.testing.assert_close(updated[:, 4] - updated[:, 5], logits[:, 4] - logits[:, 5])
    assert torch.equal(updated[:, [1, 2, 8, 9]], logits[:, [1, 2, 8, 9]])
    assert not torch.equal(updated[:, 6], logits[:, 6])


def test_coordinate_conditioning_is_local_and_uses_the_emitted_element():
    binding = AtomBinding(Vocabulary(), 16, 96, 3)
    anchor = torch.tensor([17, 17])
    prior = torch.zeros(2, 16)
    local = torch.full((2, 9), 1 / 9)
    symbols = torch.tensor([[5, 5, 5, 5, 5, 6, 6, 6, 6]]).expand(2, -1)
    x, y = binding.coordinates(prior, prior, torch.ones(2, dtype=torch.long), torch.tensor([4, 6]),
                               local, torch.ones(2, 3), anchor, torch.ones(2, 9, 1), symbols[..., None], 1.)
    assert x[0, 0] > x[0, 2] and x[1, 0] < x[1, 2]
    assert y[0, 0] > y[0, 2] and y[1, 0] < y[1, 2]
    target = link_targets(anchor, torch.tensor([34, 35]), torch.tensor([4, 2]), binding)
    assert target.tolist() == [8 * 6 + 4, 9 * 6 + 2]


def test_binding_matches_incremental_decoding_after_batch_shrink():
    torch.manual_seed(53)
    head = build()
    with torch.no_grad():
        head.transition.parent_query.bias[head.transition.channels] = 50.
    model = head.neighborhood.binding
    memory = torch.randn(2, 4, 32)
    local = torch.randn(2, 8, 8, 8)
    tokens = torch.tensor([[1, 6, 11, 27, 2, 0, 0, 0, 0, 0],
                           [1, 5, 14, 28, 7, 6, 8, 13, 27, 2]])
    head.neighborhood.binding = None
    original = head(memory, tokens, None, local_features=local)[0]
    head.neighborhood.binding = model
    torch.testing.assert_close(head(memory, tokens, None, local_features=local)[0], original, rtol=0, atol=0)
    with torch.no_grad():
        model.fusion[-1].weight.normal_(std=.1)
    expected = head(memory, tokens, None, local_features=local)[0]
    assert not torch.equal(expected[1, 3], original[1, 3])
    assert not torch.equal(expected[1, 6, 10:26], original[1, 6, 10:26])
    assert not torch.equal(expected[1, 7, 26:], original[1, 7, 26:])
    updates = []
    hook = model.register_forward_hook(lambda _, args, output: updates.append(output[0]))
    head.decode(memory, 1, 1, labels=tokens, max_length=9, local_features=local)
    hook.remove()
    assert [len(x) for x in updates] == [2] * 4 + [1] * 5
    for i, step in enumerate(updates):
        torch.testing.assert_close(step[:, 0], expected[-len(step):, i], rtol=1e-5, atol=1e-5)


def test_causal_training_uses_bond_direction_and_keeps_the_backbone_frozen():
    head = build(False).requires_grad_(False)
    labels = torch.tensor([1, 4, 12, 28, 9, 7, 6, 8, 13, 29, 2])
    indices = torch.tensor([3, 9])
    edges = torch.tensor([[0, 5], [6, 0]])
    ref = labels, indices, edges, torch.zeros(2, 2)
    samples = [(torch.randn(4, 32), torch.randn(8, 8, 8), labels, ref)]
    states = batch_states(head, samples, True)
    assert states.action.item() == 7 and states.kind.item() == 4
    assert states.target.item() == 51 and states.axes.item()
    batch = BindingBatch(*(v.float() if v.is_floating_point() else v for v in states))
    module = AtomBinding(head.tokenizer, 16, 96, 11)
    loss, _ = objective(module, batch, .1, .6)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters())
    assert all(p.grad is None for p in head.parameters())


def test_off_path_targets_exclude_future_coordinates():
    tokens = torch.tensor([1, 4, 10, 26, 5, 11, 27, 6, 12, 28, 2])
    generated = tokens.clone()
    generated[1] = 6
    edges = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    result = binding_targets(generated, tokens, torch.tensor([3, 6, 9]), edges, Vocabulary(), False)
    assert [v.tolist() for v in result] == [[6], [6], [34], [0], [-1]]


def test_validation_keeps_repeated_structures_and_compositions_together():
    sources = {'a': [('one', None), ('two', 'family')], 'b': [('one', 'family')]}
    groups = split(sources, 5)
    assert (0 in groups['a']['held']) == (1 in groups['a']['held']) == (0 in groups['b']['held'])
    with pytest.raises(ValueError, match='Conflicting'):
        split({'a': [('one', 'x'), ('one', 'y')]}, 5)


def test_binding_requires_endpoint_labels():
    args = build().args
    args.endpoint_symbols = False
    with pytest.raises(ValueError, match='endpoint symbols'):
        TransformerDecoderAR(args, Vocabulary())
