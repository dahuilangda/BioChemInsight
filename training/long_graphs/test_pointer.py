from types import SimpleNamespace

import pytest
import torch

from training.long_graphs import density, pointer
from training.long_graphs.frontier import pointer_loss
from training.long_graphs.test_history import Tokenizer
from utils.MolNexTR.atom_pointer import AtomPointer
from utils.MolNexTR.components import TransformerDecoderAR


def test_pointer_history_is_causal_and_distinguishes_adjacent_atoms():
    module = AtomPointer(Tokenizer(), 16, 8)
    tokens = torch.tensor([[1, 5, 12, 29, 6, 12, 30, 5, 12, 29, 2]])
    seen = module.visits(tokens, False).unflatten(-1, (16, 16))
    assert seen[0, :, 2, 3].tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2]
    assert seen[0, :, 2, 4].tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    for step in range(tokens.size(1)):
        current = module.visits(tokens[:, :step + 1], True)
        torch.testing.assert_close(current[:, 0], seen[:, step].flatten(1))


def test_pointer_projects_xy_in_token_order():
    module = AtomPointer(Tokenizer(), 16, 8)
    maps = torch.zeros(1, 2, 8, 8)
    maps[0, 0, 0, -1] = 1
    _, prior = module.project(torch.zeros(1, 8, 8, 8), maps)
    assert prior.argmax() == 15 * 16
    scores = torch.zeros(1, 6, 16, 16, requires_grad=True)
    labels = torch.tensor([[1, 5, 25, 26, 2, 0]])
    loss = pointer_loss(scores, Tokenizer(), labels, torch.tensor([[3, 0]]))
    loss.backward()
    assert scores.grad[0, 1, 15, 0] < 0
    assert scores.grad[:, [0, 2, 3, 4, 5]].count_nonzero() == 0


def test_pointer_preserves_token_class_probabilities():
    module = AtomPointer(Tokenizer(), 16, 8)
    with torch.no_grad():
        module.gain.fill_(.75)
    labels = torch.tensor([[1, 5, 12, 29, 2]])
    base = torch.randn(1, 5, len(Tokenizer()))
    hidden = torch.randn(1, 5, 16)
    image = module.project(torch.randn(1, 64, 8), torch.rand(1, 2, 8, 8))
    updated, _ = module(base, hidden, labels, image, torch.ones(1, 1, 1))
    torch.testing.assert_close(base[..., :10], updated[..., :10])
    for axis, step in [(slice(10, 26), 1), (slice(26, 42), 2)]:
        assert not torch.equal(base[:, step, axis], updated[:, step, axis])
        torch.testing.assert_close(base[..., axis].logsumexp(-1), updated[..., axis].logsumexp(-1))
    torch.testing.assert_close(base[:, 3], updated[:, 3])


def test_pointer_full_sequence_matches_incremental_decode():
    torch.manual_seed(143)
    args = SimpleNamespace(
        encoder_dim=32, dec_hidden_size=16, enc_pos_emb=False, coord_bins=16,
        dec_num_layers=2, dec_attn_heads=2, hidden_dropout=0., attn_dropout=0.,
        max_relative_positions=0, batch_invariant_embedding=True,
    )
    head = TransformerDecoderAR(args, Tokenizer()).eval()
    module = torch.nn.ModuleDict({'chartok_coords': head})
    model = SimpleNamespace(_args=args, decoder=SimpleNamespace(decoder=module), device='cpu')
    features = torch.randn(2, 4, 32)
    local = torch.randn(2, 8, 8, 8)
    labels = torch.tensor([[1, 5, 12, 29, 2, 0, 0, 0], [1, 5, 13, 31, 6, 14, 32, 2]])
    with pytest.raises(ValueError, match='density'):
        pointer.attach(model)
    density.attach(model)
    initial = head(features, labels, None, local_features=local)[0]
    pointer.attach(model)
    groups = pointer.parameter_groups(module, 1e-4)
    params = [p for group in groups for p in group['params']]
    assert len(params) == len(set(params))
    assert set(params) == {p for p in module.parameters() if p.requires_grad}
    after = head(features, labels, None, local_features=local)[0]
    torch.testing.assert_close(initial, after, atol=0, rtol=0)
    with torch.no_grad():
        head.pointer.gain.fill_(.5)
    restored = TransformerDecoderAR(args, Tokenizer()).eval()
    restored.load_state_dict(head.state_dict())
    expected, _, _, _, scores = restored(features, labels, None, local_features=local, return_spatial=True)
    assert not torch.equal(expected, initial)
    pointer_loss(scores, Tokenizer(), labels, torch.tensor([[3, 0], [3, 6]])).backward()
    for param in (restored.pointer.keys[0].weight, restored.pointer.query[0].weight, restored.pointer.penalty):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    steps = []
    hook = restored.pointer.register_forward_hook(lambda _, args, result: steps.append(result[0]))
    restored.decode(features, beam_size=1, n_best=1, labels=labels, max_length=7, local_features=local)
    hook.remove()
    assert [len(s) for s in steps] == [2] * 4 + [1] * 3
    first = torch.cat([s[0] for s in steps[:4]])
    second = torch.cat([s[-1] for s in steps])
    torch.testing.assert_close(first, expected[0, :4], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(second, expected[1], atol=1e-5, rtol=1e-5)
