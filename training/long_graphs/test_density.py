from types import SimpleNamespace

import pytest
import torch

from training.long_graphs.calibrate import bond_changes, bond_classes, select_decay, token_changes
from training.long_graphs.density import attach, density_loss, density_targets
from training.long_graphs.test_history import Tokenizer
from utils.MolNexTR.components import TransformerDecoderAR
from utils.MolNexTR.graph_density import GraphDensity, density_scale


def test_density_conserves_atoms_and_undirected_bonds():
    xy = torch.tensor([[[0., 0.], [1., 1.], [.5, .5]], [[.5, .5], [.5, .5], [.1, .1]]])
    valid = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    edges = torch.tensor([[[0, 5, 0], [6, 0, 0], [0, 0, 0]], [[0, 1, 1], [1, 0, 0], [1, 0, 0]]])
    maps = density_targets(xy, valid, edges, (2, 2, 5, 5))
    torch.testing.assert_close(maps.sum((2, 3)), torch.tensor([[2., 1.], [3., 2.]]))
    assert maps[0, 0, 0, 0] == maps[0, 0, -1, -1] == 1
    assert maps[0, 1, 2, 2] == 1
    assert maps[1, 0, 2, 2] == 2
    reversed_maps = density_targets(xy.flip(1), valid.flip(1), edges.flip((1, 2)), maps.shape)
    torch.testing.assert_close(maps, reversed_maps)


def test_density_gradient_for_isolated_atom_and_empty_padding():
    field = GraphDensity(32, 16)
    context = torch.randn(2, 4, 32, requires_grad=True)
    local = torch.randn(2, 8, 8, 8, requires_grad=True)
    delta, scale, maps = field(context, local)
    assert not delta.count_nonzero()
    assert scale.shape == (2, 1, 1)
    assert not scale.requires_grad
    points = [torch.tensor([[.2, .8]]), torch.tensor([[.4, .4], [.25, .5]])]
    loss = density_loss(maps, points, torch.tensor([[3, 0], [3, 6]]), torch.zeros(2, 2, 2))
    loss.backward()
    for value in (context, local, field.counts.weight):
        assert torch.isfinite(value.grad).all()
        assert value.grad.abs().sum() > 0
    with pytest.raises(ValueError, match='grids'):
        field(context[:, :3], local)


def test_density_scales_with_occupancy():
    atoms = torch.tensor([0, 1, 6, 12, 24, 48])
    scale = density_scale(atoms, 12)
    assert scale[0] == 0 and scale[3] == .5 and scale[-1] < 1
    assert (scale.diff() > 0).all()
    torch.testing.assert_close(density_scale(atoms * 3, 36), scale)


def test_graph_adapters_preserve_initial_logits_and_incremental_decode():
    torch.manual_seed(132)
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
    labels = torch.tensor([[1, 5, 12, 29, 2, 0, 0, 0], [1, 5, 17, 33, 6, 18, 32, 2]])
    before = head(features, labels, None)[0]
    attach(model)
    assert not head.output_layer.weight.requires_grad
    assert head.density.update.weight.requires_grad
    after = head(features, labels, None, local_features=local)[0]
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    for layer in (head.density.update, head.history.update[-1], head.decoder.long_context[0].update[-1]):
        torch.nn.init.normal_(layer.weight, std=.1)
    restored = TransformerDecoderAR(args, Tokenizer()).eval()
    restored.load_state_dict(head.state_dict())
    logits, _, hidden = restored(features, labels, None, local_features=local)
    assert not torch.equal(logits, before)
    decoded = restored.decode(features, beam_size=1, n_best=1, labels=labels, max_length=7, local_features=local)
    for row, count in enumerate([4, 7]):
        torch.testing.assert_close(decoded[3][row][0], hidden[row, :count], atol=1e-5, rtol=1e-5)
        sample = slice(row, row + 1)
        solo = restored(features[sample], labels[sample], None, local_features=local[sample])
        torch.testing.assert_close(logits[row], solo[0][0], atol=1e-5, rtol=1e-5)


def test_sparse_decay_preserves_dense_grids():
    atoms = torch.tensor([0., 1., 6., 11., 12., 13., 24.])
    base = density_scale(atoms, 12)
    scaled = density_scale(atoms, 12, 4.)
    assert torch.isfinite(scaled).all() and scaled[0] == 0
    assert (scaled[1:4] < base[1:4]).all()
    assert (scaled.diff() > 0).all()
    torch.testing.assert_close(scaled[4:], base[4:], rtol=0, atol=0)
    for invalid in [-1., float('nan'), float('inf')]:
        with pytest.raises(ValueError, match='decay'):
            GraphDensity(32, 16, decay=invalid)


def test_decay_selection_protects_correct_tokens_and_ignores_padding():
    targets = torch.tensor([[7, 3, 2, 0]])
    original = torch.tensor([[7, 4, 2, 0]])
    changed = token_changes(targets, original, torch.tensor([[8, 3, 2, 0]]))
    safe = token_changes(targets, original, torch.tensor([[7, 3, 2, 5]]))
    assert changed == dict(tokens=3, lost=1, gained=1)
    assert safe == dict(tokens=3, lost=0, gained=1)
    assert select_decay({8: safe, 0: changed, 2: safe}) == 2
    with pytest.raises(ValueError, match='preserved'):
        select_decay({0: changed})
    with pytest.raises(ValueError, match='preserved'):
        select_decay({})


def test_calibration_distinguishes_wedge_directions_and_nonedges():
    logits = torch.zeros(1, 7, 3, 3)
    logits[0, 5, 0, 1] = 5
    logits[0, 6, 1, 0] = 5
    logits[0, 4, 2, 0] = 4
    classes = bond_classes(logits)
    assert classes.tolist() == [[[0, 5, 4], [6, 0, 0], [4, 0, 0]]]
    pairs = torch.ones_like(classes, dtype=torch.bool).triu(1)
    altered = classes.clone()
    altered[0, 0, 1] = 6
    altered[0, 1, 2] = 1
    altered[0, 0, 0] = 2
    changes = bond_changes(classes, pairs, classes, altered)
    assert changes == dict(pairs=3, lost_pairs=2, gained_pairs=0)
    assert bond_changes(classes, pairs, altered, classes)['gained_pairs'] == 2
    tokens = torch.tensor([[1, 3, 2]])
    safe = token_changes(tokens, tokens, tokens)
    assert select_decay({0: safe + changes, 2: safe}) == 2


def test_density_floor_keeps_the_heads_off_below_a_predicted_count():
    class Rates(torch.nn.Module):
        def forward(self, context):
            rates = context.new_tensor([-2., 3.])[:, None, None].expand(-1, context.size(1), 32)
            return rates[:context.size(0)]

    context, local = torch.randn(2, 4, 32), torch.randn(2, 8, 8, 8)
    plain = GraphDensity(32, 16)
    plain.counts = Rates()
    _, scale, maps = plain(context, local)
    floored = GraphDensity(32, 16, min_atoms=40.)
    floored.counts = Rates()
    _, gated, gated_maps = floored(context, local)
    assert maps[:, 0].sum((1, 2))[0] < 40 < maps[:, 0].sum((1, 2))[1]
    assert not gated[0].count_nonzero() and gated[1] > 0
    torch.testing.assert_close(gated[1], scale[1])
    torch.testing.assert_close(gated_maps, maps)
    head = TransformerDecoderAR(SimpleNamespace(
        encoder_dim=32, dec_hidden_size=16, enc_pos_emb=False, coord_bins=16, dec_num_layers=2,
        dec_attn_heads=2, hidden_dropout=0., attn_dropout=0., max_relative_positions=0,
        batch_invariant_embedding=True, long_context_start=0, atom_history=True, graph_density=True,
        long_graph_min_atoms=48,
    ), Tokenizer()).eval()
    assert head.density.min_atoms == 48
    with pytest.raises(ValueError, match='floor'):
        GraphDensity(32, 16, min_atoms=-1)


def heads(flags, **extra):
    args = SimpleNamespace(
        encoder_dim=32, dec_hidden_size=16, enc_pos_emb=False, coord_bins=16, dec_num_layers=2,
        dec_attn_heads=2, hidden_dropout=0., attn_dropout=0., max_relative_positions=0,
        batch_invariant_embedding=True, long_context_start=0, **flags,
    )
    for key, value in extra.items():
        setattr(args, key, value)
    return TransformerDecoderAR(args, Tokenizer()).eval()


def test_closed_heads_decode_like_the_plain_trunk():
    torch.manual_seed(29)
    off = dict(atom_history=False, graph_density=False, atom_pointer=False, atom_transition=False,
               bond_neighborhood=False)
    plain = heads(off)
    headed = heads(dict(atom_history=True, graph_density=True, atom_pointer=True, atom_transition=True,
                        bond_neighborhood=True), long_graph_min_atoms=10 ** 9)
    headed.load_state_dict({**headed.state_dict(), **plain.state_dict()}, strict=False)
    for name, parameter in headed.named_parameters():
        if name.split('.')[0] in ('density', 'history', 'pointer', 'transition', 'neighborhood'):
            torch.nn.init.normal_(parameter, std=.2)
    plain.load_state_dict({k: v for k, v in headed.state_dict().items() if k in plain.state_dict()})
    for name, parameter in headed.named_parameters():
        if name.startswith('decoder.long_context.'):
            torch.nn.init.normal_(parameter, std=.2)
    features, local, labels = torch.randn(2, 4, 32), torch.randn(2, 8, 8, 8), torch.zeros(2, 8, dtype=torch.long)
    options = dict(beam_size=1, n_best=1, max_length=9)
    gated = [0]
    hooks = [module.register_forward_hook(lambda *args: gated.__setitem__(0, gated[0] + 1))
             for module in (headed.history, *headed.decoder.long_context)]
    with torch.no_grad():
        trunk = plain.decode(features, **options)
        routed = headed.decode(features, local_features=local, **options)
    read = lambda decoded: [[int(token) for token in row[0]] for row in decoded[0]]
    flat = lambda value: [item for entry in value for item in flat(entry)] if isinstance(value, (list, tuple)) else [value]
    exact = lambda first, second: flat(first[2]) == flat(second[2])
    assert read(trunk) == read(routed) and exact(trunk, routed) and headed.gate == [0., 0.]
    assert not gated[0]
    headed.density.min_atoms = 0.
    with torch.no_grad():
        opened = headed.decode(features, local_features=local, **options)
        again = headed.decode(features, local_features=local, heads=False, **options)
    for handle in hooks:
        handle.remove()
    assert read(opened) != read(trunk) and gated[0] > 0
    assert read(again) == read(trunk) and exact(again, trunk) and headed.gate == [0., 0.]
