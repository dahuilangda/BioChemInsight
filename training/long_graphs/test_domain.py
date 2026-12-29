import json
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from training.long_graphs.decoder_train import dataset, parameter_groups, trainable
from training.long_graphs.test_decoder_train import module, objective, sample
from training.long_graphs.test_history import Tokenizer
from training.long_graphs.train import digest
from utils.MolNexTR.components import GraphPredictor, TransformerDecoderAR
from utils.MolNexTR.domain_adapter import TARGETS, DomainAdapter


def decoder(*, domain, routes=1):
    torch.manual_seed(64)
    args = SimpleNamespace(encoder_dim=32, dec_hidden_size=16, enc_pos_emb=False, dec_num_layers=2,
                           dec_attn_heads=2, hidden_dropout=0., attn_dropout=0., max_relative_positions=0,
                           batch_invariant_embedding=True, atom_history=True, domain_adapter=domain,
                           domain_rank=4, domain_routes=routes)
    return TransformerDecoderAR(args, Tokenizer()).eval()


def test_adapter_starts_as_identity_and_follows_the_route():
    head = decoder(domain=False)
    layers = head.decoder.transformer_layers
    adapter = DomainAdapter(16, rank=4)
    adapter.attach(layers)
    assert len(adapter.down) == len(adapter.up) == len(layers) * len(TARGETS)
    unit = layers[1].feed_forward.w_1
    inputs = torch.randn(4, 5, 16)
    reference = unit(inputs)
    for route in (torch.zeros(4, 2), torch.tensor([[0., 1.]]).repeat(4, 1), torch.rand(4, 2)):
        adapter.route = route
        torch.testing.assert_close(unit(inputs), reference, rtol=0, atol=0)
    with torch.no_grad():
        for linear in adapter.up.values():
            linear.weight.normal_()
    adapter.route = torch.zeros(4, 2)
    torch.testing.assert_close(unit(inputs), reference, rtol=0, atol=0)
    adapter.route = torch.tensor([[0., 0.], [0., 1.], [0., 1.], [0., 0.]])
    moved = unit(inputs)
    torch.testing.assert_close(moved[[0, 3]], reference[[0, 3]], rtol=0, atol=0)
    assert not torch.allclose(moved[1], reference[1])
    with pytest.raises(ValueError, match='already attached'):
        adapter.attach(layers)


def test_router_probability_and_row_selection():
    torch.manual_seed(8)
    adapter = DomainAdapter(16, rank=4)
    route = adapter(torch.randn(6, 9, 16))
    assert route.shape == (6, 2) and ((route > 0) & (route < 1)).all()
    torch.testing.assert_close(route.sum(1), torch.ones(6))
    adapter.route = route
    adapter.select(torch.tensor([4, 1]))
    torch.testing.assert_close(adapter.route, route[[4, 1]])


def test_decoder_sets_the_route_and_keeps_incremental_decoding_consistent():
    features = torch.randn(2, 9, 32)
    labels = torch.tensor([[1, 5, 17, 33, 6, 6, 18, 32, 5, 17, 33, 2],
                           [1, 5, 12, 29, 6, 14, 31, 2, 0, 0, 0, 0]])
    local = torch.randn(2, 64, 8)
    plain = decoder(domain=False)
    head = decoder(domain=True)
    assert plain.domain is None and not any(name.startswith('domain') for name, _ in plain.named_parameters())
    assert any(name.startswith('domain') for name, _ in head.named_parameters())
    with torch.no_grad():
        for linear in head.domain.up.values():
            linear.weight.normal_(std=.3)
    with torch.inference_mode():
        logits, _, expected = head(features, labels, None, local_features=local)
        baseline, _, _ = plain(features, labels, None, local_features=local)
        assert head.domain.route.shape == (2, 2) and (head.domain.route > 0).all()
        assert not torch.allclose(logits, baseline)
        decoded = head.decode(features, beam_size=1, n_best=1, labels=labels, max_length=labels.size(1) - 1,
                              local_features=local)
    for row, count in enumerate([11, 7]):
        torch.testing.assert_close(decoded[3][row][0], expected[row, :count], atol=1e-5, rtol=1e-5)


def test_domain_parameters_train_with_the_heads():
    model = module()
    head = model.decoder['chartok_coords']
    head.domain = DomainAdapter(16, rank=4)
    head.domain.attach(head.decoder.transformer_layers)
    gated = ('.pointer.', '.transition.', '.neighborhood.', '.history.', '.long_context.', '.domain.')
    assert trainable(model, True) == [p for name, p in model.named_parameters() if any(part in name for part in gated)]
    groups = parameter_groups(model, SimpleNamespace(heads_only=True, lr=1e-3, trunk_lr=1e-4))
    assert len(groups) == 1 and groups[0]['params'] == trainable(model, True) and groups[0]['lr'] == 1e-3


def test_several_routes_mix_independent_adapters_behind_an_off_state():
    head = decoder(domain=False)
    layers = head.decoder.transformer_layers
    adapter = DomainAdapter(16, rank=4, routes=2)
    adapter.attach(layers)
    assert len(adapter.down) == len(layers) * len(TARGETS) * 2
    route = adapter(torch.randn(6, 9, 16))
    assert route.shape == (6, 3)
    torch.testing.assert_close(route.sum(1), torch.ones(6))
    unit = layers[0].feed_forward.w_1
    inputs = torch.randn(3, 5, 16)
    reference = unit(inputs)
    with torch.no_grad():
        for key, linear in adapter.up.items():
            linear.weight.normal_(std=.2 if key.endswith('_1') else .8)
    first = torch.tensor([[0., 1., 0.]]).repeat(3, 1)
    second = torch.tensor([[0., 0., 1.]]).repeat(3, 1)
    adapter.route = first
    one = unit(inputs)
    adapter.route = second
    two = unit(inputs)
    adapter.route = torch.tensor([[0., .5, .5]]).repeat(3, 1)
    torch.testing.assert_close(unit(inputs), reference + (one - reference + two - reference) * .5, atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match='at least one route'):
        DomainAdapter(16, routes=0)


def test_routing_supervision_pushes_each_dataset_to_its_own_route():
    torch.manual_seed(19)
    head = decoder(domain=True, routes=2)
    graph = GraphPredictor(16)
    graph.local_image = None
    model = torch.nn.Module()
    model.decoder = torch.nn.ModuleDict({'chartok_coords': head, 'edges': graph})
    features = torch.randn(4, 9, 32)
    local = torch.randn(4, 64, 8)
    labels = torch.tensor([[1, 5, 17, 33, 2], [1, 6, 10, 26, 2], [1, 5, 12, 29, 2], [1, 6, 18, 32, 2]])
    rows = [(features[i], local[i], labels[i], torch.tensor([1]), torch.ones(1, 1), False, False, domain)
            for i, domain in enumerate([0, 1, 2, 1])]
    assert head.domain.logits(head.enc_transform(features)).shape == (4, 3)
    supervised, _stats = objective(model.decoder, rows, 0., torch.device('cpu'), routing=1.)
    plain, _stats = objective(model.decoder, rows, 0., torch.device('cpu'))
    assert supervised > plain
    gradients = torch.autograd.grad(supervised - plain, list(head.domain.router.parameters()), retain_graph=True)
    assert all(torch.isfinite(g).all() for g in gradients) and sum(g.abs().sum() for g in gradients) > 0
    unlabelled = [(*row[:7], -1) for row in rows]
    blind, _stats = objective(model.decoder, unlabelled, 0., torch.device('cpu'), routing=1.)
    torch.testing.assert_close(blind, plain)


def test_domain_labels_are_read_from_files_and_attached_to_samples(tmp_path):
    encoder = tmp_path / 'encoder.pth'
    encoder.write_bytes(b'encoder')
    directory = tmp_path / 'cache'
    directory.mkdir()
    torch.save([sample((5,), ())[:5]] * 3, directory / '0000.pt')
    (directory / 'manifest.json').write_text(json.dumps(
        {'model': digest(encoder), 'data': 'abc', 'count': 3, 'files': ['0000.pt']}))
    training, _, _ = dataset([directory], encoder, {'abc': {'count': 3, 'held': [2]}})
    assert [row[7] for row in training] == [-1, -1]
    training, _, _ = dataset([directory], encoder, {'abc': {'count': 3, 'held': [2]}}, domains={directory: 2})
    assert [row[7] for row in training] == [2, 2]
