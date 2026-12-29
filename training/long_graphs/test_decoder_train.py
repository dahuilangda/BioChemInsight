import copy
import json
from types import SimpleNamespace

import pytest
import torch

from training.long_graphs.decoder_train import (
    OpenGate,
    dataset,
    epoch_pass,
    objective,
    parameter_groups,
    partition,
    split,
    trainable,
)
from training.long_graphs.test_neighborhood import decoder
from training.long_graphs.train import digest
from utils.MolNexTR.components import GraphPredictor


def sample(symbols, bonds, anchor=False, opened=False, domain=-1):
    labels = torch.tensor([1, *(value for symbol in symbols for value in (symbol, 12, 28)), 2])
    edges = torch.zeros(len(symbols), len(symbols), dtype=torch.long)
    for i, j, kind in bonds:
        edges[i, j] = edges[j, i] = kind
    return (torch.randn(4, 32), torch.randn(8, 8, 8, dtype=torch.bfloat16), labels,
            torch.arange(2, len(labels) - 1, 3), edges, anchor, opened, domain)


def module():
    torch.manual_seed(215)
    model = torch.nn.Module()
    model.decoder = torch.nn.ModuleDict({'chartok_coords': decoder(True, True, True), 'edges': GraphPredictor(16)})
    return model


def test_batches_respect_the_token_budget_and_keep_every_sample():
    samples = [(torch.zeros(1), torch.zeros(1), torch.zeros(n), torch.zeros(1), torch.zeros(1, 1))
               for n in (600, 450, 350, 520, 400, 500)]
    groups = partition(samples, 1000, 4)
    assert [len(group) for group in groups] == [2, 2, 1, 1]
    assert all(len(group) == min(4, max(1, 1000 // len(group[0][2]))) for group in groups)
    assert sorted(id(sample) for group in groups for sample in group) == sorted(id(sample) for sample in samples)
    assert [len(group) for group in partition(samples, 100000, 2)] == [2, 2, 2]
    assert [len(group) for group in partition(samples[:1], 1, 4)] == [1]


def test_held_out_images_never_enter_training():
    training, held = split(list(range(10)), [1, 4, 9])
    assert training == [0, 2, 3, 5, 6, 7, 8] and held == [1, 4, 9]


def cache(directory, encoder, count):
    directory.mkdir()
    torch.save([sample((5,), ())[:5]] * count, directory / '0000.pt')
    (directory / 'manifest.json').write_text(json.dumps(
        {'model': digest(encoder), 'data': 'abc', 'count': count, 'files': ['0000.pt']}))
    return directory


def test_validation_groups_select_images_and_must_match_the_cache(tmp_path):
    encoder = tmp_path / 'encoder.pth'
    encoder.write_bytes(b'encoder')
    directory = cache(tmp_path / 'cache', encoder, 3)
    training, held, sizes = dataset([directory], encoder, {'abc': {'count': 3, 'held': [2]}})
    assert len(training) == 2 and len(held) == 1 and sizes == {'abc': 3} and not training[0][5]
    training, _, _ = dataset([directory], encoder, {'abc': {'count': 3, 'held': [2]}}, {directory.resolve()})
    assert [sample[5] for sample in training] == [True, True]
    training, _, _ = dataset([directory], encoder, {'abc': {'count': 3, 'held': [2]}}, short=len(training[0][2]))
    assert [sample[5] for sample in training] == [True, True]
    training, _, _ = dataset([directory], encoder, {'abc': {'count': 3, 'held': [2]}}, short=len(training[0][2]) - 1)
    assert [sample[5] for sample in training] == [False, False]
    training, _, _ = dataset([directory], encoder, {'abc': {'count': 3, 'held': [2]}}, opened={directory.resolve()})
    assert [(sample[5], sample[6]) for sample in training] == [(False, True), (False, True)]
    training, _, _ = dataset([directory], encoder, {'abc': {'count': 3, 'held': [2]}}, short=99, free={directory.resolve()})
    assert [sample[5] for sample in training] == [False, False]
    training, _, _ = dataset([directory], encoder, {'abc': {'count': 3, 'held': [2]}}, short=99, anchors={directory.resolve()},
                             free={directory.resolve()})
    assert [sample[5] for sample in training] == [True, True]
    with pytest.raises(ValueError, match='Validation groups do not match'):
        dataset([directory], encoder, {'abc': {'count': 2, 'held': [0]}})
    with pytest.raises(ValueError, match='Repeated dataset'):
        dataset([directory, directory], encoder, {'abc': {'count': 3, 'held': [2]}})


def test_loss_covers_every_token_and_bonded_pair_and_reaches_the_decoder():
    batch = [sample((5, 6, 5), ((0, 1, 1), (1, 2, 2))), sample((6, 5), ((0, 1, 1),))]
    model = module()
    loss, stats = objective(model.decoder, batch, 0., torch.device('cpu'))
    assert loss.isfinite() and stats.shape == (8,)
    assert stats[2:4].tolist() == [17, 3] and (stats[4:] >= 0).all()
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is None or torch.isfinite(parameter.grad).all(), name
    head = model.decoder['chartok_coords']
    for parameter in (head.decoder.transformer_layers[0].feed_forward.w_1.weight, head.embeddings.make_embedding.emb_luts[0].weight,
                      head.output_layer.weight, model.decoder['edges'].mlp[0].weight):
        assert parameter.grad.abs().sum() > 0


def test_training_steps_change_the_weights_and_report_losses():
    model = module()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    report = epoch_pass(model, [[sample((5, 6), ((0, 1, 1),))]], SimpleNamespace(sampling=0., retention=0., routing=0.), torch.device('cpu'),
                        torch.optim.SGD(trainable(model, False), lr=.1))
    assert set(report) == {'nll', 'links', 'wrong', 'adjacent', 'tokens', 'drift', 'anchored'}
    assert report['tokens'] == 7 and report['anchored'] == 0
    assert all(torch.isfinite(torch.tensor(value)) for value in report.values())
    assert any(not torch.equal(parameter.detach(), start) for parameter, start in zip(model.parameters(), before, strict=True))
    assert not model.training


def test_retention_holds_anchor_images_to_the_reference_and_ignores_the_rest():
    torch.manual_seed(76)
    model = module()
    same = copy.deepcopy(model.decoder['chartok_coords'])
    other = copy.deepcopy(same)
    with torch.no_grad():
        other.output_layer.weight.normal_(std=.5)
    batch = [sample((5, 6, 5), ((0, 1, 1), (1, 2, 2)), anchor=True), sample((6, 5), ((0, 1, 1),))]
    plain, stats = objective(model.decoder, batch, 0., torch.device('cpu'))
    assert stats[-2] == 0 and stats[-1] == 0
    held, stats = objective(model.decoder, batch, 0., torch.device('cpu'), same, 1.)
    torch.testing.assert_close(held, plain)
    assert stats[-1] == 10 and abs(stats[-2]) < 1e-6
    moved, stats = objective(model.decoder, batch, 0., torch.device('cpu'), other, 1.)
    assert moved > plain and stats[-2] > 0
    moved.backward()
    assert torch.isfinite(model.decoder['chartok_coords'].output_layer.weight.grad).all()
    free = [(*rest[:5], False, False) for *rest, _flag, _open in batch]
    untouched, stats = objective(model.decoder, free, 0., torch.device('cpu'), other, 1.)
    torch.testing.assert_close(untouched, plain)
    assert stats[-2] == 0 and stats[-1] == 0


def test_head_only_training_leaves_the_shared_trunk_untouched():
    model = module()
    gated = ('.pointer.', '.transition.', '.neighborhood.', '.history.', '.long_context.')
    assert trainable(model, True) == [parameter for name, parameter in model.named_parameters() if any(part in name for part in gated)]
    head = model.decoder['chartok_coords']
    shared = (head.output_layer, head.embeddings, head.enc_trans_layer, head.density, model.decoder['edges'],
              *head.decoder.transformer_layers)
    assert all(not parameter.requires_grad for module_ in shared for parameter in module_.parameters())
    assert all(parameter.requires_grad for parameter in trainable(model, False))


def test_open_gate_forces_the_density_scale_on_flagged_rows_only():
    torch.manual_seed(31)
    model = module()
    head = model.decoder['chartok_coords']
    gate = OpenGate(head.density)
    try:
        seen = []
        capture = head.density.register_forward_hook(lambda module, args, output: seen.append(output[1].flatten().clone()))
        batch = [sample((5, 6, 5), ((0, 1, 1), (1, 2, 2)), opened=True), sample((6, 5), ((0, 1, 1),))]
        loss, _stats = objective(model.decoder, batch, 0., torch.device('cpu'), gate=gate)
        capture.remove()
        loss.backward()
    finally:
        gate.remove()
    natural = head.density(torch.stack([batch[1][0]]), torch.stack([batch[1][1]]).float())[1].flatten()
    assert seen[0][0] == 1.
    torch.testing.assert_close(seen[0][1:], natural, rtol=1e-3, atol=1e-3)


def test_trunk_learning_rate_splits_heads_from_the_shared_parameters():
    model = module()
    args = SimpleNamespace(heads_only=False, lr=1e-3, trunk_lr=1e-4)
    heads, trunk = parameter_groups(model, args)
    gated = ('.pointer.', '.transition.', '.neighborhood.', '.history.', '.long_context.')
    assert [id(p) for p in heads['params']] == [id(p) for name, p in model.named_parameters() if any(part in name for part in gated)]
    assert [id(p) for p in trunk['params']] == [id(p) for name, p in model.named_parameters() if not any(part in name for part in gated)]
    assert (heads['lr'], trunk['lr']) == (1e-3, 1e-4)
    single = parameter_groups(model, SimpleNamespace(heads_only=True, lr=1e-3, trunk_lr=1e-4))
    assert len(single) == 1 and single[0]['lr'] == 1e-3
    single = parameter_groups(model, SimpleNamespace(heads_only=False, lr=3e-4, trunk_lr=None))
    assert len(single) == 1 and len(single[0]['params']) == len(list(model.parameters()))
