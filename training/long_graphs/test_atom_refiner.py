from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from utils.MolNexTR.atom_refiner import AtomRefiner, reanchor
from utils.MolNexTR.components import Decoder
from utils.MolNexTR.model import loading, sampler_agrees
from utils.MolNexTR.tokenization import CharTokenizer


def test_refiner_starts_as_identity_on_its_reference():
    torch.manual_seed(5)
    refiner = AtomRefiner(32, (48,), points=8, layers=3)
    atoms, image = torch.randn(2, 7, 32), torch.randn(2, 48, 24, 24)
    reference = torch.tensor([[[.5, .5], [.1, .9], [.9, .1], [.5, .5], [.2, .2], [.8, .8], [.3, .7]]] * 2)
    position, grid, trace, spread = refiner(atoms, image, reference)
    torch.testing.assert_close(position, reference, rtol=0, atol=0)
    assert len(trace) == 3 and all(torch.equal(offset, torch.zeros_like(offset)) for _, offset in trace)
    torch.testing.assert_close(grid[..., 0], reference[..., 0] * 24 - .5)
    assert grid.shape == (2, 7, 2) and spread is None


def test_refiner_learns_to_move_atoms_onto_their_true_cells():
    torch.manual_seed(6)
    refiner = AtomRefiner(32, (48,), points=8, layers=3)
    atoms, image = torch.randn(2, 7, 32), torch.randn(2, 48, 24, 24)
    truth = torch.tensor([[[.52, .48], [.11, .91], [.91, .11], [.45, .55], [.22, .18], [.78, .82], [.33, .67]]] * 2)
    reference = truth + .06
    optimizer = torch.optim.AdamW(refiner.parameters(), lr=3e-3)
    for _ in range(200):
        position, _, _, _ = refiner(atoms, image, reference)
        optimizer.zero_grad()
        (position - truth).square().sum().backward()
        optimizer.step()
    error = (refiner(atoms, image, reference)[0] - truth).norm(dim=-1)
    assert error.max() < .02 and error.median() < .005


def test_sampling_stays_within_a_few_cells_of_the_reference():
    torch.manual_seed(7)
    refiner = AtomRefiner(32, (48,), points=4, layers=1)
    with torch.no_grad():
        refiner.sample[0][-1].offset.weight.normal_(std=.5)
    atoms, image = torch.randn(1, 3, 32), torch.randn(1, 48, 12, 12)
    reference = torch.tensor([[[.5, .5], [.05, .95], [.5, .5]]])
    _, _, trace, _ = refiner(atoms, image, reference)
    offset = trace[0][1] * 12
    assert offset.abs().max() <= 4 and offset.abs().max() > 1


def test_finer_scale_reaches_the_same_region_in_its_own_cells():
    torch.manual_seed(9)
    refiner = AtomRefiner(32, (24, 48), points=4, layers=1)
    with torch.no_grad():
        refiner.sample[0][0].offset.weight.normal_(std=.5)
        refiner.sample[0][-1].offset.weight.copy_(refiner.sample[0][0].offset.weight)
    atoms = torch.randn(1, 3, 32)
    images = (torch.randn(1, 24, 48, 48), torch.randn(1, 48, 24, 24))
    reference = torch.tensor([[[.5, .5], [.05, .95], [.5, .5]]])
    assert refiner.sample[0][0].reach == 2 * refiner.sample[0][-1].reach
    torch.testing.assert_close(refiner(atoms, images, reference)[0], reference, rtol=0, atol=0)
    query = refiner.project(atoms)
    fine = refiner.sample[0][0](query, images[0], reference)[1] * 48 / 8
    coarse = refiner.sample[0][-1](query, images[1], reference)[1] * 24 / 4
    torch.testing.assert_close(fine, coarse, rtol=1e-4, atol=1e-5)
    assert coarse.abs().max() <= 1 and fine.abs().max() > .25


def test_refiner_rejects_mismatched_scales():
    refiner = AtomRefiner(32, (24, 48), points=4, layers=1)
    atoms, reference = torch.randn(2, 5, 32), torch.rand(2, 5, 2)
    with pytest.raises(ValueError, match='channel-first'):
        refiner(atoms, torch.randn(2, 24, 24, 48).permute(0, 2, 3, 1), reference)
    with pytest.raises(ValueError, match='channel-first'):
        refiner(atoms, (torch.randn(2, 48, 24, 24),), reference)
    with pytest.raises(ValueError, match='twice the resolution'):
        refiner(atoms, (torch.randn(2, 24, 36, 36), torch.randn(2, 48, 24, 24)), reference)


def test_uncertainty_starts_at_one_coarse_cell_and_stays_bounded():
    torch.manual_seed(10)
    refiner = AtomRefiner(32, (48,), points=4, layers=2, uncertainty=True)
    atoms, image, reference = torch.randn(2, 5, 32), torch.randn(2, 48, 24, 24), torch.rand(2, 5, 2)
    spread = refiner(atoms, image, reference)[3]
    assert spread.shape == (2, 5, 2)
    torch.testing.assert_close(spread, torch.ones_like(spread), rtol=0, atol=1e-6)
    with torch.no_grad():
        refiner.spread.weight.normal_(std=50.)
    spread = refiner(atoms, image, reference)[3]
    assert spread.min() >= torch.exp(torch.tensor(-4.)) and spread.max() <= torch.exp(torch.tensor(2.5))


def test_sequence_points_match_the_coordinates_decoded_at_inference():
    vocab = Path(__file__).resolve().parents[2] / 'utils/MolNexTR/vocab/vocab_chars.json'
    tokenizer = CharTokenizer(64, str(vocab), sep_xy=True)
    for smiles in ('CC(=O)Nc1ccc(O)cc1', '[1*][3*]N1CCC(N([2*])C(=O)N([4*])[1*])CC1', 'C[C@H](N)C(=O)O'):
        coords = [(0.07 * (index % 11), 0.09 * (index // 11)) for index in range(40)]
        labels, indices = tokenizer.smiles_to_sequence(smiles, coords)
        points = tokenizer.sequence_points(torch.tensor(labels)[None], torch.tensor(indices)[None])
        decoded = tokenizer.sequence_to_smiles(labels[1:])
        assert decoded['indices'] == indices
        torch.testing.assert_close(points[0], torch.tensor(decoded['coords']))


def decoder(**overrides):
    vocab = Path(__file__).resolve().parents[2] / 'utils/MolNexTR/vocab/vocab_chars.json'
    settings = {'formats': ['chartok_coords', 'edges'], 'continuous_coords': False, 'encoder_dim': 64,
                'dec_hidden_size': 16, 'enc_pos_emb': False, 'dec_num_layers': 1, 'dec_attn_heads': 2,
                'hidden_dropout': 0., 'attn_dropout': 0., 'max_relative_positions': 0, 'atom_refiner': True,
                'compute_confidence': False}
    return Decoder(SimpleNamespace(**{**settings, **overrides}),
                   {'chartok_coords': CharTokenizer(64, str(vocab), sep_xy=True)})


def test_decoder_keeps_token_coordinates_unless_the_refiner_is_trusted():
    torch.manual_seed(11)
    module = decoder().eval()
    tokenizer = module.tokenizer['chartok_coords']
    coords = [(0.07 * (index % 11), 0.09 * (index // 11)) for index in range(11)]
    labels, indices = tokenizer.smiles_to_sequence('CC(=O)Nc1ccc(O)cc1', coords)
    hidden = torch.randn(1, len(labels), 16)
    stages = [torch.randn(1, 12 * 12, 16)]
    tokens, positions = torch.tensor(labels)[None], torch.tensor(indices)[None]
    expected = torch.tensor(tokenizer.sequence_to_smiles(labels[1:])['coords'])
    with torch.no_grad():
        for linear in module.atom_refiner.delta:
            linear.weight.normal_(std=3.)
            linear.bias.normal_(std=3.)
    found, spread, trusted = module.refine_atoms(hidden, positions, tokens, stages)
    torch.testing.assert_close(found[0], expected)
    assert not trusted.any()
    torch.testing.assert_close(spread, torch.full((1, 11, 2), 1 / 12))
    module.atom_refiner_trust = 2.
    found, _, trusted = module.refine_atoms(hidden, positions, tokens, stages)
    assert trusted.all() and not torch.allclose(found[0], expected)


def test_fine_scale_samples_the_first_encoder_stage():
    coarse, fine = decoder().state_dict(), decoder(atom_refiner_fine=True).state_dict()
    assert not any('atom_refiner.sample.0.1.' in key for key in coarse)
    assert any('atom_refiner.sample.0.1.offset.weight' in key for key in fine)
    module = decoder(atom_refiner_fine=True).eval()
    hidden, tokens = torch.randn(1, 12, 16), torch.tensor([[1, 5, 20, 21, 7, 22, 23, 2]])
    positions = torch.tensor([[3, 6]])
    with pytest.raises(ValueError, match='twice the resolution'):
        module.refine_atoms(hidden, positions, tokens, [torch.randn(1, 16 * 16, 8), torch.randn(1, 12 * 12, 16)])
    _, spread, trusted = module.refine_atoms(hidden, positions, tokens, [torch.randn(1, 24 * 24, 8), torch.randn(1, 12 * 12, 16)])
    assert spread.shape == (1, 2, 2) and not trusted.any()


def test_sampler_weights_must_match_the_configured_scales():
    module = ['decoder.chartok_coords.output_layer.weight', 'atom_refiner.project.weight',
              'atom_refiner.sample.0.0.offset.weight', 'atom_refiner.sample.0.1.offset.weight', 'atom_refiner.spread.weight']
    saved = {key: 0 for key in module}
    assert sampler_agrees(saved, module)
    assert sampler_agrees({'module.' + key: 0 for key in saved}, module)
    assert not sampler_agrees({key: 0 for key in saved if 'spread' not in key}, module)
    assert not sampler_agrees({key: 0 for key in saved if 'sample.0.1' not in key}, module)
    assert not sampler_agrees({'decoder.edges.mlp.0.weight': 0}, module)
    assert not sampler_agrees(saved, module[:1])
    assert not sampler_agrees({'decoder.' + key: 0 for key in saved}, module)


def test_saved_sampler_weights_reload_into_a_fresh_decoder():
    source = decoder()
    with torch.no_grad():
        source.atom_refiner.spread.weight.normal_(std=.05)
    state = {key: value.clone() for key, value in source.state_dict().items()}
    saved = {'atom_refiner.' + key: value for key, value in source.atom_refiner.state_dict().items()}
    saved.update({key: value for key, value in state.items() if not key.startswith('atom_refiner.')})
    assert sampler_agrees(saved, state)
    target = decoder()
    assert not any(key.startswith('atom_refiner.') for key in loading(target, saved))
    torch.testing.assert_close(target.atom_refiner.spread.weight, source.atom_refiner.spread.weight)


def test_reanchor_carries_every_token_into_the_frame_of_the_trusted_positions():
    torch.manual_seed(12)
    truth = torch.rand(1, 40, 2) * .6 + .2
    tokens = truth * 1.27 + .03
    trusted = torch.rand(1, 40) < .6
    trusted[0, :10] = True
    positions = torch.where(trusted[..., None], truth, tokens)
    moved = reanchor(tokens[0], positions[0], trusted[0])
    assert moved is not None
    torch.testing.assert_close(moved, truth[0], atol=2e-3, rtol=0)


def test_reanchor_declines_few_or_collinear_anchors_and_large_rotations():
    truth = torch.rand(1, 12, 2) * .6 + .2
    assert reanchor(truth[0, :4], truth[0, :4], torch.ones(4, dtype=torch.bool)) is None
    line = torch.stack((torch.linspace(.1, .9, 10), torch.full((10,), .5)), -1)
    assert reanchor(line, line, torch.ones(10, dtype=torch.bool)) is None
    angle = torch.deg2rad(torch.tensor(40.))
    turn = torch.tensor([[angle.cos(), -angle.sin()], [angle.sin(), angle.cos()]])
    turned = truth[0] @ turn.t()
    assert reanchor(truth[0], turned, torch.ones(12, dtype=torch.bool)) is None
    agreed = reanchor(truth[0], truth[0] + 1e-4, torch.ones(12, dtype=torch.bool))
    torch.testing.assert_close(agreed, truth[0], atol=1e-3, rtol=0)


def test_decoder_training_forward_runs_with_refs_on_the_cpu():
    module = decoder().eval()
    labels, indices = module.tokenizer['chartok_coords'].smiles_to_sequence('CCO', [(.2, .3), (.5, .5), (.8, .7)])
    edges = torch.zeros(3, 3, dtype=torch.long)
    edges[0, 1] = edges[1, 0] = edges[1, 2] = edges[2, 1] = 1
    refs = {'chartok_coords': [torch.tensor(labels)[None], torch.tensor([len(labels)])],
            'atom_indices': [torch.tensor(indices)[None]], 'edges': edges}
    with torch.no_grad():
        results = module.forward(torch.randn(1, 12, 64), None, refs)
    assert set(results) == {'chartok_coords', 'edges'}
    assert results['chartok_coords'][0].shape[:2] == (1, len(labels) - 1)
    assert results['edges'][0]['edges'].shape == (1, 7, 3, 3)
