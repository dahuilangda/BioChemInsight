import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from training.long_graphs import finetune
from training.long_graphs.features import load_replay
from training.long_graphs.frontier import attach
from training.long_graphs.train import digest
from training.long_graphs.verified_replay import cached_edges, index_features, verify
from utils.MolNexTR.tokenization import NodeTokenizer


def test_reference_positions_match_single_image_decoding(monkeypatch):
    from utils.MolNexTR.components import TransformerDecoderAR

    args = SimpleNamespace(encoder_dim=16, dec_hidden_size=16, enc_pos_emb=False,
                           dec_num_layers=1, dec_attn_heads=2, hidden_dropout=0.,
                           attn_dropout=0., max_relative_positions=0)
    head = TransformerDecoderAR(args, range(16)).eval()
    model = SimpleNamespace(_args=args)
    monkeypatch.setattr(finetune, 'MolnextrModel', lambda *a, **kw: model)
    memory = torch.randn(3, 4, 16)
    labels = torch.tensor([[1, 4, 8, 2], [1, 5, 7, 2], [1, 6, 9, 2]])
    single = torch.cat([head(m[None], t[None], None)[0] for m, t in zip(memory, labels, strict=True)])
    finetune.reference_model('reference.pth', torch.device('cpu'))
    logits = head(memory.flip(0), labels.flip(0), None)[0]
    torch.testing.assert_close(logits.flip(0), single)


def test_replay_rejects_batch_dependent_targets(tmp_path):
    model = tmp_path / 'model.pt'
    model.write_bytes(b'model')
    torch.save([torch.tensor(1)], tmp_path / 'batch.pt')
    meta = dict(model=digest(model), files=['batch.pt'], count=1, reference='original')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='batch-independent'):
        load_replay(tmp_path, model)
    manifest.write_text(json.dumps(dict(meta, reference_batch_invariant=True)))
    batches, info = load_replay(tmp_path, model)
    assert len(batches) == info['count'] == 1


def example():
    tokenizer = NodeTokenizer(input_size=4, sep_xy=True)
    tokenizer.fit_atom_symbols(['C'])
    tokens = [5, 6, 11, 5, 9, 11, 2]
    atoms = tokenizer.sequence_to_smiles(tokens)
    atoms['_token_sequence'] = tokens
    graph = dict(chartok_coords=atoms, edges=[[5, 1], [1, 2]])
    result = dict(decoded_graph=graph, predicted_smiles='CC')
    pairs = torch.zeros(2, 7)
    pairs[:, 1] = 1
    features = torch.randn(1, 3, 4)
    positions = [torch.tensor([3, 6])]
    batch = features, features, torch.tensor([[1, *tokens, 0]]), None, positions, pairs
    return tokenizer, result, batch


def test_replay_requires_exact_graph_and_unambiguous_cached_features():
    tokenizer, result, batch = example()
    cache = index_features([batch])
    sample = verify(cache, tokenizer, None, result, 'CC')
    torch.testing.assert_close(sample[0], batch[0][0])
    assert sample[-1].tolist() == [[0, 1], [1, 0]]
    assert verify(cache, tokenizer, None, result, 'CO') == 'identity'
    assert verify(index_features([batch, batch]), tokenizer, None, result, 'CC') == 'unmatched'
    result['decoded_graph']['edges'][0][1] = 2
    assert verify(cache, tokenizer, None, result, 'CC') == 'bonds'
    with pytest.raises(ValueError, match='Unaligned'):
        index_features([(*batch[:-1], batch[-1][:1])])


def test_replay_inverts_temperature_before_combining_wedge_directions():
    pairs = torch.zeros(2, 7)
    pairs[0, [0, 5]] = torch.tensor([.25, .75])
    pairs[1, [0, 1]] = torch.tensor([.6, .4])
    assert cached_edges(pairs, 2) == [[0, 5], [6, 0]]


def test_grid_labels_do_not_train_subcell_coordinates():
    head = nn.Linear(2, 2)
    head.history = nn.Identity()
    module = nn.ModuleDict(dict(chartok_coords=head, atom_refinement=nn.Linear(2, 2)))
    model = SimpleNamespace(decoder=SimpleNamespace(decoder=module))
    attach(model)
    assert head.weight.requires_grad
    assert not any(p.requires_grad for p in module['atom_refinement'].parameters())
    attach(model, refine=True)
    assert all(p.requires_grad for p in module.parameters())
