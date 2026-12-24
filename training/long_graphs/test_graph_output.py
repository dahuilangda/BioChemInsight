from types import SimpleNamespace

import numpy as np
import torch
from rdkit import Chem

from utils.MolNexTR import chemical
from utils.MolNexTR.model import MolnextrModel


def test_raw_conversion_keeps_invalid_bonds_in_the_draft():
    coords = [(float(i), 0.) for i in range(6)]
    edges = [[0] * 6 for _ in coords]
    for index in range(1, 6):
        edges[0][index] = edges[index][0] = 1
    _, blocks, success, issues, notes = chemical.convert_graph_to_smiles(
        [coords], [['C'] * 6], [edges], num_workers=1, return_notes=True, repair=False,
    )
    assert not success
    assert issues == ('molnextr_invalid_graph_smiles',)
    assert Chem.MolFromMolBlock(blocks[0], sanitize=False).GetNumBonds() == 5
    assert notes == [[]]


def test_raw_conversion_does_not_assign_an_aromatic_hydrogen():
    coords = [(i / 5, .5) for i in range(5)]
    edges = [[0] * 5 for _ in coords]
    for i in range(5):
        j = (i + 1) % 5
        edges[i][j] = edges[j][i] = 4
    graph = coords, list('CCCNC'), edges
    assert chemical._convert_graph_to_smiles(*graph)[2]
    assert not chemical._convert_graph_to_smiles(*graph, repair=False)[2]


def test_incomplete_decode_keeps_the_requested_graph_without_a_smiles():
    failure = dict(decode_quality_issue='molnextr_decode_missing_eos', decode_atom_count=1,
                   chartok_coords=dict(symbols=['C'], coords=[[.2, .2]]), edges=[[0]])
    model = MolnextrModel.__new__(MolnextrModel)
    model.device = torch.device('cpu')
    model.moe_decoder = model.markush_train_model = model.confidence = model.stereo_head = None
    model.encoder = lambda images: (images, [])
    model.decoder = SimpleNamespace(decode=lambda *args, **kwargs: [failure], decoder={})
    model.transform = lambda **kwargs: dict(image=torch.ones(3, 16, 16))
    model.max_inference_batch_size = 1
    model.preprocess_long_edge = 16
    images = [np.ones((16, 16, 3), dtype=np.uint8)]
    result, = model.predict_images(images, return_graph=True)
    assert result['decoded_graph'] == failure
    assert not result['predicted_smiles']
    assert result['quality_issues'] == ['molnextr_decode_missing_eos']
    assert 'decoded_graph' not in model.predict_images(images)[0]
