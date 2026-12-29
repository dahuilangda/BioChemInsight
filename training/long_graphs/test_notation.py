import json

import pytest
from rdkit import Chem

from training.long_graphs.notation import graph_reference, sequence_text, source_labels


def test_attachment_text_keeps_source_order_and_chemical_identity():
    smiles = '[1*]C(Cl)N[2*]'
    cx = '[7*]C(Cl)N[9*] |$X;;;;R10$|'
    labels = source_labels(smiles, cx)
    assert labels == {0: 'X', 4: 'R10'}
    row = dict(SMILES=smiles, atom_labels=json.dumps(labels))
    assert sequence_text(row) == '[X]C(Cl)N[R10]'
    assert graph_reference(row) == Chem.MolToSmiles(Chem.MolFromSmiles('[1*]C(Cl)N[10*]'))
    assert row['SMILES'] == smiles


def test_rejects_unlabelled_or_reordered_sources():
    with pytest.raises(ValueError, match='atom order'):
        source_labels('[1*]CO', 'OC* |$;;R1$|')
    with pytest.raises(ValueError, match='Missing attachment label'):
        source_labels('[1*]CO', '[1*]CO')
    with pytest.raises(ValueError, match='atom order'):
        source_labels('[1*][C@@H](C)O', '*[C@H](C)O |$R1;;;$|')


@pytest.mark.parametrize('labels', [{}, {0: 'R1'}, {0: 'X', 2: '_AP'}, {0: 'R1', 1: 'X', 2: 'Y'}])
def test_rejects_incomplete_or_ambiguous_labels(labels):
    with pytest.raises(ValueError):
        sequence_text(dict(SMILES='[1*]C[2*]', atom_labels=json.dumps(labels)))


def test_ordinary_graph_is_unchanged():
    row = dict(SMILES='[13CH3]C(=O)O', atom_labels='')
    assert sequence_text(row) == graph_reference(row) == row['SMILES']
