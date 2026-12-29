import numpy as np
from rdkit import Chem

from utils.MolNexTR.chemical import draft_molblock
from utils.MolNexTR.model import long_graph_draft, long_graph_issue
from utils.structure_drafts import read_draft


def chain(count, broken=None):
    edges = [[0] * count for _ in range(count)]
    for i in range(count - 1):
        edges[i][i + 1] = edges[i + 1][i] = broken if i == 2 else 1
    return edges


def test_draft_keeps_the_decoded_graph_and_the_image_orientation():
    coords = [[0.5, 0.5], [0.55, 0.5], [0.6, 0.5], [0.55, 0.45], [0.45, 0.45]]
    symbols = ['c', 'C', 'O', 'Cl', '[Na+]']
    edges = [[0, 4, 0, 0, 0], [4, 0, 2, 5, 0], [0, 2, 0, 0, 0], [0, 6, 0, 0, 0], [0, 0, 0, 0, 0]]
    block = draft_molblock(coords, symbols, edges)
    mol = read_draft(block)
    assert [atom.GetSymbol() for atom in mol.GetAtoms()] == ['C', 'C', 'O', 'Cl', 'Na']
    assert [str(bond.GetBondType()) for bond in mol.GetBonds()] == ['AROMATIC', 'DOUBLE', 'SINGLE']
    positions = mol.GetConformer().GetPositions()
    assert not mol.GetConformer().Is3D()
    assert positions[1][0] > positions[0][0] and positions[3][1] > positions[0][1]
    lines = block.splitlines()
    assert ['  1  2  4  0', '  2  3  2  0', '  2  4  1  1'] == lines[lines.index('  1  2  4  0'):][:3]


def test_draft_keeps_variable_labels():
    block = draft_molblock([[0.5, 0.5], [0.55, 0.5], [0.6, 0.5]], ['[R5]', '[L]', '*'],
                           [[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    assert block.count('\nA  ') == 3 and '[R5]' in block and '[L]' in block and '\n*\n' in block


def test_a_rejected_long_graph_is_returned_as_a_draft():
    symbols, coords = ['C'] * 150, np.linspace(0.05, 0.95, 150).reshape(75, 2).tolist()
    prediction = {'decode_atom_count': 150, 'chartok_coords': {'coords': coords, 'symbols': symbols},
                  'edges': chain(150, 4)}
    assert long_graph_issue(prediction, 'c' * 150) == 'molnextr_invalid_long_graph'
    mol = read_draft(long_graph_draft(prediction, 'molnextr_invalid_long_graph'))
    assert mol.GetNumAtoms() == 150 and mol.GetNumBonds() == 149
    assert long_graph_draft(prediction, None) == ''


def test_a_graph_rdkit_cannot_write_gives_no_draft(monkeypatch):
    def refuse(*args, **kwargs):
        raise ValueError('Maximum BFS search size exceeded')

    monkeypatch.setattr(Chem, 'MolToMolBlock', refuse)
    assert draft_molblock([[0.5, 0.5]], ['C'], [[0]]) == ''
    assert long_graph_draft({'decode_atom_count': 150, 'chartok_coords': {'coords': [[0.5, 0.5]], 'symbols': ['C']},
                             'edges': [[0]]}, 'molnextr_invalid_long_graph') == ''
