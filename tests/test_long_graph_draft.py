import numpy as np
import torch
from rdkit import Chem

from utils.MolNexTR.chemical import draft_molblock
from utils.MolNexTR.components import draftable_decode
from utils.MolNexTR.model import decode_draft, long_graph_draft, long_graph_issue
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


def flagged(issue, symbols=('[O)n]', 'C', 'C')):
    coords = [[.5 + .05 * index, .5] for index in range(len(symbols))]
    return {'decode_quality_issue': issue, 'chartok_coords': {'symbols': list(symbols), 'coords': coords},
            'edges': chain(len(symbols))}


def test_a_decode_with_an_unreadable_symbol_keeps_its_text_in_a_draft():
    assert draftable_decode('molnextr_decode_invalid_symbols:[O)n]') and draftable_decode('molnextr_decode_missing_eos')
    assert not draftable_decode('molnextr_decode_atom_limit_exceeded:600') and not draftable_decode(None)
    prediction = flagged('molnextr_decode_invalid_symbols:[O)n]')
    block = decode_draft(prediction)
    assert block.splitlines()[block.splitlines().index('A    1') + 1] == '[O)n]'
    mol = read_draft(block)
    assert mol.GetNumAtoms() == 3 and mol.GetNumBonds() == 2 and mol.GetAtomWithIdx(0).GetAtomicNum() == 0
    assert decode_draft(flagged('molnextr_decode_missing_eos'))
    assert decode_draft(flagged('molnextr_decode_atom_limit_exceeded:600')) == ''
    assert decode_draft(flagged('molnextr_decode_missing_eos', symbols=())) == ''
    assert decode_draft({k: v for k, v in flagged('molnextr_decode_missing_eos').items() if k != 'edges'}) == ''


def read_tokens(module, symbols, sequence):
    width = module.args.dec_hidden_size
    reading = dict(smiles='', symbols=list(symbols), coords=[[.5 + .05 * index, .5] for index in range(len(symbols))],
                   indices=list(range(3, 3 + 2 * len(symbols), 2)))
    module.tokenizer['chartok_coords'] = type('Tokens', (), {'sequence_to_smiles': staticmethod(lambda tokens: dict(reading))})()
    module.decoder['chartok_coords'].gate = None
    module.decoder['chartok_coords'].decode = lambda *args, **options: (
        [[torch.tensor(sequence)]], [[torch.tensor([.5])]], [[torch.ones(len(sequence))]],
        torch.zeros(1, len(sequence), width), [[torch.ones(len(sequence))]], [[torch.ones(len(sequence))]])

    class Bonds(torch.nn.Module):
        local_image = None

        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, hidden, indices, **options):
            self.calls += 1
            logits = torch.zeros(1, 7, len(symbols), len(symbols))
            for pair in range(len(symbols) - 1):
                logits[0, 1, pair, pair + 1] = 10.
            return {'edges': logits}

    module.decoder['edges'] = Bonds()
    return module.decoder['edges']


def test_the_bond_head_reads_a_rejected_decode_for_its_draft():
    from training.long_graphs.test_atom_refiner import decoder

    module = decoder().eval()
    symbols = ('C', '[O)n]', 'C')
    bonds = read_tokens(module, symbols, [1, 5, 6, 7, 8, 9, 10, 2])
    with torch.no_grad():
        prediction, = module.decode(torch.zeros(1, 4, 64), (torch.zeros(0), torch.zeros(0)))
    assert prediction['decode_quality_issue'] == 'molnextr_decode_invalid_symbols:[O)n]' and bonds.calls == 1
    assert prediction['edges'] == [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
    assert decode_draft(prediction)
    bonds = read_tokens(module, symbols, [1, 5, 6, 7, 8, 9, 10])
    with torch.no_grad():
        prediction, = module.decode(torch.zeros(1, 4, 64), (torch.zeros(0), torch.zeros(0)))
    assert prediction['decode_quality_issue'] == 'molnextr_decode_missing_eos' and bonds.calls == 1
    assert prediction['edges'][0][1] == 1 and decode_draft(prediction)
    module = decoder().eval()
    bonds = read_tokens(module, ('C',) * 300, [1, *([5, 6] * 300), 2])
    with torch.no_grad():
        prediction, = module.decode(torch.zeros(1, 4, 64), (torch.zeros(0), torch.zeros(0)))
    assert prediction['decode_quality_issue'].startswith('molnextr_decode_atom_limit_exceeded') and bonds.calls == 0
    assert not any(any(row) for row in prediction['edges']) and decode_draft(prediction) == ''
