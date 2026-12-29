from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rdkit import Chem

from utils.MolNexTR.chemical import variable_numbers, convert_graph_to_smiles

CHAIN = [[0, 1, 0, 0, 0], [1, 0, 1, 1, 0], [0, 1, 0, 0, 0], [0, 1, 0, 0, 1], [0, 0, 0, 1, 0]]


def bonds(size, *pairs):
    matrix = [[0] * size for _ in range(size)]
    for u, v in pairs:
        matrix[u][v] = matrix[v][u] = 1
    return matrix


def canonical(smiles):
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def convert(symbols, edges, coords=None):
    coords = coords or [[[float(index), 0.0] for index in range(len(symbols))]]
    smiles, molblocks, _, issues, notes = convert_graph_to_smiles(
        coords, [symbols], [edges], num_workers=1, return_notes=True)
    return smiles[0], molblocks[0], issues[0], notes[0]


def convert_all(symbols, edges):
    coords = [[[float(index), 0.0] for index in range(len(row))] for row in symbols]
    results = convert_graph_to_smiles(coords, symbols, edges, num_workers=1, return_notes=True)
    return list(zip(results[0], results[4], strict=True))


class VariableNumberTests(unittest.TestCase):
    def test_distinct_labels_are_numbered_by_first_appearance(self):
        self.assertEqual(variable_numbers(['A', 'X', '', 'A', 'Y', 'X']), [1, 2, 0, 1, 5, 2])

    def test_printed_digits_win(self):
        self.assertEqual(variable_numbers(['Rb0', 'Ar2', 'X101', "R'", 'R12']), [1, 2, 101, 4, 12])

    def test_a_repeated_label_keeps_its_number(self):
        self.assertEqual(variable_numbers(['R2', 'R1', 'R1']), [2, 1, 1])
        self.assertEqual(variable_numbers(['R5', 'C0', 'R5', 'R1']), [5, 2, 5, 1])
        smiles, _, issue, _ = convert(['[R2]', 'C', '[R1]', 'C', '[R1]'], CHAIN)
        self.assertTrue(not issue, issue)
        self.assertEqual(smiles, canonical('[2*]C([1*])C[1*]'))

    def test_a_digit_claims_its_number_before_an_earlier_letter(self):
        self.assertEqual(variable_numbers(['R1', 'G', 'G', 'R2', 'R3', 'R4']), [1, 5, 5, 2, 3, 4])
        self.assertEqual(variable_numbers(['R3', 'X', 'A']), [3, 2, 4])
        self.assertEqual(variable_numbers(['R1', 'A', 'X1', 'Y1', 'X1']), [1, 2, 3, 4, 3])

    def test_unlabelled_dummies_share_one_number(self):
        self.assertEqual(variable_numbers(['*', '4*', 'A', '*']), [1, 4, 3, 1])
        self.assertEqual(variable_numbers(['', 'A']), [0, 2])

    def test_variables_carry_their_numbers(self):
        smiles, molblock, issue, notes = convert(['[A]', 'C', '[R2]', 'C', '[X]'], CHAIN)
        self.assertTrue(not issue, issue)
        self.assertEqual((smiles, notes), (canonical('[1*]C([2*])C[3*]'), []))
        for label in ('[A]', '[R2]', '[X]'):
            self.assertIn(label, molblock)
        self.assertIn('M  ISO', molblock)

    def test_a_digit_taken_by_an_earlier_label_keeps_the_sequence_number(self):
        smiles, _, issue, _ = convert(['[R1]', 'C', '[X1]', 'C', '[Y1]'], CHAIN)
        self.assertTrue(not issue, issue)
        self.assertEqual(smiles, canonical('[1*]C([2*])C[3*]'))

    def test_repeated_labels_share_a_number(self):
        smiles, _, issue, _ = convert(['[R]', 'C', '[R]', 'C', '[Ar]'], CHAIN)
        self.assertTrue(not issue, issue)
        self.assertEqual(smiles, canonical('[1*]C([1*])C[3*]'))

    def test_unlabelled_dummies_join_the_sequence_only_beside_a_label(self):
        smiles, _, issue, _ = convert(['*', 'C', '[A]', 'O'], bonds(4, (0, 1), (1, 2), (1, 3)))
        self.assertTrue(not issue, issue)
        self.assertEqual(smiles, canonical('[1*]C([2*])O'))
        for symbols, edges, expected in ((['*', 'C', 'C', '*'], bonds(4, (0, 1), (1, 2), (2, 3)), '*CC*'),
                                         (['C', 'Cl', '[Na+]'], bonds(3, (0, 1)), 'ClC.[Na+]')):
            smiles, _, issue, _ = convert(symbols, edges)
            self.assertTrue(not issue, issue)
            self.assertEqual(smiles, canonical(expected), symbols)

    def test_abbreviations_stay_numbered_dummies_beside_a_variable(self):
        for third, expected in (('[Me]', '[1*]C[2*]'), ('[OCH3]', '[1*]C[3*]'), ('[CF3]', '[1*]C[3*]'), ('[PPh3]', '[1*]C[3*]')):
            smiles, _, issue, notes = convert(['[A]', 'C', third], bonds(3, (0, 1), (1, 2)))
            self.assertTrue(not issue, third)
            self.assertEqual((smiles, notes), (canonical(expected), []), third)

    def test_graphs_without_variables_keep_their_path(self):
        results = convert_all([['C', 'C', '[Me]'], ['[OMe]', 'C', '[Me]'], ['N', 'C', '[Qq]']],
                              [bonds(3, (0, 1), (1, 2))] * 3)
        self.assertEqual([(canonical(smiles), notes) for smiles, notes in results],
                         [(canonical('CCC'), []), (canonical('CCOC'), []), (canonical('*CN'), ['superatom_label_kept:Qq'])])


if __name__ == '__main__':
    unittest.main()
