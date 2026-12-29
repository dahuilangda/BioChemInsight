from __future__ import annotations

import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rdkit import Chem

from utils.MolNexTR.chemical import convert_graph_to_smiles

SYMBOLS = ['C', 'O', '[C@@H]', 'C', 'C', 'C']
COORDS = [[[.1, .6], [.35, .3], [.3, .5], [.5, .6], [.7, .5], [.9, .6]]]
EDGES = [[0, 0, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0], [1, 1, 0, 5, 0, 0], [0, 0, 6, 0, 2, 0],
         [0, 0, 0, 2, 0, 1], [0, 0, 0, 0, 1, 0]]


def wedged(kind):
    edges = [row[:] for row in EDGES]
    edges[2][3], edges[3][2] = (kind, 11 - kind) if kind else (1, 1)
    return edges


def geometry(mol):
    return [(bond.GetStereo(), list(bond.GetStereoAtoms())) for bond in mol.GetBonds() if bond.GetBondType() == Chem.BondType.DOUBLE]


class WedgeDoubleBondTests(unittest.TestCase):
    def convert(self, edges):
        smiles, _, _, issues, _ = convert_graph_to_smiles(COORDS, [SYMBOLS], [edges], num_workers=1, return_notes=True)
        self.assertFalse(issues[0], issues[0])
        return smiles[0]

    def test_double_bond_stereo_survives_a_wedge_on_the_neighbouring_bond(self):
        for kind in (5, 6):
            smiles = self.convert(wedged(kind))
            self.assertIsNotNone(re.search(r'[/\\]C=C[/\\]', smiles), (kind, smiles))
            self.assertEqual(len(Chem.FindMolChiralCenters(Chem.MolFromSmiles(smiles), useLegacyImplementation=False)), 1, smiles)

    def test_the_wedge_only_decides_the_tetrahedral_centre(self):
        plain = Chem.MolFromSmiles(self.convert(wedged(0)))
        wedge = Chem.MolFromSmiles(self.convert(wedged(5)))
        dash = Chem.MolFromSmiles(self.convert(wedged(6)))
        self.assertNotIn('@', Chem.MolToSmiles(plain))
        self.assertEqual(geometry(plain), geometry(wedge))
        self.assertEqual(geometry(wedge), geometry(dash))
        self.assertNotEqual(Chem.MolToSmiles(wedge), Chem.MolToSmiles(dash))


if __name__ == '__main__':
    unittest.main()
