import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdDepictor

from packages.cyclopeptide2d.src.cyclopeptide2d.api import _fitted_bond_pixels, render_small_molecule
from utils.molecule_2d_layout import optimize_2d_layout


def test_thumbnail_style_tracks_canvas_and_coordinate_units():
    mol = Chem.MolFromSmiles('O=C1NC(=O)CCC1N2C(=O)C=C(N(C)Cc3noc(-c4ccccc4)n3)C2=O')
    rdDepictor.Compute2DCoords(mol)
    pixels = _fitted_bond_pixels(mol, 220, 170, 30)
    assert 0 < pixels < 20
    assert _fitted_bond_pixels(mol, 110, 85, 30) == pytest.approx(pixels / 2)
    assert _fitted_bond_pixels(mol, 1600, 1200, 30) == 30
    conf = mol.GetConformer()
    for idx, (x, y, _) in enumerate(conf.GetPositions()):
        conf.SetAtomPosition(idx, (-y * 10, x * 10, 0))
    assert _fitted_bond_pixels(mol, 170, 220, 30) == pytest.approx(pixels)


@pytest.mark.parametrize('smiles', ['*c1cnon1', 'F[C@H](Cl)C(=O)O', 'N#CC1CCCCC1', '[Na+]'])
def test_preview_preserves_identity_and_input_coordinates(smiles):
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    graph = Chem.MolToSmiles(mol)
    source = mol.GetConformer().GetPositions()
    preview = Chem.Mol(mol)
    optimize_2d_layout(preview)
    assert '<svg' in render_small_molecule(preview, width=220, height=170, image_format='svg')
    assert render_small_molecule(preview, width=220, height=170).startswith(b'\x89PNG')
    assert Chem.MolToSmiles(preview) == graph
    np.testing.assert_array_equal(mol.GetConformer().GetPositions(), source)


def test_a_molblock_without_a_version_tag_is_header_normalised():
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from frontend.backend.main import _mol_from_molblock

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    rdDepictor.Compute2DCoords(mol)
    lines = Chem.MolToMolBlock(mol).split("\n")
    untagged = "\n".join([*lines[:3], lines[3].replace(" V2000", ""), *lines[4:]])

    parsed = _mol_from_molblock(untagged)

    assert parsed.GetNumAtoms() == mol.GetNumAtoms()
    assert Chem.MolToSmiles(Chem.RemoveHs(parsed)) == "CCO"
