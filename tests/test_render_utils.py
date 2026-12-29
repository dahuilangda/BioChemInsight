from rdkit import Chem

from frontend.backend.render_utils import over_valent_labels


def molblock(bonds):
    atoms = [(0.0, 0.0, symbol) for symbol in ("C", "C", "C", "C", "C", "O")]
    lines = ["", "test", "", f"{len(atoms):3d}{len(bonds):3d}  0  0  0  0  0  0  0  0999 V2000"]
    lines += [f"    0.0000    0.0000    0.0000 {symbol:<3}  0  0  0  0  0  0  0  0  0  0  0  0" for _, _, symbol in atoms]
    lines += [f"{a + 1:3d}{b + 1:3d}  1  0" for a, b in bonds]
    return "\n".join(lines) + "\nM  END\n"


def parse(block):
    mol = Chem.MolFromMolBlock(block, sanitize=False)
    mol.UpdatePropertyCache(strict=False)
    return mol


def test_over_valent_atoms_are_marked():
    mol = parse(molblock([(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (5, 1), (5, 2)]))
    assert over_valent_labels(mol) == {0: "C?", 5: "O?"}


def test_valid_valences_are_left_unlabelled():
    mol = parse(molblock([(0, 1), (0, 2), (0, 3), (3, 4), (4, 5)]))
    assert over_valent_labels(mol) == {}


def test_sulfur_keeps_its_higher_valences():
    mol = parse(molblock([(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)]).replace(" C  ", " S  ", 1))
    assert over_valent_labels(mol) == {}


def test_highlighted_atoms_are_drawn_in_the_highlight_colour():
    from packages.cyclopeptide2d.src.cyclopeptide2d import render_small_molecule

    mol = Chem.MolFromSmiles("CCO")
    from rdkit.Chem import rdDepictor

    rdDepictor.Compute2DCoords(mol)
    drawing = render_small_molecule(mol, width=200, height=150, image_format="svg", highlight_atoms=[2])
    assert "#FFC6C6" in drawing
    assert "#FFC6C6" not in render_small_molecule(mol, width=200, height=150, image_format="svg")
