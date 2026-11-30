import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor

from cyclopeptide2d import LayoutResult, render_drawing
from cyclopeptide2d.api import _draw_molecule


def test_portrait_drawing_uses_the_long_canvas_axis():
    molecule = Chem.MolFromSmiles("CCCCCCCCCCCCCCC")
    rdDepictor.Compute2DCoords(molecule, canonOrient=True)
    conformer = molecule.GetConformer()
    for i, (x, y, z) in enumerate(conformer.GetPositions() * 20):
        conformer.SetAtomPosition(i, (x, y, z))
    before = conformer.GetPositions()
    result = LayoutResult(molecule, {"qa_pass": True})

    _, coordinates = render_drawing(result, width=170, height=520)

    span_x, span_y = np.ptp(coordinates, axis=0)
    assert span_y > 2 * span_x
    assert span_y > 300
    np.testing.assert_array_equal(conformer.GetPositions(), before)



def test_compact_canvas_does_not_force_full_size_atom_labels():
    molecule = Chem.MolFromSmiles("O" + "C" * 32 + "N")
    rdDepictor.Compute2DCoords(molecule, canonOrient=True)
    conformer = molecule.GetConformer()
    for index, (x, y, z) in enumerate(conformer.GetPositions() * 20):
        conformer.SetAtomPosition(index, (x, y, z))
    result = LayoutResult(molecule, {"qa_pass": True})

    compact, _ = _draw_molecule(result, 100, 140)
    regular, _ = _draw_molecule(result, 1000, 1000)

    assert compact.FontSize() == 3
    assert regular.FontSize() == 18


def test_compact_canvas_aligns_diagonal_layout_and_preserves_positions():
    molecule = Chem.MolFromSmiles("O" + "C" * 30 + "N")
    rdDepictor.Compute2DCoords(molecule, canonOrient=True)
    conformer = molecule.GetConformer()
    rotation = np.array([[0.8, -0.6], [0.6, 0.8]])
    for index, (x, y) in enumerate(conformer.GetPositions()[:, :2] @ rotation * 20):
        conformer.SetAtomPosition(index, (x, y, 0))
    before = conformer.GetPositions()
    result = LayoutResult(molecule, {"qa_pass": True})

    _, landscape = render_drawing(result, width=520, height=170)
    _, portrait = render_drawing(result, width=170, height=520)

    assert np.ptp(landscape, axis=0)[0] > 400
    assert np.ptp(portrait, axis=0)[1] > 400
    np.testing.assert_array_equal(conformer.GetPositions(), before)


def test_large_canvas_keeps_peptide_bonds_at_the_drawing_scale():
    molecule = Chem.MolFromSmiles("NCC(=O)NCC(=O)O")
    rdDepictor.Compute2DCoords(molecule, canonOrient=True)
    conformer = molecule.GetConformer()
    for index, (x, y, z) in enumerate(conformer.GetPositions() * 20):
        conformer.SetAtomPosition(index, (x, y, z))
    result = LayoutResult(molecule, {"qa_pass": True})

    for size in (520, 1000, None):
        _, coordinates = render_drawing(result, width=size, height=size)
        points = np.asarray(coordinates)
        lengths = [
            np.linalg.norm(points[bond.GetBeginAtomIdx()] - points[bond.GetEndAtomIdx()])
            for bond in molecule.GetBonds()
        ]
        np.testing.assert_allclose(lengths, 30.0, atol=1e-5)
        if size is None:
            drawer, _ = _draw_molecule(result, None, None)
            dimensions = np.array([drawer.Width(), drawer.Height()])
            assert (dimensions < 520).all()
            assert (points > 0).all() and (points < dimensions).all()


def test_small_molecule_drawing_keeps_source_orientation_and_stereo():
    from io import BytesIO

    from PIL import Image

    from cyclopeptide2d import render_small_molecule

    molecule = Chem.MolFromSmiles("CCCCC[C@H](F)CCC")
    rdDepictor.Compute2DCoords(molecule, canonOrient=True)
    conformer = molecule.GetConformer()
    for i, (x, y, z) in enumerate(conformer.GetPositions()):
        conformer.SetAtomPosition(i, (-y, x, z))
    source = conformer.GetPositions()
    identity = Chem.MolToSmiles(molecule, isomericSmiles=True)

    png = render_small_molecule(molecule, width=360, height=360)
    pixels = np.asarray(Image.open(BytesIO(png)).convert("L"))
    rows, columns = np.nonzero(pixels < 128)

    assert np.ptp(rows) > 2 * np.ptp(columns)
    np.testing.assert_array_equal(conformer.GetPositions(), source)
    roundtrip = Chem.MolFromMolBlock(Chem.MolToMolBlock(molecule))
    assert Chem.MolToSmiles(roundtrip, isomericSmiles=True) == identity


def test_small_molecule_retains_source_abbreviation_without_changing_graph():
    from rdkit.Chem import rdAbbreviations

    from cyclopeptide2d import render_small_molecule

    molecule = Chem.MolFromSmiles("c1ccccc1C(F)(F)F")
    rdDepictor.Compute2DCoords(molecule)
    source = rdAbbreviations.LabelMolAbbreviations(molecule, rdAbbreviations.GetDefaultAbbreviations(), maxCoverage=0.8)
    before = source.GetConformer().GetPositions()

    expanded = render_small_molecule(molecule, width=320, height=240, image_format="svg")
    condensed = render_small_molecule(source, width=320, height=240, image_format="svg")

    assert "bond-9" in expanded
    assert "bond-9" not in condensed
    assert "bond-6" in condensed
    assert Chem.MolToSmiles(source) == Chem.MolToSmiles(molecule)
    np.testing.assert_array_equal(source.GetConformer().GetPositions(), before)
