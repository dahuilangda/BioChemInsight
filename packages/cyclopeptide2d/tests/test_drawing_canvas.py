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
