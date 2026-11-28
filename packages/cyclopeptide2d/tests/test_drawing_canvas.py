import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor

from cyclopeptide2d import LayoutResult, render_drawing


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
