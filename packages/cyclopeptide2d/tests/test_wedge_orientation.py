import numpy as np
from peptidecore import from_helm
from rdkit import Chem

from cyclopeptide2d import depict_sequence


def test_wedge_orientation_preserves_stereo_and_coordinates():
    helm = "PEPTIDE1{P.V.P.V}$PEPTIDE1,PEPTIDE1,4:R2-1:R1$$$V2.0"
    record = from_helm(helm)
    result = depict_sequence(helm)
    assert result.accepted
    assert result.report["drawing_reflected"]
    molecule = result.molecule
    assert Chem.MolToSmiles(molecule) == record.smiles
    assert Chem.MolToSmiles(Chem.MolFromMolBlock(Chem.MolToMolBlock(molecule))) == record.smiles
    solid = [bond for bond in molecule.GetBonds() if bond.GetBondDir() == Chem.BondDir.BEGINWEDGE]
    assert len(solid) == 4
    positions = molecule.GetConformer().GetPositions()[:, :2] / 30
    local = np.asarray(result.report["solution_local"])
    pose = np.asarray(result.report["solution_pose"]).reshape(-1, 3)
    for xy, (x, y) in zip(positions, local, strict=True):
        expected = np.column_stack(
            (
                np.cos(pose[:, 2]) * x - np.sin(pose[:, 2]) * y,
                np.sin(pose[:, 2]) * x + np.cos(pose[:, 2]) * y,
            )
        )
        assert np.linalg.norm(pose[:, :2] + expected - xy, axis=1).min() < 1e-9
