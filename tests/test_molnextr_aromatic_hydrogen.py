import pytest
from rdkit import Chem
from rdkit.Chem import rdDepictor

from utils.MolNexTR.chemical import (
    _convert_graph_to_smiles,
    _molblock_with_aromatic_hydrogen,
    _molblock_with_verified_stereo,
    _recover_aromatic_hydrogen,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("c1ccnc1", "c1cc[nH]c1"),
        ("c1cncn1", None),
        ("c1ccncc1", None),
        ("*c1ccnc1", None),
    ],
)
def test_aromatic_hydrogen_requires_an_unambiguous_kekulization_repair(raw, expected):
    molecule = Chem.MolFromSmiles(raw, sanitize=False)
    before = Chem.MolToSmiles(molecule)
    recovered = _recover_aromatic_hydrogen(molecule)
    assert (Chem.MolToSmiles(recovered) if recovered is not None else None) == expected
    assert Chem.MolToSmiles(molecule) == before



def test_aromatic_hydrogen_survives_molfile_roundtrip_with_stereo_and_coordinates():
    molecule = Chem.MolFromSmiles("C[C@H](O)c1cc[nH]c1")
    rdDepictor.Compute2DCoords(molecule)
    expected = Chem.MolToSmiles(molecule)
    block = _molblock_with_aromatic_hydrogen(molecule)
    parsed = Chem.MolFromMolBlock(block, removeHs=False)
    assert parsed is not None
    assert Chem.MolToSmiles(parsed) == expected
    assert [atom.GetSymbol() for atom in parsed.GetAtoms()] == [atom.GetSymbol() for atom in molecule.GetAtoms()]
    assert (abs(parsed.GetConformer().GetPositions() - molecule.GetConformer().GetPositions()) < 0.0001).all()



def test_verified_stereo_replaces_molfile_only_at_the_same_coordinates():
    molecule = Chem.MolFromSmiles("C[C@H](O)c1cc[nH]c1")
    rdDepictor.Compute2DCoords(molecule)
    original = Chem.Mol(molecule)
    Chem.RemoveStereochemistry(original)
    block = _molblock_with_aromatic_hydrogen(original)
    smiles = Chem.MolToSmiles(molecule)

    verified = _molblock_with_verified_stereo(block, molecule, smiles)
    assert Chem.MolToSmiles(Chem.MolFromMolBlock(verified)) == smiles

    molecule.GetConformer().SetAtomPosition(0, (0, 0, 0))
    assert _molblock_with_verified_stereo(block, molecule, smiles) == block



def test_unparseable_aromatic_graph_is_reported_as_failed():
    count = 9
    edges = [[0] * count for _ in range(count)]
    for atom in range(count):
        other = (atom + 1) % count
        edges[atom][other] = edges[other][atom] = 4
    coords = [(atom / count, 0.5) for atom in range(count)]

    _, block, success, issue = _convert_graph_to_smiles(coords, ["C"] * count, edges)

    assert not success
    assert issue == "molnextr_invalid_graph_smiles"
    assert Chem.MolFromMolBlock(block, sanitize=False).GetNumAtoms() == count
