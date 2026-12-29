import pytest
from rdkit import Chem
from rdkit.Chem import rdDepictor

from utils.structure_drafts import CorrectionError, validate_correction


def molblock(mol):
    copy = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(copy)
    return Chem.MolToMolBlock(copy)


def issues(smiles, block):
    with pytest.raises(CorrectionError) as info:
        validate_correction(smiles, block)
    return str(info.value), info.value.atoms, info.value.bonds


def test_over_valent_atoms_are_reported_in_molfile_numbering():
    mol = Chem.RWMol(Chem.MolFromSmiles("CCO"))
    for _ in range(2):
        mol.AddBond(2, mol.AddAtom(Chem.Atom(6)), Chem.BondType.SINGLE)
    message, atoms, bonds = issues("CC", molblock(mol.GetMol()))
    assert message == "Check atom valences and bond orders before saving."
    assert atoms == [3] and bonds == []


def test_open_bonds_report_the_dummy_atom():
    message, atoms, bonds = issues("C[*]", molblock(Chem.MolFromSmiles("C[*]")))
    assert message == "Check the open bonds before saving."
    assert atoms == [2] and bonds == []


def test_r_group_exported_by_the_editor_is_an_open_bond():
    block = "\nJME\n\n  2  1  0  0  0  0  0  0  0  0999 V2000\n    1.4000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n    0.0000    0.0000    0.0000 R   0  0  0  0  0  0  0  0  0  0  0  0\n  1  2  1  0  0  0  0\nM  END\n"
    message, atoms, bonds = issues("C[R]", block)
    assert message == "Check the open bonds before saving."
    assert atoms == [2] and bonds == []


def test_only_the_smaller_fragments_are_reported():
    mol = Chem.RWMol(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"))
    carbon, oxygen = mol.AddAtom(Chem.Atom(6)), mol.AddAtom(Chem.Atom(8))
    mol.AddBond(carbon, oxygen, Chem.BondType.SINGLE)
    message, atoms, bonds = issues(Chem.MolToSmiles(mol.GetMol()), molblock(mol.GetMol()))
    assert message == "Connect the fragments or remove the extra atoms before saving."
    assert atoms == [carbon + 1, oxygen + 1] and bonds == [mol.GetNumBonds()]


def test_stereo_only_mismatch_reports_the_stereocentre():
    message, atoms, bonds = issues("CC(N)C(=O)O", molblock(Chem.MolFromSmiles("C[C@H](N)C(=O)O")))
    assert message == "The drawing and SMILES disagree. Check the bonds and stereochemistry."
    assert atoms == [2] and bonds == []


def test_valid_correction_passes():
    validate_correction("CCO", molblock(Chem.MolFromSmiles("CCO")))
