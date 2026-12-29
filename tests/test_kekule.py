from collections import Counter

from rdkit import Chem
from rdkit.Chem import rdDepictor

from utils.kekule import _alternate, molblock_kekule
from utils.structure_drafts import read_draft
from frontend.backend.render_utils import over_valent_labels

AROMATICS = ("c1ccccc1", "c1cc[nH]c1", "c1ccc2[nH]ccc2c1", "c1ccncc1", "c1ccsc1", "c1ccc2c(c1)ccc1ccccc12", "c1cnc[nH]1")


def bond_types(block):
    lines = block.replace("\r\n", "\n").split("\n")
    atoms, bonds = int(lines[3][0:3]), int(lines[3][3:6])
    return Counter(lines[4 + atoms + index][6:9] for index in range(bonds))


def position(mol, index):
    point = mol.GetConformer().GetAtomPosition(index)
    return round(point.x, 4), round(point.y, 4)


def aromatic_mol(smiles):
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    parsed = Chem.MolFromMolBlock(Chem.MolToMolBlock(mol, kekulize=False), sanitize=False, removeHs=False)
    parsed.UpdatePropertyCache(strict=False)
    return parsed


def test_aromatic_rings_are_written_as_alternating_bonds():
    for smiles in AROMATICS:
        block = molblock_kekule(Chem.MolFromSmiles(smiles))
        assert set(bond_types(block)) <= {"  1", "  2"}
        assert Chem.MolToSmiles(Chem.MolFromMolBlock(block)) == Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def test_unsanitized_pyrrole_gets_explicit_hydrogen_and_kekule_bonds():
    for smiles in AROMATICS:
        mol = aromatic_mol(smiles)
        block = molblock_kekule(mol)
        parsed = Chem.MolFromMolBlock(block, sanitize=False, removeHs=False)
        assert set(bond_types(block)) <= {"  1", "  2"}
        for atom in parsed.GetAtoms():
            if atom.GetAtomicNum() == 7 and atom.GetDegree() == 2 and atom.GetNumExplicitHs():
                assert all(bond.GetBondType() == Chem.BondType.SINGLE for bond in atom.GetBonds())


def test_ring_assignment_respects_valences_and_avoids_nitrogen():
    for smiles, nitrogens in (("c1cc[nH]c1", 0), ("c1ccc2[nH]ccc2c1", 0), ("c1cnc[nH]1", 1)):
        mol = aromatic_mol(smiles)
        _alternate(mol)
        assert not any(bond.GetIsAromatic() for bond in mol.GetBonds())
        doubled = 0
        for atom in mol.GetAtoms():
            doubles = sum(bond.GetBondType() == Chem.BondType.DOUBLE for bond in atom.GetBonds())
            assert doubles <= 1
            doubled += doubles if atom.GetAtomicNum() == 7 and atom.GetDegree() == 2 else 0
        assert doubled == nitrogens


def test_aromatic_bond_outside_a_ring_becomes_a_single_bond():
    mol = aromatic_mol("CCc1ccccc1")
    mol.GetBondWithIdx(0).SetBondType(Chem.BondType.AROMATIC)
    mol.GetBondWithIdx(0).SetIsAromatic(True)
    _alternate(mol)
    assert not any(bond.GetIsAromatic() for bond in mol.GetBonds())


def test_draft_keeps_its_pose_and_marks_only_real_valence_errors():
    mol = Chem.RWMol(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"))
    rdDepictor.Compute2DCoords(mol)
    mol.AddBond(1, mol.AddAtom(Chem.Atom(8)), Chem.BondType.SINGLE)
    mol.GetMol().UpdatePropertyCache(strict=False)
    block = molblock_kekule(mol, includeStereo=False)
    parsed = read_draft(block)
    assert set(bond_types(block)) <= {"  1", "  2"}
    assert over_valent_labels(parsed) == {1: "C?"}
    assert [position(parsed, index) for index in range(5)] == [position(mol, index) for index in range(5)]
