from __future__ import annotations

import re

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def _parse_lenient(smiles: str):
    return Chem.MolFromSmiles(smiles, sanitize=False) if smiles else None


def _try_sanitize(mol):
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        pass
    try:
        mol2 = Chem.RWMol(mol)
        for atom in mol2.GetAtoms():
            if atom.GetIsAromatic():
                atom.SetIsAromatic(False)
                atom.SetNumExplicitHsMax(1)
        mol3 = mol2.GetMol()
        Chem.SanitizeMol(mol3)
        return mol3
    except Exception:
        return mol


def repair_radicals(mol):
    for atom in mol.GetAtoms():
        if atom.GetNumRadicalElectrons() > 0:
            atom.SetNumRadicalElectrons(0)
    return mol


def repair_rgroup_labels(smiles: str) -> str:
    result = re.sub(r"\[R\s*(\d+)\]", r"[\1*]", smiles)
    result = re.sub(r"(?<=[=()#])R(?=[()=\d]|$)", "[*]", result)
    return result


def repair_explicit_h_overflow(mol):
    try:
        return Chem.RemoveHs(mol)
    except Exception:
        return mol


def postprocess_markush_smiles(smiles: str) -> str:
    if not smiles or not smiles.strip():
        return smiles

    repaired = repair_rgroup_labels(smiles)

    mol = _parse_lenient(repaired)
    if mol is None:
        mol = _parse_lenient(smiles)
        if mol is None:
            return smiles
        repaired = smiles

    mol = repair_radicals(mol)

    sanitized = _try_sanitize(mol)
    if sanitized is None:
        return smiles

    try:
        result = Chem.MolToSmiles(sanitized)
        return result if result else smiles
    except Exception:
        return smiles
