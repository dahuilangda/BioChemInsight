from __future__ import annotations

import json
import re

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from rdkit.Chem import Descriptors

from utils.residue_typer import smiles_to_sequence
from utils.sequence_parser import sequence_to_smiles

from pathlib import Path as _Path
_LEXICON_PATH = str(_Path(__file__).resolve().parent.parent / "data" / "residue_lexicon.json")


def _is_carbonyl_carbon(atom) -> bool:
    for b in atom.GetBonds():
        other = atom.GetOwningMol().GetAtomWithIdx(b.GetOtherAtomIdx(atom.GetIdx()))
        if other.GetSymbol() == "O" and b.GetBondTypeAsDouble() == 2:
            return True
    return False


def _amide_bonds(mol) -> list[tuple[int, int]]:
    pairs = []
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "N":
            continue
        for b in atom.GetBonds():
            other = mol.GetAtomWithIdx(b.GetOtherAtomIdx(atom.GetIdx()))
            if other.GetSymbol() == "C" and _is_carbonyl_carbon(other):
                pairs.append((atom.GetIdx(), other.GetIdx()))
    return pairs


def _cut_amide_bonds(mol) -> list[Chem.Mol]:
    em = Chem.RWMol(mol)
    for n_idx, c_idx in _amide_bonds(mol):
        bond = em.GetBondBetweenAtoms(n_idx, c_idx)
        if bond is not None:
            em.RemoveBond(n_idx, c_idx)
    out = Chem.GetMolFrags(em.GetMol(), asMols=True, sanitizeFrags=True)
    return list(out)


def _backbone_canonical(component: Chem.Mol) -> str:
    return Chem.MolToSmiles(component)


def _strip_terminal_group(component: Chem.Mol) -> Chem.Mol:
    em = Chem.RWMol(component)
    for atom in em.GetAtoms():
        if atom.GetSymbol() == "O" and atom.GetDegree() == 1:
            bonds = atom.GetBonds()
            if len(bonds) == 1 and bonds[0].GetBondTypeAsDouble() != 2:
                nb = em.GetAtomWithIdx(bonds[0].GetOtherAtomIdx(atom.GetIdx()))
                if nb.GetSymbol() == "C" and _is_carbonyl_carbon(nb):
                    em.RemoveAtom(atom.GetIdx())
                    break
    try:
        out = em.GetMol()
        Chem.SanitizeMol(out)
        return out
    except Exception:
        return component


def _preferred_code(codes: list[str]) -> str:
    for c in codes:
        if len(c) == 1 and c.upper() in "ACDEFGHIKLMNPQRSTVWY":
            return c
    alnum = [c for c in codes if re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", c)]
    return sorted(alnum, key=len)[0] if alnum else codes[0]


def build_reverse_index(lexicon_path: str = _LEXICON_PATH) -> dict[str, list[str]]:
    reverse: dict[str, list[str]] = {}
    try:
        lex = json.load(open(lexicon_path, encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        lex = {}
    for code, entry in lex.items():
        if not isinstance(entry, dict):
            continue
        smiles = entry.get("fragment_smiles") or ""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        stripped = _strip_terminal_group(mol)
        canon = Chem.MolToSmiles(stripped)
        reverse.setdefault(canon, []).append(code)
    return {canon: {"codes": codes, "preferred": _preferred_code(codes)}
            for canon, codes in reverse.items()}


class PeptideStructureSequenceCluster:
    def __init__(self, lexicon_path: str = _LEXICON_PATH):
        self.reverse_index = build_reverse_index(lexicon_path)


    def structure_to_sequence(self, smiles: str) -> dict:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {"codes": [], "unknown": [],
                    "note": "SMILES does not parse"}
        codes, cyclic, note = smiles_to_sequence(smiles)
        if codes:
            return {"codes": codes, "cyclic": cyclic, "note": note,
                    "unknown": []}
        return self._linear_sequence(mol)

    def _linear_sequence(self, mol) -> dict:
        reverse = self.reverse_index
        codes, unknown = [], []
        for component in _cut_amide_bonds(mol):
            backbone = _backbone_canonical(_strip_terminal_group(component))
            bucket = reverse.get(backbone)
            codes.append(bucket["preferred"] if bucket else backbone)
            if not bucket:
                unknown.append(backbone)
        return {"codes": codes, "unknown": unknown, "cyclic": False,
                "caps": [c for c in codes if len(c) > 1][:1],
                "note": ""}


    def sequence_to_structure(self, codes: list[str], cyclic: bool = True):
        if not all(len(c) == 1 for c in codes):
            return None
        return sequence_to_smiles("".join(codes), cyclic=cyclic)


    def depict_2d(self, smiles: str, out_path: str, width: int = 800) -> str:
        from rdkit.Chem import Draw
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("SMILES does not parse")
        Draw.MolToFile(mol, out_path, size=(width, width))
        return out_path


    def roundtrip_verify(self, smiles: str) -> dict:
        seq = self.structure_to_sequence(smiles)
        codes = seq.get("codes", [])
        if not codes:
            return {"faithful": False,
                    "reason": f"sequence leg empty: {seq.get('note', '')}"}
        if any(len(c) > 1 for c in codes):
            return {"faithful": None,
                    "reason": "sequence contains unresolved fragment codes",
                    "codes": codes}
        rebuilt = self.sequence_to_structure(codes,
                                             cyclic=seq.get("cyclic", True))
        m1 = Chem.MolFromSmiles(smiles)
        m2 = Chem.MolFromSmiles(rebuilt) if rebuilt else None
        if m1 is None or m2 is None:
            return {"faithful": False, "reason": "a leg does not parse"}
        f1 = Chem.rdMolDescriptors.CalcMolFormula(m1)
        f2 = Chem.rdMolDescriptors.CalcMolFormula(m2)
        same = Chem.MolToSmiles(m1) == Chem.MolToSmiles(m2)
        return {"faithful": bool(same and f1 == f2),
                "formula_structure": f1, "formula_sequence": f2}
