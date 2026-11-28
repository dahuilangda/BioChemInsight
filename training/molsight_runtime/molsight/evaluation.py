"""Unassisted recognition metrics with explicit annotation semantics."""

import re
from collections import defaultdict

from rdkit import Chem, rdBase

from .abbreviations import resolve_abbreviations
from .structure import StructureError, parse_structure


_BRACKET_R_GROUP = re.compile(r"\[R([0-9]+)\]")


def bracket_r_groups_to_cxsmiles(text: str) -> str:
    if not _BRACKET_R_GROUP.search(text) or "<sep>" in text or " |" in text:
        return text
    if re.search(r":[0-9]+\]", text):
        raise StructureError("mixed_bracket_r_groups_and_atom_maps")
    labels = []

    def substitute(match):
        labels.append("R" + match[1])
        return f"[*:{len(labels)}]"

    base = _BRACKET_R_GROUP.sub(substitute, text)
    options = Chem.SmilesParserParams()
    options.parseName = False
    options.allowCXSMILES = False
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(base, options)
    if molecule is None:
        raise StructureError("invalid_bracket_r_group_smiles")
    for atom in molecule.GetAtoms():
        if index := atom.GetAtomMapNum():
            atom.SetProp("dummyLabel", labels[index - 1])
            atom.SetAtomMapNum(0)
    return Chem.MolToCXSmiles(molecule)


def compare(gold_text, predicted_text, *, prediction_format="native"):
    gold = parse_structure(gold_text)
    if prediction_format not in ("native", "bracket-r"):
        raise ValueError(f"Unknown prediction format: {prediction_format}")
    try:
        if prediction_format == "bracket-r":
            predicted_text = bracket_r_groups_to_cxsmiles(predicted_text)
        predicted = parse_structure(predicted_text)
    except StructureError:
        return {"parse_success": False, "literal_exact": False, "resolved_exact": False}
    result = {"parse_success": True, "literal_exact": gold.equivalent(predicted)}
    try:
        result["resolved_exact"] = resolve_abbreviations(gold).document.equivalent(
            resolve_abbreviations(predicted).document
        )
    except StructureError:
        result["resolved_exact"] = False
        result["resolution_failed"] = True
    return result


def aggregate(rows, *, group_by="category"):
    categories = defaultdict(list)
    for row in rows:
        value = row[group_by]
        if value is not None:
            categories[value].append(row)
    return {
        name: {
            "count": len(values),
            **{
                key: sum(row[key] for row in values) / len(values)
                for key in (
                    "parse_success",
                    "literal_exact",
                    "resolved_exact",
                    "terminated",
                )
            },
        }
        for name, values in categories.items()
    }
