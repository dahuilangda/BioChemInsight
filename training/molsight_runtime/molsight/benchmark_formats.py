import re

from rdkit import Chem, rdBase

from .evaluation import compare as compare_native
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
    if prediction_format == "bracket-r":
        try:
            predicted_text = bracket_r_groups_to_cxsmiles(predicted_text)
        except StructureError:
            parse_structure(gold_text)
            return {
                "parse_success": False,
                "literal_exact": False,
                "resolved_exact": False,
            }
    elif prediction_format != "native":
        raise ValueError(f"Unknown prediction format: {prediction_format}")
    return compare_native(gold_text, predicted_text)
