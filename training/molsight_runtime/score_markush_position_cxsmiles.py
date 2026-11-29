from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

from rdkit import Chem, rdBase

from molsight.benchmark_formats import compare
from score_markush_images import indexed
from score_predicted_markush_anchors import atom_pairs, read_rows


NUMBERED_DUMMY = re.compile(r"\[(\d+)\*\]")


def serialize(molecule: Chem.Mol, positions: dict[str, list[int]]) -> str:
    params = Chem.SmilesWriteParams()
    text = Chem.MolToCXSmiles(molecule, params, flags=Chem.CXSmilesFields.CX_ATOM_LABELS)
    if not positions:
        return text
    Chem.MolToSmiles(molecule, params)
    order = ast.literal_eval(molecule.GetProp("_smilesAtomOutputOrder"))
    reverse = {old: new for new, old in enumerate(order)}
    records = []
    for anchor, allowed in positions.items():
        atom = int(anchor)
        if not allowed or molecule.GetAtomWithIdx(atom).GetDegree() != 1:
            continue
        candidates = ".".join(map(str, sorted(reverse[index] for index in allowed)))
        records.append(f"m:{reverse[atom]}:{candidates}")
    if not records:
        return text
    prefix = text[:-1] + "," if text.endswith("|") else text + " |"
    return prefix + ",".join(records) + "|"


def evaluate(panel: list[dict], predictions: list[dict], scores: dict) -> dict:
    decoded = indexed(predictions, "id")
    predicted_sets = indexed(scores["rows"], "id")
    references = indexed(panel, "source_id")
    if references.keys() != decoded.keys() or references.keys() != predicted_sets.keys():
        raise ValueError("Panel, predictions and position scores disagree on IDs")
    totals = Counter()
    rows = []
    for identifier, reference in references.items():
        record = decoded[identifier]
        if record["image_sha256"] != reference["image_sha256"]:
            raise ValueError(f"Image differs for {identifier}")
        prediction = record["prediction"]
        emissions = {"original": prediction["smiles"] or ""}
        with rdBase.BlockLogs():
            molecule = Chem.MolFromMolBlock(prediction["molfile"], removeHs=False) if prediction["molfile"] else None
        edges = {tuple(sorted(bond["endpoint_atoms"])) for bond in prediction["bonds"]}
        if molecule is not None and molecule.GetNumAtoms() == len(prediction["atoms"]) and edges == atom_pairs(molecule):
            for atom, source in zip(molecule.GetAtoms(), prediction["atoms"], strict=True):
                match = NUMBERED_DUMMY.fullmatch(source["atom_symbol"])
                if match and atom.GetAtomicNum() == 0:
                    atom.SetIsotope(0)
                    atom.SetProp("atomLabel", f"R{int(match[1])}")
            emissions["labels"] = serialize(molecule, {})
            emissions["labels_and_positions"] = serialize(molecule, predicted_sets[identifier]["detected"])
        else:
            emissions["labels"] = emissions["labels_and_positions"] = emissions["original"]
        outcomes = {}
        for name, text in emissions.items():
            exact = compare(reference["cxsmiles"], text)["literal_exact"]
            totals[name] += int(exact)
            outcomes[name] = {"prediction": text, "strict_exact": exact}
        rows.append({"id": identifier, "has_position": bool(reference["positions"]), "outcomes": outcomes})
    return {"count": len(rows), "strict_exact": dict(totals), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("positive", "negative", "predictions", "scores", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = evaluate(
        read_rows(args.positive) + read_rows(args.negative), read_rows(args.predictions),
        json.loads(args.scores.read_text(encoding="utf-8")),
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["strict_exact"]))


if __name__ == "__main__":
    main()
