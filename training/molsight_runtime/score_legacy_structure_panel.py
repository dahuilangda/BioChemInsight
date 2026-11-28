import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

from rdkit import Chem, rdBase


ALPHA_BACKBONE = Chem.MolFromSmarts(
    "[NX3,NX4+]-[CX4]-[CX3](=[OX1])-[NX3,NX4+]-[CX4]-[CX3](=[OX1])"
    "-[NX3,NX4+]-[CX4]-[CX3](=[OX1])"
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def parse(smiles: str | None) -> Chem.Mol | None:
    if not smiles:
        return None
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is not None:
        for atom in molecule.GetAtoms():
            atom.SetAtomMapNum(0)
    return molecule


def score(panel: Path, predictions: Path) -> dict:
    with panel.open(newline="", encoding="utf-8") as stream:
        references = list(csv.DictReader(stream))
    rows = json.loads(predictions.read_text(encoding="utf-8"))["pages"]
    if not references or len(references) != len(rows):
        raise ValueError("Prediction coverage differs from the reference panel")
    scores = {
        group: dict.fromkeys(("records", "parsed", "graph_exact", "stereo_exact"), 0)
        for group in ("all", "alpha_backbone", "other")
    }
    with rdBase.BlockLogs():
        for index, (reference, row) in enumerate(zip(references, rows, strict=True)):
            if row["i"] != index or row["gold"] != reference["SMILES"]:
                raise ValueError(f"Prediction identity differs at row {index}")
            expected = parse(reference["SMILES"])
            if expected is None:
                raise ValueError(f"Invalid reference structure at row {index}")
            actual = parse(row["pred"])
            group = "alpha_backbone" if expected.HasSubstructMatch(ALPHA_BACKBONE) else "other"
            stereo_exact = graph_exact = False
            if actual is not None:
                stereo_exact = Chem.MolToSmiles(expected) == Chem.MolToSmiles(actual)
                Chem.RemoveStereochemistry(expected)
                Chem.RemoveStereochemistry(actual)
                graph_exact = Chem.MolToSmiles(expected) == Chem.MolToSmiles(actual)
            for target in (scores["all"], scores[group]):
                target["records"] += 1
                target["parsed"] += actual is not None
                target["graph_exact"] += graph_exact
                target["stereo_exact"] += stereo_exact
    return {
        "panel_sha256": digest(panel),
        "predictions_sha256": digest(predictions),
        "rdkit": rdBase.rdkitVersion,
        "alpha_backbone_smarts": Chem.MolToSmarts(ALPHA_BACKBONE),
        "scores": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score legacy CSV-panel predictions for graph and stereochemical identity."
    )
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score(args.panel, args.predictions), indent=2))


if __name__ == "__main__":
    main()
