import argparse
import json
from pathlib import Path

from glyph.ocsr.eval import graph_canonical_smiles
from glyph.ocsr.postprocess import postprocess_smiles
from rdkit import Chem


def merge_stereochemistry(baseline: str | None, proposal: str | None) -> str | None:
    baseline = postprocess_smiles(baseline)
    proposal = postprocess_smiles(proposal)
    if baseline is None or proposal is None or baseline == proposal:
        return baseline
    if graph_canonical_smiles(baseline) != graph_canonical_smiles(proposal):
        return baseline
    reference = Chem.MolFromSmiles(baseline)
    candidate = Chem.MolFromSmiles(proposal)
    if candidate.HasSubstructMatch(reference, useChirality=True):
        return proposal
    return baseline


def merge_files(baseline: Path, proposal: Path, output: Path) -> int:
    with baseline.open(encoding="utf-8") as left, proposal.open(encoding="utf-8") as right:
        rows = []
        for index, (left_line, right_line) in enumerate(zip(left, right, strict=True)):
            base = json.loads(left_line)
            proposed = json.loads(right_line)
            if any(base[key] != proposed[key] for key in ("id", "gold", "image_sha256")):
                raise ValueError(f"Prediction identity differs at row {index}")
            rows.append(base | {"prediction": merge_stereochemistry(base["prediction"], proposed["prediction"])})
    if not rows:
        raise ValueError("Expected at least one prediction")
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge stereo predictions on identical molecular graphs.")
    for name in ("baseline", "proposal", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(merge_files(args.baseline, args.proposal, args.out))


if __name__ == "__main__":
    main()
