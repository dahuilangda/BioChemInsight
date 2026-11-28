import argparse
import json
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

from rdkit import Chem, rdBase

from repeat_boundaries import RepeatBoundaryRanker, rank_repeat_cut_candidates


def rank_predictions(
    lines: Iterable[str], limit: int, ranker: RepeatBoundaryRanker | None = None
) -> Iterator[dict]:
    for line in lines:
        row = json.loads(line)
        result = {"id": row["id"], "candidates": []}
        molblock = row.get("molfile")
        if not molblock:
            yield {**result, "error": "missing_molfile"}
            continue
        with rdBase.BlockLogs():
            molecule = Chem.MolFromMolBlock(molblock, removeHs=False)
        if molecule is None:
            yield {**result, "error": "invalid_molfile"}
            continue
        atoms = row.get("atoms") or []
        scores = [atom.get("repeat_membership_score") for atom in atoms]
        try:
            ranked = rank_repeat_cut_candidates(molecule, scores, limit=limit, ranker=ranker)
        except (TypeError, ValueError) as error:
            yield {**result, "error": str(error)}
        else:
            result["candidates"] = [
                {("score" if ranker else "contrast"): score, "atoms": indices} for score, indices in ranked
            ]
            yield result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rank repeat groups in MolScribe prediction JSONL read from stdin."
    )
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--ranker", type=Path, help="Fitted ranking parameters in JSON")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    ranker = None
    if args.ranker is not None:
        try:
            ranker = RepeatBoundaryRanker.from_parameters(json.loads(args.ranker.read_text()))
        except (KeyError, OSError, TypeError, ValueError) as error:
            parser.error(f"Invalid ranking file: {error}")
    for row in rank_predictions(sys.stdin, args.limit, ranker):
        print(json.dumps(row, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
