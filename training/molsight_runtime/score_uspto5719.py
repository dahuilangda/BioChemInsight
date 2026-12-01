import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

from glyph.ocsr.eval import (
    USPTO_BENCHMARK_TOTAL_ROWS,
    canonical_smiles,
    chirality_canonical_smiles,
    graph_canonical_smiles,
    load_uspto_benchmark,
)
from glyph.ocsr.full_eval import benchmark_label_rows, grade_uspto_predictions
from glyph.ocsr.postprocess import postprocess_smiles
from rdkit import rdBase


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_predictions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def compare_pairs(labels: list[dict], local: list[str | None], glyph: list[str | None]) -> dict:
    comparisons = {}
    outcomes = {
        (True, True): "both_correct",
        (True, False): "molnextr_only",
        (False, True): "ocsrglyph_only",
        (False, False): "neither",
    }
    for name, normalize in (
        ("full_stereo", canonical_smiles),
        ("chirality_kept", chirality_canonical_smiles),
        ("graph", graph_canonical_smiles),
    ):
        totals = dict.fromkeys(outcomes.values(), 0)
        for label, left, right in zip(labels, local, glyph, strict=True):
            expected = normalize(label["smiles"])
            left_matches = expected is not None and normalize(left) == expected
            right_matches = expected is not None and normalize(right) == expected
            totals[outcomes[left_matches, right_matches]] += 1
        comparisons[name] = totals
    return comparisons


def score(benchmark: Path, molnextr: Path, ocsrglyph: Path) -> dict:
    references = load_uspto_benchmark(benchmark)
    labels = benchmark_label_rows(references)
    if (
        len(references) != USPTO_BENCHMARK_TOTAL_ROWS
        or len({row["id"] for row in references}) != len(references)
        or any(not row["image_bytes"] for row in references)
    ):
        raise ValueError("Expected the full USPTO-OCSR-5719 image panel")
    local_rows = read_predictions(molnextr)
    glyph_rows = read_predictions(ocsrglyph)
    if len(local_rows) != len(references) or len(glyph_rows) != len(references):
        raise ValueError("Incomplete USPTO predictions")
    local_smiles = []
    glyph_smiles = []
    for reference, label, local, glyph in zip(references, labels, local_rows, glyph_rows, strict=True):
        if (
            local["id"] != reference["id"]
            or local["gold"] != reference["smiles"]
            or local["image_sha256"] != sha256(reference["image_bytes"]).hexdigest()
        ):
            raise ValueError(f"MolNexTR record differs from benchmark: {reference['id']}")
        if (
            glyph["image_id"] != label["image_id"]
            or glyph["source_of_label"] != label["source_of_label"]
            or glyph["gt"] != label["smiles"]
        ):
            raise ValueError(f"OCSRGlyph record differs from benchmark: {reference['id']}")
        local_smiles.append(postprocess_smiles(local["prediction"]))
        glyph_smiles.append(glyph["pred"])
    tetrahedral = [
        index for index, label in enumerate(labels) if "@" in (label["smiles"] or "")
    ]
    return {
        "benchmark_sha256": digest(benchmark),
        "molnextr_predictions_sha256": digest(molnextr),
        "ocsrglyph_predictions_sha256": digest(ocsrglyph),
        "rdkit": rdBase.rdkitVersion,
        "molnextr": grade_uspto_predictions(labels, local_smiles),
        "ocsrglyph": grade_uspto_predictions(labels, glyph_smiles),
        "paired_full_5719": compare_pairs(labels, local_smiles, glyph_smiles),
        "paired_reference_atom_stereo": {
            "records": len(tetrahedral),
            **compare_pairs(
                [labels[index] for index in tetrahedral],
                [local_smiles[index] for index in tetrahedral],
                [glyph_smiles[index] for index in tetrahedral],
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score matched predictions on USPTO-OCSR-5719.")
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--molnextr", type=Path, required=True)
    parser.add_argument("--ocsrglyph", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score(args.benchmark, args.molnextr, args.ocsrglyph), indent=2))


if __name__ == "__main__":
    main()
