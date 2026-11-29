from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from rdkit import Chem, rdBase
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def coordinate_variants(coords: np.ndarray, scale: float, jitter: float, rng: np.random.Generator):
    yield coords
    if jitter:
        for _ in range(4):
            yield coords + rng.normal(0, jitter * scale, coords.shape)


def load_examples(
    path: Path, anchor_offset: tuple[float, float] = (0, 0), *, jitter: float = 0,
) -> list[tuple[str, int, np.ndarray, np.ndarray]]:
    examples = []
    rng = np.random.default_rng(42)
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.parseName = False
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            with Image.open(row["image_path"]) as image:
                coords = np.asarray(row["normalized_image_coords"]) * np.asarray(image.size)
            with rdBase.BlockLogs():
                molecule = Chem.MolFromSmiles(row["cxsmiles"], params)
            if molecule is None or molecule.GetNumAtoms() != len(coords):
                raise ValueError(f"Atom graph differs for {row['source_id']}")
            pairs = np.asarray([edge[:2] for edge in row["bonds"]])
            scale = np.median(np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid bond scale for {row['source_id']}")
            eligible = np.asarray(row["eligible_atoms"])
            atoms = [molecule.GetAtomWithIdx(int(i)) for i in eligible]
            topology = np.asarray([
                (atom.IsInRing(), atom.GetIsAromatic(), atom.GetDegree(), atom.GetAtomicNum() == 6)
                for atom in atoms
            ])
            for variant in coordinate_variants(coords, scale, jitter, rng):
                for target in row["position_targets"]:
                    anchor = target["anchor"]
                    relative = (variant[eligible] - variant[anchor]) / scale
                    radii = np.linalg.norm(relative - anchor_offset, axis=1)
                    features = np.column_stack((radii, radii - radii.min(), topology))
                    expected = np.isin(eligible, target["allowed"])
                    examples.append((row["source_id"], anchor, features, expected))
    return examples


def evaluate(train: list, validation: list) -> dict:
    feature_sets = {"learned": slice(None), "coordinates_only": slice(0, 2), "topology_only": slice(2, None)}
    train_features = np.concatenate([row[2] for row in train])
    train_targets = np.concatenate([row[3] for row in train])
    models = {
        key: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
            train_features[:, columns], train_targets
        )
        for key, columns in feature_sets.items()
    }
    totals = {key: Counter() for key in (*feature_sets, "nearest_known_size", "learned_known_size")}
    rows = []
    for identifier, anchor, features, expected in validation:
        probabilities = {
            key: model.predict_proba(features[:, feature_sets[key]])[:, 1]
            for key, model in models.items()
        }
        size = int(expected.sum())
        nearest = np.argsort(features[:, 0], kind="stable")[:size]
        ranked = np.argsort(-probabilities["learned"], kind="stable")[:size]
        methods = {
            "nearest_known_size": np.isin(np.arange(len(expected)), nearest),
            **{key: values >= 0.5 for key, values in probabilities.items()},
            "learned_known_size": np.isin(np.arange(len(expected)), ranked),
        }
        result = {}
        for key, predicted in methods.items():
            hits = int(np.count_nonzero(expected & predicted))
            exact = np.array_equal(expected, predicted)
            totals[key].update(exact=int(exact), hits=hits, predicted=int(predicted.sum()), gold=size)
            result[key] = {"exact": exact, "hits": hits, "size": int(predicted.sum())}
        rows.append({"source_id": identifier, "anchor": anchor, "gold_size": size, "methods": result})
    return {
        "train_positions": len(train),
        "validation_positions": len(validation),
        "totals": totals,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("split", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--anchor-offset", nargs=2, type=float, default=(0, 0))
    args = parser.parse_args()
    train = load_examples(args.split / "train.jsonl")
    validation = load_examples(args.split / "validation.jsonl", tuple(args.anchor_offset))
    result = evaluate(train, validation)
    result["validation_anchor_offset_bond_lengths"] = args.anchor_offset
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["totals"]))


if __name__ == "__main__":
    main()
