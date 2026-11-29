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


def load_examples(path: Path) -> list[tuple[str, int, np.ndarray, np.ndarray]]:
    examples = []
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
            for target in row["position_targets"]:
                anchor = target["anchor"]
                radii = np.linalg.norm(coords[eligible] - coords[anchor], axis=1) / scale
                features = np.column_stack((radii, radii - radii.min(), topology))
                expected = np.isin(eligible, target["allowed"])
                examples.append((row["source_id"], anchor, features, expected))
    return examples


def evaluate(train: list, validation: list) -> dict:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(np.concatenate([r[2] for r in train]), np.concatenate([r[3] for r in train]))
    totals = {key: Counter() for key in ("nearest_known_size", "learned", "learned_known_size")}
    rows = []
    for identifier, anchor, features, expected in validation:
        probability = model.predict_proba(features)[:, 1]
        size = int(expected.sum())
        nearest = np.argsort(features[:, 0], kind="stable")[:size]
        ranked = np.argsort(-probability, kind="stable")[:size]
        methods = {
            "nearest_known_size": np.isin(np.arange(len(expected)), nearest),
            "learned": probability >= 0.5,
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
    args = parser.parse_args()
    train = load_examples(args.split / "train.jsonl")
    validation = load_examples(args.split / "validation.jsonl")
    result = evaluate(train, validation)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["totals"]))


if __name__ == "__main__":
    main()
