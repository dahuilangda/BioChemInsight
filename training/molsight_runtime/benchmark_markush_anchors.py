from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from rdkit import Chem, rdBase
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark_markush_positions import coordinate_variants, load_examples


def anchor_features(molecule: Chem.Mol, coords: np.ndarray, edges: np.ndarray):
    scale = float(np.median(np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid bond scale")
    coords = coords / scale
    rings = [
        cv2.convexHull(coords[list(ring)].astype(np.float32))
        for ring in molecule.GetRingInfo().AtomRings()
    ]
    topology = np.asarray([
        (atom.IsInRing(), atom.GetIsAromatic(), atom.GetDegree(), atom.GetAtomicNum() == 6)
        for atom in molecule.GetAtoms()
    ])
    indices = np.flatnonzero(topology[:, 2] == 1)
    features = []
    for index in indices:
        point = tuple(coords[index])
        inside = max((cv2.pointPolygonTest(hull, point, True) for hull in rings), default=-10.0)
        neighbor = molecule.GetAtomWithIdx(int(index)).GetNeighbors()[0].GetIdx()
        bond_length = np.linalg.norm(coords[index] - coords[neighbor])
        features.append((inside, bond_length, topology[index, 3], topology[neighbor, 0]))
    return coords, topology, indices, np.asarray(features).reshape(-1, 4)


def load_graphs(path: Path, *, jitter: float = 0):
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
            edges = np.asarray([edge[:2] for edge in row["bonds"]])
            accepted = {item["anchor"]: set(item["allowed"]) for item in row["position_targets"]}
            unknown = {anchor for anchor, _ in row["positions"]} - accepted.keys()
            lengths = np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)
            for variant in coordinate_variants(coords, float(np.median(lengths)), jitter, rng):
                xy, topology, indices, features = anchor_features(molecule, variant, edges)
                yield row["source_id"], xy, topology, indices, features, accepted, unknown


def fit(features: np.ndarray, targets: np.ndarray):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(features, targets)


def fit_detector(train_path: Path, *, jitter: float = 0):
    samples = []
    labels = []
    for _, _, _, indices, features, accepted, unknown in load_graphs(train_path, jitter=jitter):
        known = ~np.isin(indices, list(unknown))
        samples.append(features[known])
        labels.append(np.isin(indices[known], list(accepted)))
    return fit(np.concatenate(samples), np.concatenate(labels))


def evaluate(split: Path, negatives: Path | None = None) -> dict:
    train_path = split / "train.jsonl"
    detector = fit_detector(train_path)
    train = load_examples(train_path)
    member = fit(np.concatenate([r[2] for r in train]), np.concatenate([r[3] for r in train]))
    totals = Counter()
    rows = []
    for identifier, coords, topology, indices, features, accepted, unknown in load_graphs(split / "validation.jsonl"):
        predicted = indices[detector.predict(features)] if len(indices) else indices
        eligible = np.flatnonzero(~np.isin(np.arange(len(coords)), predicted))
        exact = []
        for index in predicted:
            if index not in accepted or len(eligible) == 0:
                continue
            radii = np.linalg.norm(coords[eligible] - coords[index], axis=1)
            features = np.column_stack((radii, radii - radii.min(), topology[eligible]))
            if set(eligible[member.predict(features)]) == accepted[index]:
                exact.append(int(index))
        evaluated = set(map(int, predicted)) - unknown
        totals.update(
            images=1,
            gold_anchors=len(accepted),
            detected_anchors=len(evaluated),
            correct_anchors=len(evaluated & accepted.keys()),
            exact_sets=len(exact),
            complete_images=int(set(exact) == evaluated == accepted.keys()),
            unscored_detections=len(predicted) - len(evaluated),
        )
        rows.append({"source_id": identifier, "gold": sorted(accepted), "detected": sorted(evaluated), "exact": exact})
    result = {"totals": totals, "rows": rows}
    if negatives is not None:
        negative_rows = []
        for identifier, _, _, indices, features, accepted, unknown in load_graphs(negatives):
            if accepted or unknown:
                raise ValueError(f"Negative example has position annotations: {identifier}")
            detected = indices[detector.predict(features)] if len(indices) else indices
            negative_rows.append({"source_id": identifier, "detected": detected.tolist()})
        result["negatives"] = {
            "images": len(negative_rows),
            "images_with_detection": sum(bool(row["detected"]) for row in negative_rows),
            "detections": sum(len(row["detected"]) for row in negative_rows),
            "rows": negative_rows,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("split", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--negatives", type=Path)
    args = parser.parse_args()
    result = evaluate(args.split, args.negatives)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["totals"]))


if __name__ == "__main__":
    main()
