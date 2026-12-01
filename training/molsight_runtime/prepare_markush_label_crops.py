from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from rdkit import Chem, rdBase

from score_predicted_markush_anchors import read_rows


def normalize(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split()).replace("′", "'").replace("’", "'")


def crops(row: dict, cells: list[dict]) -> list[dict]:
    params = Chem.SmilesParserParams()
    params.removeHs = False
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(row["cxsmiles"], params)
    coords = np.asarray(row["normalized_image_coords"])
    if molecule is None or molecule.GetNumAtoms() != len(coords):
        raise ValueError(f"Atom count differs for {row['source_id']}")
    with Image.open(row["image_path"]) as image:
        dims = np.asarray(image.size)
    edges = np.array([edge[:2] for edge in row["bonds"]])
    pixels = coords * dims
    scale = float(np.median(np.linalg.norm(pixels[edges[:, 0]] - pixels[edges[:, 1]], axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        return []
    labels = {
        atom.GetIdx(): normalize(atom.GetProp("atomLabel"))
        for atom in molecule.GetAtoms()
        if atom.GetAtomicNum() == 0 and atom.HasProp("atomLabel")
    }
    label_counts = Counter(labels.values())
    boxes = {}
    for cell in cells:
        token = normalize(cell["text"])
        box = np.array(cell["bbox"]).reshape(2, 2)
        if np.isfinite(box).all() and (box >= 0).all() and (box <= 1).all() and (box[0] < box[1]).all():
            boxes.setdefault(token, []).append(box)
    results = []
    for index, label in labels.items():
        candidates = boxes.get(label, [])
        if not label or label_counts[label] != 1 or len(candidates) != 1:
            continue
        bbox = candidates[0]
        distance = float(np.linalg.norm((bbox.mean(axis=0) - coords[index]) * dims))
        if distance > 0.35 * scale:
            continue
        results.append({
            "source_id": row["source_id"],
            "image_path": row["image_path"],
            "image_sha256": row["image_sha256"],
            "base_graph_sha256": row["base_graph_sha256"],
            "atom_index": index,
            "label": label,
            "bbox": bbox.flatten().tolist(),
            "center_distance_in_bond_lengths": distance / scale,
        })
    return results


def prepare(split: Path, raw: Path, output: Path) -> dict:
    selected = {}
    for subset in ("train", "validation"):
        for row in read_rows(split / f"{subset}.jsonl"):
            identifier = int(row["source_id"])
            if identifier in selected:
                raise ValueError(f"Duplicate source ID: {identifier}")
            selected[identifier] = (subset, row)
    matched = set()
    manifests = {"train": [], "validation": []}
    for path in sorted(raw.glob("train-*.parquet")):
        batches = pq.ParquetFile(path).iter_batches(columns=["id", "cells"])
        for batch in batches:
            for index, identifier in enumerate(batch.column("id").to_pylist()):
                if identifier not in selected:
                    continue
                if identifier in matched:
                    raise ValueError(f"Repeated source record: {identifier}")
                matched.add(identifier)
                subset, row = selected[identifier]
                manifests[subset].extend(crops(row, batch.column("cells")[index].as_py()))
    if matched != selected.keys():
        raise ValueError("Source shards do not cover the requested label rows")
    output.mkdir()
    summary = {}
    for subset, items in manifests.items():
        with (output / f"{subset}.jsonl").open("x", encoding="utf-8") as stream:
            for item in items:
                print(json.dumps(item), file=stream)
        summary[subset] = {
            "crops": len(items),
            "images": len({item["source_id"] for item in items}),
            "labels": len({item["label"] for item in items}),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("split", "raw", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = prepare(args.split, args.raw, args.output)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
