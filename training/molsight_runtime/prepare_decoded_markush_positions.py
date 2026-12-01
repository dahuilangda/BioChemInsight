from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from rdkit import Chem, rdBase

from score_markush_images import base_graph, indexed
from score_predicted_markush_anchors import atom_pairs, match_atoms, read_rows, refine_pose


def prepare(source: Path, predictions: Path, output: Path) -> dict:
    targets = indexed(read_rows(source), "source_id")
    decoded = indexed(read_rows(predictions), "id")
    if targets.keys() != decoded.keys():
        raise ValueError("Decoded training IDs differ from source IDs")
    counts = Counter()
    output.mkdir()
    with (
        (output / "matched_clean.jsonl").open("x", encoding="utf-8") as clean,
        (output / "matched_decoded.jsonl").open("x", encoding="utf-8") as predicted,
    ):
        for identifier, row in targets.items():
            result = decoded[identifier]
            if row["image_sha256"] != result["image_sha256"]:
                raise ValueError(f"Image hash differs for {identifier}")
            pred = result["prediction"]
            graph = base_graph(row["cxsmiles"])
            if graph is None or graph != base_graph(pred["smiles"] or ""):
                counts["base_mismatch"] += 1
                continue
            with rdBase.BlockLogs():
                molecule = Chem.MolFromMolBlock(pred["molfile"], removeHs=False) if pred["molfile"] else None
            edges = {tuple(sorted(bond["endpoint_atoms"])) for bond in pred["bonds"]}
            if molecule is None or molecule.GetNumAtoms() != len(pred["atoms"]) or not edges or edges != atom_pairs(molecule):
                counts["unavailable_indexed_graph"] += 1
                continue
            coords = np.asarray([(atom["x"], atom["y"]) for atom in pred["atoms"]])
            mapping = match_atoms(molecule, coords, row)
            if not mapping:
                counts["unmapped"] += 1
                continue
            with Image.open(row["image_path"]) as image:
                raster = np.asarray(image.convert("RGB"))
                dims = np.asarray(image.size)
            if not np.isfinite(coords).all():
                raise ValueError(f"Nonfinite decoder coordinates for {identifier}")
            restored = refine_pose(coords, np.asarray(sorted(edges)), raster, ink=False) / dims
            reordered = np.empty_like(restored)
            reordered[list(mapping)] = restored
            variant = {**row, "normalized_image_coords": reordered.tolist()}
            print(json.dumps(row), file=clean)
            print(json.dumps(variant), file=predicted)
            counts["matched"] += 1
            counts["positions"] += len(row["position_targets"])
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("source", "predictions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = prepare(args.source, args.predictions, args.output)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
