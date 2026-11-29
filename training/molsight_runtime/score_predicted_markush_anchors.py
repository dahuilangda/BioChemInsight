from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from rdkit import Chem, rdBase

from benchmark_markush_anchors import anchor_features, fit_detector, fit, load_examples
from score_markush_images import base_graph, indexed


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def atom_pairs(molecule: Chem.Mol) -> set[tuple[int, int]]:
    return {
        tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
        for bond in molecule.GetBonds()
    }


def normalize_graph(molecule: Chem.Mol) -> Chem.Mol:
    graph = Chem.Mol(molecule)
    Chem.RemoveStereochemistry(graph)
    for atom in graph.GetAtoms():
        atom.SetAtomMapNum(0)
        if atom.GetAtomicNum() == 0:
            atom.SetIsotope(0)
    return graph


def match_atoms(prediction: Chem.Mol, coords: np.ndarray, row: dict) -> tuple[int, ...]:
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.parseName = False
    with rdBase.BlockLogs():
        target = Chem.MolFromSmiles(row["cxsmiles"], params)
    if target is None or target.GetNumAtoms() != prediction.GetNumAtoms():
        return ()
    if target.GetNumBonds() != prediction.GetNumBonds():
        return ()
    matches = normalize_graph(target).GetSubstructMatches(
        normalize_graph(prediction), uniquify=False, maxMatches=4097
    )
    if not matches or len(matches) > 4096:
        return ()
    reference = np.asarray(row["normalized_image_coords"])
    def unit_box(points: np.ndarray) -> np.ndarray:
        span = np.ptp(points, axis=0)
        return (points - points.mean(axis=0)) / np.where(span > 0, span, 1)

    reference = unit_box(reference)
    normalized = unit_box(coords)
    return min(
        matches,
        key=lambda mapping: float(np.square(reference[list(mapping)] - normalized).sum()),
    )


def run(
    split: Path, negatives: Path, predictions: Path, *, reference_coordinates: bool = False
) -> dict:
    detector = fit_detector(split / "train.jsonl")
    train = load_examples(split / "train.jsonl")
    members = fit(np.concatenate([r[2] for r in train]), np.concatenate([r[3] for r in train]))
    references = {
        "positive": indexed(read_rows(split / "validation.jsonl"), "source_id"),
        "negative": indexed(read_rows(negatives), "source_id"),
    }
    decoded = indexed(read_rows(predictions), "id")
    if decoded.keys() != references["positive"].keys() | references["negative"].keys():
        raise ValueError("Predictions differ from the reference panel IDs")
    totals = {key: Counter() for key in references}
    rows = []
    for cohort, panel in references.items():
        for identifier, row in panel.items():
            record = decoded[identifier]
            if record["image_sha256"] != row["image_sha256"]:
                raise ValueError(f"Image hash differs for {identifier}")
            pred = record["prediction"]
            gold_base = base_graph(row["cxsmiles"])
            exact_graph = gold_base is not None and gold_base == base_graph(pred["smiles"] or "")
            with rdBase.BlockLogs():
                mol = Chem.MolFromMolBlock(pred["molfile"], removeHs=False) if pred["molfile"] else None
            edges = {tuple(sorted(bond["endpoint_atoms"])) for bond in pred["bonds"]}
            graph_available = mol is not None and mol.GetNumAtoms() == len(pred["atoms"]) and edges == atom_pairs(mol)
            detected = {}
            mapping = ()
            if graph_available and edges:
                with Image.open(row["image_path"]) as image:
                    dims = np.asarray(image.size)
                coords = np.asarray([(atom["x"], atom["y"]) for atom in pred["atoms"]]) * dims
                if exact_graph and cohort == "positive":
                    mapping = match_atoms(mol, coords, row)
                if reference_coordinates and mapping:
                    coords = np.asarray(row["normalized_image_coords"])[list(mapping)] * dims
                coords, topology, indices, features = anchor_features(mol, coords, np.asarray(sorted(edges)))
                anchors = indices[detector.predict(features)] if len(indices) else indices
                eligible = np.flatnonzero(~np.isin(np.arange(len(coords)), anchors))
                for anchor in anchors:
                    radii = np.linalg.norm(coords[eligible] - coords[anchor], axis=1)
                    features = np.column_stack((radii, radii - radii.min(), topology[eligible]))
                    detected[int(anchor)] = eligible[members.predict(features)].tolist()
            expected = {item["anchor"]: set(item["allowed"]) for item in row["position_targets"]}
            mapped = {
                mapping[anchor]: {mapping[index] for index in allowed}
                for anchor, allowed in detected.items()
            } if mapping else {}
            unscored = {anchor for anchor, _ in row["positions"]} - expected.keys()
            scored = {anchor: allowed for anchor, allowed in mapped.items() if anchor not in unscored}
            correct_sets = sum(scored.get(anchor) == allowed for anchor, allowed in expected.items())
            totals[cohort].update(
                images=1,
                base_exact=int(exact_graph),
                indexed_graph_available=int(graph_available),
                images_with_detection=int(bool(detected)),
                detections=len(detected),
                mapped_graphs=int(bool(mapping)),
                gold_anchors=len(expected),
                correct_anchors=len(scored.keys() & expected.keys()),
                exact_sets=correct_sets,
                exact_positive_images=int(cohort == "positive" and bool(mapping) and scored == expected),
            )
            rows.append({
                "id": identifier, "cohort": cohort, "base_exact": exact_graph,
                "indexed_graph_available": graph_available, "detected": detected,
                "atom_mapping": mapping,
                "correct_anchors": sorted(scored.keys() & expected.keys()),
                "exact_sets": correct_sets,
            })
    return {"reference_coordinates": reference_coordinates, "totals": totals, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("split", "negatives", "predictions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reference-coordinates", action="store_true")
    args = parser.parse_args()
    result = run(
        args.split, args.negatives, args.predictions,
        reference_coordinates=args.reference_coordinates,
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["totals"]))


if __name__ == "__main__":
    main()
