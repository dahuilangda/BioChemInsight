from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from PIL import Image
from rdkit import Chem, rdBase

from benchmark_markush_anchors import anchor_features, fit_detector, fit, load_examples
from score_markush_images import base_graph, file_hash, indexed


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


def graph_matches(prediction: Chem.Mol, target_text: str) -> tuple[tuple[int, ...], ...]:
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.parseName = False
    with rdBase.BlockLogs():
        target = Chem.MolFromSmiles(target_text, params)
    if target is None or target.GetNumAtoms() != prediction.GetNumAtoms():
        return ()
    if target.GetNumBonds() != prediction.GetNumBonds():
        return ()
    matches = normalize_graph(target).GetSubstructMatches(
        normalize_graph(prediction), uniquify=False, maxMatches=4097
    )
    return matches if len(matches) <= 4096 else ()


def match_atoms(prediction: Chem.Mol, coords: np.ndarray, row: dict) -> tuple[int, ...]:
    matches = graph_matches(prediction, row["cxsmiles"])
    if not matches:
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


def refine_pose(coords: np.ndarray, edges: np.ndarray, image: np.ndarray, *, ink: bool) -> np.ndarray:
    gray = np.min(image, axis=2)
    ink_y, ink_x = np.nonzero(gray < 255)
    if not len(ink_x):
        return coords * np.asarray(image.shape[:2][::-1])
    low = np.array([ink_x.min(), ink_y.min()])
    high = np.array([ink_x.max(), ink_y.max()])
    initial = coords * (high - low + 11) + low - 5
    if not ink:
        return initial
    distance = cv2.distanceTransform((gray >= 230).astype(np.uint8), cv2.DIST_L2, 5)
    scale = float(np.median(np.linalg.norm(np.diff(initial[edges], axis=1)[:, 0], axis=1)))
    if scale <= 0 or not np.isfinite(scale):
        return initial
    fractions = np.array([0.28, 0.42, 0.58, 0.72])[None, :, None]
    def residual(offset: np.ndarray) -> np.ndarray:
        nodes = initial + offset.reshape(-1, 2) * scale
        start, end = nodes[edges].transpose(1, 0, 2)
        points = start[:, None] * (1 - fractions) + end[:, None] * fractions
        values = map_coordinates(
            distance, points.reshape(-1, 2).T[::-1], order=1, mode="constant", cval=scale
        )
        return np.concatenate((values / scale, offset * 0.6))

    result = least_squares(
        residual, np.zeros(initial.size), bounds=(-0.3, 0.3),
        loss="soft_l1", f_scale=0.15, max_nfev=12,
    )
    return initial + result.x.reshape(-1, 2) * scale


def spatial_coordinates(prediction: dict, image_path: str, atom_count: int) -> np.ndarray:
    source = prediction.get("source_pose")
    if source is None or source.get("frame") != "source_image_pixels":
        raise ValueError(f"Unavailable source pose for {image_path}")
    if source["atom_index_space"] != "decoded_graph":
        raise ValueError(f"Unexpected source pose atom order for {image_path}")
    rgb = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (source["height"], source["width"]):
        raise ValueError(f"Source pose dimensions differ for {image_path}")
    if hashlib.sha256(rgb.tobytes()).hexdigest() != source["rgb_sha256"]:
        raise ValueError(f"Source pose image hash differs for {image_path}")
    if [atom["atom_index"] for atom in source["atoms"]] != list(range(atom_count)):
        raise ValueError(f"Source pose atom indices differ for {image_path}")
    coords = np.asarray([(atom["x"], atom["y"]) for atom in source["atoms"]])
    if not np.isfinite(coords).all():
        raise ValueError(f"Nonfinite source pose for {image_path}")
    return coords


def decode_members(
    molecule: Chem.Mol, eligible: np.ndarray, scores: np.ndarray, mode: str
) -> list[int]:
    independent = eligible[scores > 0].tolist()
    if mode == "independent":
        return independent
    score_by_atom = dict(zip(eligible.tolist(), scores.tolist(), strict=True))
    rings = [
        sorted(ring) for ring in molecule.GetRingInfo().AtomRings()
        if set(ring).issubset(score_by_atom)
    ]
    if not rings:
        return independent
    def mean_score(ring: list[int]) -> float:
        return sum(score_by_atom[atom] for atom in ring) / len(ring)

    chosen = max(rings, key=mean_score)
    return chosen if mean_score(chosen) > 0 else independent


def run(
    split: Path, negatives: Path, predictions: Path, *,
    reference_coordinates: str = "none", pose: str = "decoded", train_jitter: float = 0,
    training: Path | None = None, membership_training: Path | None = None,
    member_decode: str = "independent",
    evaluation: Path | None = None, position_gate: str = "none", spatial_weight: float = 0.5,
) -> dict:
    references = {
        "positive": indexed(read_rows(evaluation or split / "validation.jsonl"), "source_id"),
        "negative": indexed(read_rows(negatives), "source_id"),
    }
    train_path = training if training is not None else split / "train.jsonl"
    member_path = membership_training or train_path
    training_rows = [row for path in {train_path, member_path} for row in read_rows(path)]
    for key in ("image_sha256", "base_graph_sha256"):
        panel_values = {
            row[key] for panel in references.values() for row in panel.values() if key in row
        }
        if any(row[key] in panel_values for row in training_rows):
            raise ValueError(f"Training and evaluation overlap by {key}")
    detector = fit_detector(train_path, jitter=train_jitter)
    train = load_examples(member_path, jitter=train_jitter)
    members = fit(np.concatenate([r[2] for r in train]), np.concatenate([r[3] for r in train]))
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
            structural_matches = ()
            coordinate_errors = None
            pose_usable = False
            if graph_available and edges:
                with Image.open(row["image_path"]) as image:
                    dims = np.asarray(image.size)
                    raster = np.asarray(image.convert("RGB")) if pose in ("crop", "ink", "blend") else None
                edge_array = np.asarray(sorted(edges))
                decoded_coords = np.asarray([(atom["x"], atom["y"]) for atom in pred["atoms"]])
                coords = decoded_coords * dims
                if raster is not None:
                    coords = refine_pose(decoded_coords, edge_array, raster, ink=pose == "ink")
                if pose in ("spatial", "blend"):
                    spatial = spatial_coordinates(pred, row["image_path"], len(decoded_coords))
                    coords = spatial if pose == "spatial" else (1 - spatial_weight) * coords + spatial_weight * spatial
                if exact_graph and cohort == "positive":
                    if "normalized_image_coords" in row:
                        mapping = match_atoms(mol, decoded_coords, row)
                    else:
                        structural_matches = graph_matches(mol, row["cxsmiles"])
                if mapping:
                    reference = np.asarray(row["normalized_image_coords"])[list(mapping)] * dims
                    anchors = {anchor for anchor, _ in row["positions"]}
                    is_anchor = np.isin(mapping, list(anchors))
                    lengths = np.linalg.norm(reference[edge_array[:, 0]] - reference[edge_array[:, 1]], axis=1)
                    scale = float(np.median(lengths))
                    if scale > 0 and np.isfinite(scale):
                        error = np.linalg.norm(coords - reference, axis=1) / scale
                        coordinate_errors = {"anchor": error[is_anchor].tolist(), "other": error[~is_anchor].tolist()}
                if reference_coordinates != "none" and mapping:
                    if reference_coordinates == "all":
                        coords = reference
                    else:
                        mask = is_anchor if reference_coordinates == "anchors" else ~is_anchor
                        coords[mask] = reference[mask]
                lengths = np.linalg.norm(coords[edge_array[:, 0]] - coords[edge_array[:, 1]], axis=1)
                pose_usable = bool(np.isfinite(lengths).all() and np.median(lengths) > 0)
                if pose_usable:
                    coords, topology, indices, features = anchor_features(mol, coords, edge_array)
                    anchors = indices[detector.predict(features)] if len(indices) else indices
                    eligible = np.flatnonzero(~np.isin(np.arange(len(coords)), anchors))
                    for anchor in anchors:
                        radii = np.linalg.norm(coords[eligible] - coords[anchor], axis=1)
                        features = np.column_stack((radii, radii - radii.min(), topology[eligible]))
                        allowed = decode_members(mol, eligible, members.decision_function(features), member_decode)
                        if position_gate != "none" and not allowed:
                            continue
                        if position_gate == "inside" and len(allowed) >= 3:
                            hull = cv2.convexHull(coords[allowed].astype(np.float32))
                            distance = cv2.pointPolygonTest(hull, tuple(coords[anchor]), True)
                            if distance < 0:
                                continue
                        detected[int(anchor)] = allowed
            expected = {item["anchor"]: set(item["allowed"]) for item in row["position_targets"]}
            if structural_matches:
                def score_mapping(candidate: tuple[int, ...]) -> tuple[int, int]:
                    exact = sum(
                        expected.get(candidate[anchor]) == {candidate[index] for index in allowed}
                        for anchor, allowed in detected.items()
                    )
                    correct = sum(candidate[anchor] in expected for anchor in detected)
                    return exact, correct

                mapping = max(structural_matches, key=score_mapping)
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
                usable_pose=int(pose_usable),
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
                "indexed_graph_available": graph_available, "usable_pose": pose_usable, "detected": detected,
                "atom_mapping": mapping,
                "correct_anchors": sorted(scored.keys() & expected.keys()),
                "exact_sets": correct_sets,
                "coordinate_errors": coordinate_errors,
            })
    return {
        "reference_coordinates": reference_coordinates,
        "pose": pose,
        "spatial_weight": spatial_weight if pose == "blend" else None,
        "train_jitter": train_jitter,
        "member_decode": member_decode,
        "position_gate": position_gate,
        "training_sha256": {"detector": file_hash(train_path), "membership": file_hash(member_path)},
        "totals": totals,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("split", "negatives", "predictions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--reference-coordinates", nargs="?", const="all", default="none",
        choices=("none", "all", "anchors", "other"),
    )
    parser.add_argument("--pose", choices=("decoded", "crop", "ink", "spatial", "blend"), default="decoded")
    parser.add_argument("--train-jitter", type=float, default=0)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--membership-training", type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--member-decode", choices=("independent", "ring"), default="independent")
    parser.add_argument("--position-gate", choices=("none", "nonempty", "inside"), default="none")
    parser.add_argument("--spatial-weight", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.spatial_weight <= 1:
        parser.error("--spatial-weight must be between zero and one")
    if not np.isfinite(args.train_jitter) or args.train_jitter < 0:
        parser.error("--train-jitter must be nonnegative and finite")
    result = run(
        args.split, args.negatives, args.predictions,
        reference_coordinates=args.reference_coordinates, pose=args.pose, train_jitter=args.train_jitter,
        training=args.training, membership_training=args.membership_training,
        member_decode=args.member_decode, evaluation=args.evaluation, position_gate=args.position_gate,
        spatial_weight=args.spatial_weight,
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["totals"]))


if __name__ == "__main__":
    main()
