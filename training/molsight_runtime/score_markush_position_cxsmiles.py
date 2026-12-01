from __future__ import annotations

import argparse
import ast
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from rdkit import Chem, rdBase
from scipy.optimize import linear_sum_assignment
import torch

from molsight.benchmark_formats import compare
from score_markush_images import indexed
from score_predicted_markush_anchors import atom_pairs, read_rows, refine_pose
from train_markush_label_ocr import LabelReader, decode, prepare_crop


NUMBERED_DUMMY = re.compile(r"\[(\d+)\*\]")


def serialize(molecule: Chem.Mol, positions: dict[str, list[int]]) -> str:
    params = Chem.SmilesWriteParams()
    text = Chem.MolToCXSmiles(molecule, params, flags=Chem.CXSmilesFields.CX_ATOM_LABELS)
    if not positions:
        return text
    Chem.MolToSmiles(molecule, params)
    order = ast.literal_eval(molecule.GetProp("_smilesAtomOutputOrder"))
    reverse = {old: new for new, old in enumerate(order)}
    records = []
    for anchor, allowed in positions.items():
        atom = int(anchor)
        if not allowed or molecule.GetAtomWithIdx(atom).GetDegree() != 1:
            continue
        candidates = ".".join(map(str, sorted(reverse[index] for index in allowed)))
        records.append(f"m:{reverse[atom]}:{candidates}")
    if not records:
        return text
    prefix = text[:-1] + "," if text.endswith("|") else text + " |"
    return prefix + ",".join(records) + "|"


def match_text_cells(molecule: Chem.Mol, prediction: dict, image_path: Path, cells: list[dict], pattern: re.Pattern, *, fill_only: bool = False) -> int:
    labels = []
    boxes = []
    for cell in cells:
        token = unicodedata.normalize("NFKC", cell["text"]).strip()
        if pattern.fullmatch(token):
            labels.append(token)
            boxes.append(cell["bbox"])
    dummies = [
        atom.GetIdx() for atom in molecule.GetAtoms()
        if atom.GetAtomicNum() == 0 and (not fill_only or not atom.HasProp("atomLabel"))
    ]
    edges = np.asarray(sorted(atom_pairs(molecule)), dtype=int)
    if not labels or not dummies or not len(edges):
        return 0
    with Image.open(image_path) as image:
        raster = np.asarray(image.convert("RGB"))
        dims = np.asarray(image.size)
    decoded = np.asarray([(atom["x"], atom["y"]) for atom in prediction["atoms"]])
    coords = refine_pose(decoded, edges, raster, ink=False)
    lengths = np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)
    scale = float(np.median(lengths))
    if not np.isfinite(scale) or scale <= 0:
        return 0
    bounds = np.asarray(boxes).reshape(-1, 2, 2) * dims
    centers = bounds.mean(axis=1)
    delta = coords[dummies, None] - centers
    outside = np.maximum(np.abs(delta) - (bounds[:, 1] - bounds[:, 0]) / 2, 0)
    cost = (np.linalg.norm(outside, axis=-1) + 0.25 * np.linalg.norm(delta, axis=-1)) / scale
    unmatched = np.full((len(dummies), len(dummies)), 0.45)
    rows, columns = linear_sum_assignment(np.concatenate((cost, unmatched), axis=1))
    count = 0
    for row, column in zip(rows, columns, strict=True):
        if column < len(labels):
            molecule.GetAtomWithIdx(dummies[row]).SetProp("atomLabel", labels[column])
            count += 1
    return count


def predict_atom_labels(
    molecule: Chem.Mol, prediction: dict, image_path: Path, reader: LabelReader, alphabet: str,
) -> list[dict]:
    dummies = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 0]
    edges = np.asarray(sorted(atom_pairs(molecule)), dtype=int)
    if not dummies or not len(edges):
        return []
    with Image.open(image_path) as image:
        raster = np.asarray(image.convert("RGB"))
        decoded = np.asarray([(atom["x"], atom["y"]) for atom in prediction["atoms"]])
        coords = refine_pose(decoded, edges, raster, ink=False)
        scale = float(np.median(np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)))
        if not np.isfinite(scale) or scale <= 0:
            return []
        radii = np.maximum(np.asarray([0.275, 0.24]) * scale, 2)
        patches = []
        for atom in dummies:
            center = coords[atom]
            box = tuple(np.rint(np.concatenate((center - radii, center + radii))).astype(int))
            patches.append(prepare_crop(image.crop(box)))
    with torch.inference_mode():
        confidence, tokens = reader(torch.tensor(np.stack(patches)).unsqueeze(1)).softmax(-1).max(-1)
    predictions = []
    for index, token, prob in zip(dummies, tokens, confidence, strict=True):
        text = decode(token.tolist(), alphabet)
        active = token != 0
        score = float(prob[active].mean()) if active.any() else 0
        predictions.append({"atom": index, "text": text, "confidence": score})
    return predictions


def evaluate(panel: list[dict], predictions: list[dict], scores: dict, cells: dict | None = None, ocr: tuple[LabelReader, str] | None = None) -> dict:
    decoded = indexed(predictions, "id")
    predicted_sets = indexed(scores["rows"], "id")
    references = indexed(panel, "source_id")
    if references.keys() != decoded.keys() or references.keys() != predicted_sets.keys():
        raise ValueError("Panel, predictions and position scores disagree on IDs")
    totals = Counter()
    rows = []
    for identifier, reference in references.items():
        record = decoded[identifier]
        if record["image_sha256"] != reference["image_sha256"]:
            raise ValueError(f"Image differs for {identifier}")
        prediction = record["prediction"]
        emissions = {"original": prediction["smiles"] or ""}
        with rdBase.BlockLogs():
            molecule = Chem.MolFromMolBlock(prediction["molfile"], removeHs=False) if prediction["molfile"] else None
        edges = {tuple(sorted(bond["endpoint_atoms"])) for bond in prediction["bonds"]}
        if molecule is not None and molecule.GetNumAtoms() == len(prediction["atoms"]) and edges == atom_pairs(molecule):
            for atom, source in zip(molecule.GetAtoms(), prediction["atoms"], strict=True):
                match = NUMBERED_DUMMY.fullmatch(source["atom_symbol"])
                if match and atom.GetAtomicNum() == 0:
                    atom.SetIsotope(0)
                    atom.SetProp("atomLabel", f"R{int(match[1])}")
            emissions["labels"] = serialize(molecule, {})
            emissions["labels_and_positions"] = serialize(molecule, predicted_sets[identifier]["detected"])
        else:
            emissions["labels"] = emissions["labels_and_positions"] = emissions["original"]
        matched = {}
        if cells is not None:
            for variant, pattern, fill_only in (
                ("cells_numbered_r", re.compile(r"R\d+[’′']?"), False),
                ("cells_numbered_variables", re.compile(r"(?:[A-Z]\d+[’′']?|[QXYZ])"), False),
                ("cells_fill_unlabeled", re.compile(r"(?:[A-Z]\d+|[AGRLMQWXYZ])[’′']{0,2}"), True),
            ):
                emissions[variant] = emissions["labels_and_positions"]
                if molecule is not None and molecule.GetNumAtoms() == len(prediction["atoms"]) and edges == atom_pairs(molecule):
                    overlay = Chem.Mol(molecule)
                    matched[variant] = match_text_cells(
                        overlay, prediction, Path(reference["image_path"]), cells[identifier]["cells"], pattern, fill_only=fill_only
                    )
                    emissions[variant] = serialize(overlay, predicted_sets[identifier]["detected"])
        ocr_predictions = []
        if ocr is not None:
            emissions["predicted_crops"] = emissions["labels_and_positions"]
            if molecule is not None and molecule.GetNumAtoms() == len(prediction["atoms"]) and edges == atom_pairs(molecule):
                overlay = Chem.Mol(molecule)
                ocr_predictions = predict_atom_labels(
                    overlay, prediction, Path(reference["image_path"]), *ocr
                )
                for hit in ocr_predictions:
                    atom = overlay.GetAtomWithIdx(hit["atom"])
                    if hit["confidence"] >= 0.85 and not atom.HasProp("atomLabel") and re.fullmatch(
                        r"(?:[A-Z]\d+|[AGRLMQWXYZ])'{0,2}", hit["text"]
                    ):
                        atom.SetProp("atomLabel", hit["text"])
                emissions["predicted_crops"] = serialize(overlay, predicted_sets[identifier]["detected"])
        outcomes = {}
        for name, text in emissions.items():
            exact = compare(reference["cxsmiles"], text)["literal_exact"]
            totals[name] += int(exact)
            outcomes[name] = {"prediction": text, "strict_exact": exact}
        rows.append({"id": identifier, "has_position": bool(reference["positions"]), "outcomes": outcomes, "matched_cells": matched, "ocr": ocr_predictions})
    return {"count": len(rows), "strict_exact": dict(totals), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("positive", "negative", "predictions", "scores", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reference-text-cells", type=Path)
    parser.add_argument("--ocr-checkpoint", type=Path)
    args = parser.parse_args()
    ocr = None
    if args.ocr_checkpoint:
        checkpoint = torch.load(args.ocr_checkpoint, map_location="cpu", weights_only=True)
        alphabet = checkpoint["alphabet"]
        reader = LabelReader(len(alphabet) + 1).eval()
        reader.load_state_dict(checkpoint["model"], strict=True)
        ocr = reader, alphabet
    result = evaluate(
        read_rows(args.positive) + read_rows(args.negative), read_rows(args.predictions),
        json.loads(args.scores.read_text(encoding="utf-8")),
        indexed(read_rows(args.reference_text_cells), "id") if args.reference_text_cells else None,
        ocr,
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["strict_exact"]))


if __name__ == "__main__":
    main()
