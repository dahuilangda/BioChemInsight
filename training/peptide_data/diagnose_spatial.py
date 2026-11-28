import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from molsight.structure import StructureError, parse_structure
from PIL import Image
from rdkit import Chem
from scipy.optimize import linear_sum_assignment

from training.molsight_dense.artifact import load_artifact
from training.molsight_dense.inputs import native_input
from training.molsight_visible.model import decode_visible
from training.ocsr_reboot.protocol import canonical_smiles

from .artifacts import digest
from .spatial_recovery import decode_with_carbon_hydrogen_recovery, decode_with_recovery
from .wedge_pixels import apply_wedge_pixels


def localize(predicted, target, radius):
    distances = torch.cdist(predicted.float().cpu(), target.float().cpu()).numpy()
    valid = distances <= radius
    penalty = 1 + (min(distances.shape) + 1) * distances.max(initial=0)
    a, b = linear_sum_assignment(distances + ~valid * penalty)
    return int(valid[a, b].sum())


def connectivity(smiles):
    if not smiles:
        return None
    try:
        molecule = parse_structure(smiles).molecule
    except StructureError:
        return None
    return Chem.MolToSmiles(molecule, isomericSmiles=False)


def bond_class(values):
    return torch.where(values >= 5, 1, values)


def pixel_decode(tensor, points, states, *, shorten_labelled_end=False, recover_carbon_hydrogen=False):
    ink = 1 - (tensor[0].numpy() * 0.229 + 0.485)
    adapted = apply_wedge_pixels(
        ink, points[0].cpu().numpy(), states, shorten_labelled_end=shorten_labelled_end
    )
    prediction = (
        decode_with_carbon_hydrogen_recovery(points, adapted)
        if recover_carbon_hydrogen
        else decode_visible(points, adapted)
    )
    return prediction, adapted


@torch.inference_mode()
def diagnose(model, meta, row, device, attempts=0, pixel_wedges=False, **pixel_options):
    path = Path(row["file_path"])
    image_hash = digest(path)
    if row.get("image_sha256") and row["image_sha256"] != image_hash:
        raise ValueError("Evaluation image changed")
    molecule = Chem.MolFromSmiles(row["SMILES"])
    coordinates = np.asarray(json.loads(row["node_coords"]), dtype=np.float32)
    if molecule is None or coordinates.shape != (molecule.GetNumAtoms(), 2):
        raise ValueError("Invalid spatial target")
    if (
        not np.isfinite(coordinates).all()
        or (coordinates < 0).any()
        or (coordinates > 1).any()
    ):
        raise ValueError("Coordinates are outside normalized image bounds")
    edges = json.loads(row["edges"])
    with Image.open(path) as image:
        tensor, points, _ = native_input(
            image, coordinates * image.size, meta["input_size"]
        )
    image = tensor.unsqueeze(0).to(device)
    points = torch.as_tensor(points, device=device, dtype=torch.float32)
    if not edges:
        raise ValueError("Peptide annotation has no bonds")
    a, b, kinds = torch.as_tensor(edges, device=device).T
    encoded = model.encode(image)
    peaks, predicted_count, image_prediction, recovered = decode_with_recovery(
        model.head, encoded, meta["input_size"], attempts
    )
    result = recovered or image_prediction
    radius = float((points[a] - points[b]).norm(dim=1).median()) * 0.3
    hits = localize(peaks[0], points, radius) if peaks is not None else 0
    oracle = model.head.read(encoded, points.unsqueeze(0), meta["input_size"])
    decoded = decode_visible(points.unsqueeze(0), oracle)
    expected = torch.zeros((len(points), len(points)), dtype=torch.long, device=device)
    expected[a, b] = expected[b, a] = bond_class(kinds)
    joint = oracle["joint_bonds"][0].argmax(-1)
    predicted = bond_class(joint).triu(diagonal=1)
    wedge = (kinds == 5) | (kinds == 6)
    wedge_truth = torch.column_stack(
        (a[wedge], b[wedge], kinds[wedge], joint[a[wedge], b[wedge]])
    )
    wedge_errors = wedge_truth[wedge_truth[:, 2] != wedge_truth[:, 3]].cpu().tolist()
    expected = expected.triu(diagonal=1)
    elements = torch.tensor(
        [atom.GetAtomicNum() for atom in molecule.GetAtoms()], device=device
    )
    indices = (predicted != expected).nonzero()
    i, j = indices.T
    bond_errors = (
        torch.column_stack((indices, expected[i, j], predicted[i, j])).cpu().tolist()
    )
    oracle_smiles = decoded.get("smiles") if decoded.get("parse_success") else None
    oracle_molecule = Chem.MolFromSmiles(oracle_smiles) if oracle_smiles else None
    report = {
        "structure_id": row["structure_id"],
        "image_sha256": image_hash,
        "atoms": len(points),
        "image_peaks": predicted_count,
        "image_location_hits": hits,
        "image_connectivity_exact": connectivity(image_prediction.get("smiles"))
        == connectivity(row["SMILES"]),
        "image_exact": bool(image_prediction.get("parse_success"))
        and canonical_smiles(image_prediction["smiles"])
        == canonical_smiles(row["SMILES"]),
        "recovered": recovered is not None,
        "recovery_exact": bool(result.get("parse_success"))
        and canonical_smiles(result["smiles"]) == canonical_smiles(row["SMILES"]),
        "oracle_location_exact": oracle_molecule is not None
        and canonical_smiles(oracle_smiles) == canonical_smiles(row["SMILES"]),
        "oracle_connectivity_exact": oracle_molecule is not None
        and Chem.MolToSmiles(oracle_molecule, isomericSmiles=False)
        == Chem.MolToSmiles(molecule, isomericSmiles=False),
        "oracle_elements_correct": int(
            (oracle["elements"][0].argmax(-1) == elements).sum()
        ),
        "oracle_bonds_correct": int(((predicted == expected) & expected.gt(0)).sum()),
        "oracle_bonds_predicted": int(predicted.gt(0).sum()),
        "oracle_bonds_expected": int(expected.gt(0).sum()),
        "oracle_bond_errors": bond_errors,
        "oracle_wedges_expected": len(wedge_truth),
        "oracle_wedges_correct": len(wedge_truth) - len(wedge_errors),
        "oracle_wedge_errors": wedge_errors,
    }

    if pixel_wedges:
        prediction, adapted = pixel_decode(tensor, points.unsqueeze(0), oracle, **pixel_options)
        adapted_joint = adapted["joint_bonds"][0].argmax(-1)
        report["pixel_wedges_correct"] = int(
            (adapted_joint[a[wedge], b[wedge]] == kinds[wedge]).sum()
        )
        report["pixel_wedges_total"] = int(
            ((adapted_joint >= 5).triu(diagonal=1)).sum()
        )
        report["pixel_wedges_oracle_exact"] = bool(
            prediction.get("parse_success")
        ) and canonical_smiles(prediction["smiles"]) == canonical_smiles(row["SMILES"])
        if peaks is not None and peaks.shape[1]:
            states = model.head.read(encoded, peaks, meta["input_size"])
            alternative, _ = pixel_decode(tensor, peaks, states, **pixel_options)
            report["pixel_wedges_image_exact"] = bool(
                alternative.get("parse_success")
            ) and canonical_smiles(alternative["smiles"]) == canonical_smiles(
                row["SMILES"]
            )
    return report


@torch.inference_mode()
def diagnose_image(model, meta, row, device, attempts, pixel_wedges=False, **pixel_options):
    path = Path(row["file_path"])
    image_hash = digest(path)
    if image_hash != row["image_sha256"]:
        raise ValueError("Evaluation image changed")
    gold = parse_structure(row["SMILES"])
    with Image.open(path) as image:
        tensor, _, _ = native_input(image, np.empty((0, 2)), meta["input_size"])
    encoded = model.encode(tensor.unsqueeze(0).to(device))
    peaks, count, baseline, recovered = decode_with_recovery(
        model.head, encoded, meta["input_size"], attempts
    )
    molecule = gold.molecule
    gold_graph = Chem.MolToSmiles(molecule, isomericSmiles=False)

    def exact(result):
        if not result.get("parse_success"):
            return False
        try:
            return gold.equivalent(parse_structure(result["smiles"]))
        except StructureError:
            return False

    report = {
        "record_key": row["record_key"],
        "group": row["panel_group"],
        "atoms": molecule.GetNumAtoms(),
        "image_connectivity_exact": connectivity(baseline.get("smiles")) == gold_graph,
        "image_peaks": count,
        "image_exact": exact(baseline),
        "recovered": recovered is not None,
        "recovery_exact": exact(recovered or baseline),
    }
    if pixel_wedges:
        alternative = {}
        if peaks is not None and count:
            states = model.head.read(encoded, peaks, meta["input_size"])
            alternative, _ = pixel_decode(tensor, peaks, states, **pixel_options)
        report["pixel_wedges_image_exact"] = exact(alternative)
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("artifact", "pairs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--recovery-attempts", type=int, default=0)
    parser.add_argument("--pixel-wedges", action="store_true")
    parser.add_argument("--shorten-labelled-wedges", action="store_true")
    parser.add_argument("--recover-carbon-hydrogen", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.recovery_attempts <= 8:
        parser.error("--recovery-attempts must be between zero and eight")
    pixel_options = {
        "shorten_labelled_end": args.shorten_labelled_wedges,
        "recover_carbon_hydrogen": args.recover_carbon_hydrogen,
    }
    pixel_wedges = args.pixel_wedges or any(pixel_options.values())
    torch.set_num_threads(2)
    model, meta = load_artifact(args.artifact, args.device)
    if meta["preprocessing"] != "molsight_native" or "aliases" not in model.head.states:
        raise ValueError("Expected a native-preprocessing visible graph artifact")
    if args.pairs.suffix == ".json":
        rows = [
            diagnose_image(
                model, meta, row, args.device, args.recovery_attempts, pixel_wedges, **pixel_options
            )
            for row in json.loads(args.pairs.read_bytes())
        ]
    else:
        with args.pairs.open(newline="") as stream:
            rows = [
                diagnose(
                    model,
                    meta,
                    row,
                    args.device,
                    args.recovery_attempts,
                    pixel_wedges,
                    **pixel_options,
                )
                for row in csv.DictReader(stream)
            ]
    if not rows:
        raise ValueError("No spatial examples")
    totals = Counter()
    for row in rows:
        for name, value in row.items():
            if isinstance(value, (int, bool)):
                totals[name] += value
    report = {
        "artifact_sha256": digest(args.artifact / "artifact.json"),
        "pairs_sha256": digest(args.pairs),
        "scope": "Image peaks and exact use only image input. Oracle metrics supply gold atom locations.",
        "recovery_attempts": args.recovery_attempts,
        "pixel_wedges": pixel_wedges,
        **pixel_options,
        "totals": dict(totals),
        "records": rows,
    }
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
