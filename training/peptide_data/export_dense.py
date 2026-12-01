from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from rdkit import Chem

from .artifacts import digest
from .quality import chemical_identity
from .svg_quality import _recover_stereo, _stereo_marks, primitives


BOND_TYPES = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}
WEDGE_TYPES = {Chem.BondDir.BEGINWEDGE: 5, Chem.BondDir.BEGINDASH: 6}


def _export_row(row: dict, style: dict, sample: dict) -> dict:
    path = Path(sample["file"])
    if digest(path) != sample["sha256"]:
        raise ValueError(f"Image changed since review: {path}")
    with Image.open(path) as image:
        width, height = image.size
    molecule = Chem.MolFromMolFile(str(path.parent.parent / "drawing.mol"), removeHs=False)
    if molecule is None or chemical_identity(molecule) != row["smiles"]:
        raise ValueError(f"Drawing identity differs from review: {path}")
    native = np.asarray(style["atom_positions"], dtype=float)
    positions = np.asarray(sample["atom_positions"], dtype=float)
    if native.shape != (molecule.GetNumAtoms(), 2) or positions.shape != native.shape:
        raise ValueError(f"Drawing atom coordinates differ from review: {path}")
    coordinates = positions / [width, height]
    if not np.isfinite(coordinates).all() or np.any((coordinates < 0) | (coordinates > 1)):
        raise ValueError(f"Drawing atom coordinates leave the image: {path}")

    _, ink = primitives((path.parent / "drawing.svg").read_text())
    marks, errors = _stereo_marks(ink, native)
    recovered = _recover_stereo(molecule, native, marks) if not errors else None
    if recovered is None or chemical_identity(recovered) != row["smiles"]:
        raise ValueError(f"Visible stereochemistry differs from the label: {path}")

    smiles = Chem.MolToSmiles(molecule)
    order = [int(index) for index in molecule.GetProp("_smilesAtomOutputOrder").strip("[]").split(",")
             if index.strip()]
    if sorted(order) != list(range(molecule.GetNumAtoms())):
        raise ValueError(f"Invalid SMILES atom order: {path}")
    remap = {atom: index for index, atom in enumerate(order)}
    edges = []
    for bond in molecule.GetBonds():
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        mark = marks.get(bond.GetIdx())
        if mark and mark["narrow"] == second:
            first, second = second, first
        bond_type = WEDGE_TYPES[mark["direction"]] if mark else BOND_TYPES[bond.GetBondType()]
        edges.append((remap[first], remap[second], bond_type))
    return {
        "file_path": str(path.resolve()),
        "SMILES": smiles,
        "node_coords": json.dumps(coordinates[order].tolist(), separators=(",", ":")),
        "edges": json.dumps(sorted(edges), separators=(",", ":")),
        "structure_id": row["id"],
        "stratum": row["stratum"],
        "input_size": sample["size"],
        "token_length": len(smiles) + 2 * len(order) + 2,
    }


def export(records: Path, output: Path, *, size: int, max_tokens: int) -> int:
    rows = []
    for line in records.read_text().splitlines():
        row = json.loads(line)
        for style in row.get("images", []):
            for sample in style["inputs"]:
                if sample["size"] != size or not sample["input_quality_pass"]:
                    continue
                if len(row["smiles"]) + 2 * len(sample["atom_positions"]) + 2 <= max_tokens:
                    rows.append(_export_row(row, style, sample))
    if not rows:
        raise ValueError("No rendered candidates passed the requested input and token limits")
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export reviewed atomic peptide drawings for Dense evaluation.")
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    args = parser.parse_args()
    print(export(args.records, args.out, size=args.size, max_tokens=args.max_tokens))


if __name__ == "__main__":
    main()
