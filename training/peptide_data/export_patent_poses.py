import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from rdkit import Chem, rdBase

from .register_patent_pose import register_patent_pose

BOND_TYPES = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}
FIELDS = ("file_path", "SMILES", "node_coords", "edges", "pseudo_coords", "bond_direction_known")


def identity(smiles: str | None, stereo: bool) -> str | None:
    molecule = Chem.MolFromSmiles(smiles) if smiles else None
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, isomericSmiles=stereo)


def export_row(path: Path, smiles: str, max_error: float, *, allow_unresolved_wedges: bool = False) -> dict | str:
    mol_path = path.with_suffix(".MOL")
    if not path.is_file() or not mol_path.is_file():
        return "missing_source"
    molecule = Chem.MolFromMolFile(str(mol_path), removeHs=False)
    expected = identity(smiles, stereo=True)
    if (
        molecule is None
        or expected is None
        or Chem.MolToSmiles(molecule) != expected
        or any(atom.GetAtomicNum() <= 1 for atom in molecule.GetAtoms())
    ):
        return "structure_mismatch"
    atom_order = json.loads(molecule.GetProp("_smilesAtomOutputOrder"))
    with Image.open(path) as image:
        size = image.size
        ink = 1 - np.asarray(image.convert("L"), dtype=np.float32) / 255
    pose = register_patent_pose(molecule, ink, holdout_plain_bonds=allow_unresolved_wedges)
    if pose is None or pose.bond_ink_error_px > max_error:
        return "pose_unresolved"
    if allow_unresolved_wedges and (
        pose.heldout_bond_ink_error_px is None or pose.heldout_bond_ink_error_px > max_error
    ):
        return "heldout_pose_unresolved"
    if any(
        wedge.observed != wedge.expected and (not allow_unresolved_wedges or wedge.observed != 0)
        for wedge in pose.wedges
    ):
        return "wedge_unresolved"
    coordinates = pose.pixel_coordinates[atom_order] / size
    if not ((coordinates >= 0) & (coordinates <= 1)).all():
        return "coordinates_outside_image"
    output_index = {atom: index for index, atom in enumerate(atom_order)}
    wedges = {(wedge.start, wedge.end): wedge.expected for wedge in pose.wedges if wedge.observed == wedge.expected}
    edges = []
    for bond in molecule.GetBonds():
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bond_type = BOND_TYPES.get(bond.GetBondType())
        direction = wedges.get((first, second))
        if bond_type is None or (direction is not None and bond_type != 1):
            return "unsupported_bond"
        edges.append((output_index[first], output_index[second], direction or bond_type))
    return {
        "file_path": str(path.resolve()),
        "SMILES": expected,
        "node_coords": json.dumps(coordinates.tolist()),
        "edges": json.dumps(edges),
        "pseudo_coords": False,
        "bond_direction_known": False,
    }


def export(shard: Path, benchmark: Path, output: Path, limit: int, max_error: float) -> dict:
    truth = pq.read_table(benchmark, columns=["id", "smiles"]).to_pylist()
    blocked_patents = {str(row["id"]).rsplit("-C", 1)[0].upper() for row in truth}
    table = pq.read_table(shard, columns=["file_path", "SMILES", "edges"])
    counts = Counter()
    with rdBase.BlockLogs(), output.open("x", newline="", encoding="utf-8") as stream:
        blocked_structures = {identity(row["smiles"], stereo=False) for row in truth} - {None}
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for index in np.random.default_rng(42).permutation(table.num_rows):
            if sum(counts.values()) >= limit:
                break
            row = {key: table[key][int(index)].as_py() for key in table.column_names}
            if not any(edge[2] in (5, 6) for edge in json.loads(row["edges"])):
                continue
            path = Path(row["file_path"])
            if path.stem.upper().rsplit("-C", 1)[0] in blocked_patents:
                counts["excluded_patent"] += 1
                continue
            if identity(row["SMILES"], stereo=False) in blocked_structures:
                counts["excluded_structure"] += 1
                continue
            result = export_row(path, row["SMILES"], max_error)
            if isinstance(result, str):
                counts[result] += 1
            else:
                writer.writerow(result)
                counts["exported"] += 1
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--max-error", type=float, default=0.5)
    args = parser.parse_args()
    if args.limit < 1 or not np.isfinite(args.max_error) or args.max_error <= 0:
        parser.error("limit and max-error must be positive")
    print(json.dumps(export(args.shard, args.benchmark, args.out, args.limit, args.max_error)))


if __name__ == "__main__":
    main()
