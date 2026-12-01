from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from rdkit import Chem, rdBase


BOND_TYPES = {
    "single": Chem.BondType.SINGLE,
    "double": Chem.BondType.DOUBLE,
    "triple": Chem.BondType.TRIPLE,
    "aromatic": Chem.BondType.AROMATIC,
    "solid wedge": Chem.BondType.SINGLE,
    "dashed wedge": Chem.BondType.SINGLE,
}


def select_graph(
    row: dict, image_size: tuple[int, int], *, prefer_connectivity: bool, ranking: str = "distance",
    use_alternatives: bool = False,
) -> Chem.Mol:
    molecule = Chem.RWMol()
    coordinates = np.asarray([(atom["x"], atom["y"]) for atom in row["atoms_raw"]]) * image_size
    for item in row["atoms_raw"]:
        try:
            atom = Chem.AtomFromSmiles(item["atom_symbol"])
        except (RuntimeError, ValueError):
            atom = None
        molecule.AddAtom(atom if atom is not None else Chem.Atom(0))
    ranked = []
    for edge in row["bonds_raw"]:
        a, b = edge["endpoint_atoms"]
        distance = float(np.square(coordinates[a] - coordinates[b]).sum())
        priority = distance if ranking == "distance" else -float(edge["confidence"])
        if not np.isfinite(priority):
            raise ValueError(f"Invalid edge rank for {row['id']}")
        ranked.append((priority, distance, a, b, BOND_TYPES[edge["bond_type"]]))
    edges = [(a, b, kind) for _, _, a, b, kind in sorted(ranked)]
    parents = list(range(molecule.GetNumAtoms()))

    def root(atom: int) -> int:
        while parents[atom] != atom:
            parents[atom] = parents[parents[atom]]
            atom = parents[atom]
        return atom

    def add(a: int, b: int, kind: Chem.BondType) -> bool:
        molecule.AddBond(a, b, kind)
        try:
            molecule.GetAtomWithIdx(a).UpdatePropertyCache(strict=True)
            molecule.GetAtomWithIdx(b).UpdatePropertyCache(strict=True)
        except (RuntimeError, ValueError):
            molecule.RemoveBond(a, b)
            return False
        parents[root(a)] = root(b)
        return True

    deferred = []
    for a, b, kind in edges:
        if prefer_connectivity and root(a) == root(b):
            deferred.append((a, b, kind))
        else:
            add(a, b, kind)
    if use_alternatives and prefer_connectivity:
        alternatives = sorted(
            row["alternatives"],
            key=lambda edge: (-edge["confidence"], edge["endpoint_atoms"]),
        )
        for edge in alternatives:
            a, b = edge["endpoint_atoms"]
            kind = BOND_TYPES[edge["bond_type"]]
            if root(a) != root(b) and kind != Chem.BondType.AROMATIC:
                add(a, b, kind)
    for edge in deferred:
        add(*edge)
    return molecule.GetMol()


def remove_aromatic_types(molecule: Chem.Mol) -> int:
    changed = 0
    for bond in molecule.GetBonds():
        if bond.GetBondType() == Chem.BondType.AROMATIC:
            bond.SetBondType(Chem.BondType.SINGLE)
            changed += 1
        bond.SetIsAromatic(False)
    for atom in molecule.GetAtoms():
        atom.SetIsAromatic(False)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("manifest", "predictions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ranking", choices=("distance", "confidence"), default="distance")
    parser.add_argument("--use-alternatives", action="store_true")
    parser.add_argument("--ignore-aromatic-types", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    references = {row["record_key"]: row for row in manifest["records"] if row["split"] == "validation"}
    results = []
    with args.predictions.open(encoding="utf-8") as stream, rdBase.BlockLogs():
        for line in stream:
            row = json.loads(line)
            reference = references[row["id"]]
            if row["image_sha256"] != reference["image_sha256"]:
                raise ValueError(f"Image hash differs for {row['id']}")
            gold = Chem.MolFromSmiles(reference["SMILES"])
            Chem.RemoveStereochemistry(gold)
            with Image.open(reference["file_path"]) as image:
                dims = image.size
            for prefer_connectivity in (False, True):
                molecule = select_graph(
                    row, dims, prefer_connectivity=prefer_connectivity,
                    ranking=args.ranking, use_alternatives=args.use_alternatives,
                )
                changed = remove_aromatic_types(molecule) if args.ignore_aromatic_types else 0
                flag = Chem.SanitizeMol(molecule, catchErrors=True)
                fragments = Chem.GetMolFrags(molecule)
                graph = False
                largest_ring = None
                if flag == Chem.SanitizeFlags.SANITIZE_NONE:
                    Chem.RemoveStereochemistry(molecule)
                    largest_ring = max(map(len, molecule.GetRingInfo().AtomRings()), default=0)
                    graph = Chem.MolToSmiles(molecule) == Chem.MolToSmiles(gold)
                results.append({
                    "id": row["id"], "prefer_connectivity": prefer_connectivity, "ranking": args.ranking,
                    "sanitize_result": str(flag), "graph_exact": graph,
                    "bonds": molecule.GetNumBonds(), "gold_bonds": gold.GetNumBonds(),
                    "components": len(fragments), "largest_component": max(map(len, fragments)),
                    "aromatic_types_removed": changed, "largest_ring": largest_ring,
                    "gold_largest_ring": max(map(len, gold.GetRingInfo().AtomRings()), default=0),
                })
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
