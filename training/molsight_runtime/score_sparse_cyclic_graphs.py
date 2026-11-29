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


def select_graph(row: dict, image_size: tuple[int, int], *, prefer_connectivity: bool) -> Chem.Mol:
    molecule = Chem.RWMol()
    coordinates = np.asarray([(atom["x"], atom["y"]) for atom in row["atoms_raw"]]) * image_size
    for item in row["atoms_raw"]:
        try:
            atom = Chem.AtomFromSmiles(item["atom_symbol"])
        except (RuntimeError, ValueError):
            atom = None
        molecule.AddAtom(atom if atom is not None else Chem.Atom(0))
    edges = sorted(
        ((int(a), int(b), BOND_TYPES[edge["bond_type"]])
         for edge in row["bonds_raw"] for a, b in [edge["endpoint_atoms"]]),
        key=lambda edge: (float(np.square(coordinates[edge[0]] - coordinates[edge[1]]).sum()), edge[:2]),
    )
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
    for edge in deferred:
        add(*edge)
    return molecule.GetMol()


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("manifest", "predictions", "output"):
        parser.add_argument(name, type=Path)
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
                molecule = select_graph(row, dims, prefer_connectivity=prefer_connectivity)
                flag = Chem.SanitizeMol(molecule, catchErrors=True)
                fragments = Chem.GetMolFrags(molecule)
                graph = False
                if flag == Chem.SanitizeFlags.SANITIZE_NONE:
                    Chem.RemoveStereochemistry(molecule)
                    graph = Chem.MolToSmiles(molecule) == Chem.MolToSmiles(gold)
                results.append({
                    "id": row["id"], "prefer_connectivity": prefer_connectivity,
                    "sanitize_result": str(flag), "graph_exact": graph,
                    "bonds": molecule.GetNumBonds(), "gold_bonds": gold.GetNumBonds(),
                    "components": len(fragments), "largest_component": max(map(len, fragments)),
                })
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
