import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

from rdkit import Chem, rdBase


ALPHA_BACKBONE = Chem.MolFromSmarts(
    "[NX3,NX4+]-[CX4]-[CX3](=[OX1])-[NX3,NX4+]-[CX4]-[CX3](=[OX1])"
    "-[NX3,NX4+]-[CX4]-[CX3](=[OX1])"
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def parse(smiles: str | None) -> Chem.Mol | None:
    if not smiles:
        return None
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is not None:
        for atom in molecule.GetAtoms():
            atom.SetAtomMapNum(0)
    return molecule


def verified_cycles(audit: Path, references: list[dict]) -> set[int]:
    from peptidecore import from_helm

    entries = json.loads(audit.read_text(encoding="utf-8"))
    if len(entries) != len(references):
        raise ValueError("Cyclic audit coverage differs from the reference panel")
    confirmed = set()
    for index, (reference, entry) in enumerate(zip(references, entries, strict=True)):
        if entry["id"] != index:
            raise ValueError(f"Cyclic audit identity differs at row {index}")
        for candidate in entry["verified"]:
            record = from_helm(candidate["helm"])
            expected = parse(reference["SMILES"])
            molecule = record.molecule
            peptide_nodes = sum(
                len(chain.monomers) for chain in record.graph.chains if chain.polymer_type == "PEPTIDE"
            )
            ring_connections = sum(
                molecule.GetBondBetweenAtoms(connection.source_atom, connection.target_atom).IsInRing()
                for connection in record.connections
            )
            if (
                expected is None
                or Chem.MolToSmiles(expected) != record.smiles
                or peptide_nodes < 2
                or ring_connections < 1
            ):
                raise ValueError(f"Cyclic audit failed structure verification at row {index}")
            confirmed.add(index)
    return confirmed


def score(panel: Path, predictions: Path, cyclic_audit: Path | None = None) -> dict:
    with panel.open(newline="", encoding="utf-8") as stream:
        references = list(csv.DictReader(stream))
    rows = json.loads(predictions.read_text(encoding="utf-8"))["pages"]
    if not references or len(references) != len(rows):
        raise ValueError("Prediction coverage differs from the reference panel")
    groups = ["all", "alpha_backbone", "other"]
    cycle_indices = set()
    if cyclic_audit is not None:
        cycle_indices = verified_cycles(cyclic_audit, references)
        groups.append("verified_cyclic")
    scores = {
        group: dict.fromkeys(("records", "parsed", "graph_exact", "stereo_exact"), 0)
        for group in groups
    }
    with rdBase.BlockLogs():
        for index, (reference, row) in enumerate(zip(references, rows, strict=True)):
            if row["i"] != index or row["gold"] != reference["SMILES"]:
                raise ValueError(f"Prediction identity differs at row {index}")
            expected = parse(reference["SMILES"])
            if expected is None:
                raise ValueError(f"Invalid reference structure at row {index}")
            actual = parse(row["pred"])
            group = "alpha_backbone" if expected.HasSubstructMatch(ALPHA_BACKBONE) else "other"
            stereo_exact = graph_exact = False
            if actual is not None:
                stereo_exact = Chem.MolToSmiles(expected) == Chem.MolToSmiles(actual)
                Chem.RemoveStereochemistry(expected)
                Chem.RemoveStereochemistry(actual)
                graph_exact = Chem.MolToSmiles(expected) == Chem.MolToSmiles(actual)
            memberships = ["all", group]
            if index in cycle_indices:
                memberships.append("verified_cyclic")
            for membership in memberships:
                target = scores[membership]
                target["records"] += 1
                target["parsed"] += actual is not None
                target["graph_exact"] += graph_exact
                target["stereo_exact"] += stereo_exact
    return {
        "panel_sha256": digest(panel),
        "predictions_sha256": digest(predictions),
        "cyclic_audit_sha256": digest(cyclic_audit) if cyclic_audit is not None else None,
        "rdkit": rdBase.rdkitVersion,
        "alpha_backbone_smarts": Chem.MolToSmarts(ALPHA_BACKBONE),
        "scores": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score legacy CSV-panel predictions for graph and stereochemical identity."
    )
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--cyclic-audit", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.panel, args.predictions, args.cyclic_audit), indent=2))


if __name__ == "__main__":
    main()
