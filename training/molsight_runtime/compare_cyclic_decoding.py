import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, rdBase

from compare_capability_panel import digest, is_cyclic_peptide


def load_panel(panel: Path) -> tuple[str, dict]:
    manifest = panel / "report.json"
    report = json.loads(manifest.read_text())
    references = {}
    for entry in report["files"].values():
        path = panel / Path(entry["path"]).name
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Panel file changed: {path}")
        rows = json.loads(path.read_text())
        if len(rows) != entry["records"]:
            raise ValueError(f"Panel file count changed: {path}")
        for row in rows:
            key = row["component"]
            if key in references:
                raise ValueError(f"Duplicate panel component: {key}")
            references[key] = row
    if len(references) != report["records"]:
        raise ValueError("Panel count changed")
    return digest(manifest), references


def load_predictions(path: Path, panel_sha: str, references: dict) -> tuple[dict, set[str], dict]:
    manifest = json.loads((path.parent / "capability-inputs.json").read_text())
    registry_path = path.parent / "evaluation-exposures-final.json"
    registry = json.loads(registry_path.read_text())
    exposure_sha = digest(registry_path)
    if (
        manifest["panel_sha256"] != panel_sha
        or registry["panel_report_sha256"] != panel_sha
        or manifest["exposure_sha256"] != exposure_sha
    ):
        raise ValueError(f"Panel or exposure provenance changed: {path}")
    exposed = {row["component"] for row in registry["components"]}
    if len(exposed) != len(registry["components"]) or not exposed <= references.keys():
        raise ValueError(f"Invalid exposure components: {registry_path}")
    label = path.stem.removeprefix("capability-")
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["component"]
            if key in rows or key not in references or row["record_key"] != references[key]["record_key"]:
                raise ValueError(f"Prediction identity mismatch: {key}")
            rows[key] = row
    if rows.keys() != references.keys():
        raise ValueError(f"Incomplete prediction coverage: {path}")
    return rows, exposed, {
        "checkpoint_sha256": manifest["checkpoints"][label],
        "predictions_sha256": digest(path),
        "exposure_sha256": exposure_sha,
    }


def diagnosis(reference: Chem.Mol | None, row: dict) -> str:
    decode = row["decode_info"]
    if row["resolved_exact"]:
        return "exact"
    if not decode["terminated"]:
        return "missing_eos"
    if not decode["graph_reconstructed"]:
        return "graph_reconstruction_failed"
    graph = Chem.MolFromSmiles(row["prediction"])
    if graph is None:
        return "unparseable"
    if reference is None:
        return "unmapped_reference"
    if graph.GetNumAtoms() != reference.GetNumAtoms():
        return "wrong_atom_count"
    if Chem.MolToSmiles(graph, isomericSmiles=False) == Chem.MolToSmiles(reference, isomericSmiles=False):
        return "connectivity_only"
    if graph.GetNumBonds() != reference.GetNumBonds():
        return "wrong_bond_count"
    return "wrong_atom_or_bond_identity"


def stereo_centers(reference: Chem.Mol, prediction: Chem.Mol) -> Counter:
    limit = 4096
    mappings = prediction.GetSubstructMatches(reference, uniquify=False, maxMatches=limit + 1)
    if not mappings or len(mappings) > limit:
        return Counter(mapping_unavailable=1)
    expected = dict(Chem.FindMolChiralCenters(
        reference, includeUnassigned=True, useLegacyImplementation=False
    ))
    observed = dict(Chem.FindMolChiralCenters(
        prediction, includeUnassigned=True, useLegacyImplementation=False
    ))

    def mismatches(mapping: tuple[int, ...]) -> tuple[int, int, int]:
        missing = wrong = extra = 0
        for index, atom in enumerate(mapping):
            before, after = expected.get(index, "?"), observed.get(atom, "?")
            if before == after:
                continue
            if after == "?":
                missing += 1
            elif before == "?":
                extra += 1
            else:
                wrong += 1
        return missing, wrong, extra

    missing, wrong, extra = min(
        map(mismatches, mappings), key=lambda errors: (sum(errors), errors[1], errors[2])
    )
    assigned = sum(label != "?" for label in expected.values())
    return Counter(
        compared_images=1, assigned_reference=assigned, correct=assigned - missing - wrong,
        missing=missing, wrong=wrong, extra=extra,
        images_all_centers=int(not (missing or wrong or extra)),
    )


def summarize(transitions: Counter[tuple[str, str]]) -> dict:
    before, after = Counter(), Counter()
    for (old, new), count in transitions.items():
        before[old] += count
        after[new] += count
    return {
        "images": sum(transitions.values()),
        "before_counts": dict(sorted(before.items())),
        "after_counts": dict(sorted(after.items())),
        "transitions": [
            {"before": old, "after": new, "images": count}
            for (old, new), count in sorted(transitions.items())
        ],
    }


def compare(panel: Path, before: Path, after: Path) -> dict:
    panel_sha, references = load_panel(panel)
    old, old_exposed, old_meta = load_predictions(before, panel_sha, references)
    new, new_exposed, new_meta = load_predictions(after, panel_sha, references)
    exposed = old_exposed | new_exposed
    transitions = Counter()
    strata = defaultdict(Counter)
    stereo = {"before": Counter(), "after": Counter()}
    with rdBase.BlockLogs():
        for key, target in references.items():
            group = target["panel_group"]
            if key not in exposed and is_cyclic_peptide(group):
                reference = Chem.MolFromSmiles(target["SMILES"])
                transition = diagnosis(reference, old[key]), diagnosis(reference, new[key])
                transitions[transition] += 1
                strata[group][transition] += 1
                if reference is not None and set(transition) <= {"exact", "connectivity_only"}:
                    for label, row in (("before", old[key]), ("after", new[key])):
                        prediction = Chem.MolFromSmiles(row["prediction"])
                        if prediction is not None:
                            stereo[label].update(stereo_centers(reference, prediction))
    return {
        "panel_sha256": panel_sha,
        "before": old_meta,
        "after": new_meta,
        "excluded_components": len(exposed),
        **summarize(transitions),
        "strata": {name: summarize(rows) for name, rows in sorted(strata.items())},
        "stereocenters_on_shared_connectivity_matches": stereo,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare cyclic peptide decoding stages")
    parser.add_argument("panel", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.panel, args.before, args.after), indent=2))


if __name__ == "__main__":
    main()
