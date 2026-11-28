import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import rdBase

from training.ocsr_reboot.protocol import ProtocolError, canonical_smiles


def audit(pair_files: list[Path], exposures: Path | None = None) -> dict:
    exposure_source = exposures.read_bytes() if exposures is not None else None
    excluded = (
        {row["component"] for row in json.loads(exposure_source)["components"]}
        if exposure_source is not None
        else set()
    )
    groups = defaultdict(Counter)
    inputs = {}
    seen = set()
    for path in pair_files:
        source = path.read_bytes()
        inputs[str(path)] = hashlib.sha256(source).hexdigest()
        for row in json.loads(source):
            key = row["record_key"]
            if key in seen:
                raise ValueError(f"Duplicate record: {key}")
            seen.add(key)
            counts = groups[row["panel_group"]]
            if row["component"] in excluded:
                counts["development_exposed"] += 1
                continue
            with rdBase.BlockLogs():
                try:
                    canonical_smiles(row["SMILES"])
                except ProtocolError:
                    counts["outside_complete_protocol"] += 1
                else:
                    counts["complete_protocol"] += 1
    if not seen:
        raise ValueError("Empty capability panel")
    return {
        "inputs": inputs,
        "exposures_sha256": hashlib.sha256(exposures.read_bytes()).hexdigest()
        if exposures
        else None,
        "records": len(seen),
        "groups": dict(sorted(groups.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pairs", type=Path, nargs="+")
    parser.add_argument("--exposures", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.pairs, args.exposures), indent=2))


if __name__ == "__main__":
    main()
