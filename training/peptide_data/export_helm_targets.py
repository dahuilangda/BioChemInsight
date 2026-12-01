import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
from peptidecore import MonomerLibrary, core_library, extended_library, from_helm, to_helm
from pyarrow import ipc

from training.ocsr_reboot.protocol import canonical_smiles

from .artifacts import digest


def export(
    manifest: Path, catalog: Path, *, library: MonomerLibrary | None = None
) -> dict:
    manifest_hash, catalog_hash = digest(manifest), digest(catalog)
    release = json.loads(manifest.read_text())
    if release["training_release_approved"] is not True:
        raise ValueError("Expected an admitted recognition release")

    targets = {}
    if library is None:
        library = core_library()
    with catalog.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["library_digest"] != library.digest:
                raise ValueError("Peptide catalog uses a different monomer library")
            key = row["image_sha256"], row["SMILES"]
            helm = row["helm"]
            if targets.setdefault(key, helm) != helm:
                raise ValueError(f"Conflicting HELM targets for image {key[0]}")

    @lru_cache(maxsize=8192)
    def verify(helm, smiles):
        record = from_helm(helm, library=library)
        if record.smiles != canonical_smiles(smiles):
            raise ValueError("HELM does not reassemble to the admitted molecule")
        return to_helm(record.graph)

    rows = []
    counts = Counter()
    seen = set()
    for split, entry in sorted(release["files"].items()):
        path = Path(entry["path"])
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Admitted {split} file changed")
        with pa.memory_map(str(path), "r") as source:
            table = ipc.open_file(source).read_all()
            table = table.select(
                ["category", "record_key", "component", "image_sha256", "SMILES"]
            )
            peptide = table.filter(pc.equal(table["category"], "peptide"))
            for row in peptide.to_pylist():
                key = row["image_sha256"], row["SMILES"]
                helm = targets.get(key)
                if helm is None:
                    raise ValueError(f"Missing HELM source for {row['record_key']}")
                if row["record_key"] in seen:
                    raise ValueError(f"Repeated peptide record {row['record_key']}")
                seen.add(row["record_key"])
                rows.append(
                    {
                        "record_key": row["record_key"],
                        "component": row["component"],
                        "split": split,
                        "image_sha256": row["image_sha256"],
                        "helm": verify(helm, row["SMILES"]),
                    }
                )
                counts[split] += 1
    if not rows:
        raise ValueError("No peptide records in the admitted release")
    if digest(manifest) != manifest_hash or digest(catalog) != catalog_hash:
        raise ValueError("Source metadata changed during export")
    return {
        "schema_version": 1,
        "manifest_sha256": manifest_hash,
        "catalog_sha256": catalog_hash,
        "library_digest": library.digest,
        "counts": dict(sorted(counts.items())),
        "records": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("manifest", "catalog", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--library", help="PeptideCore library snapshot path or builtin:extended")
    args = parser.parse_args()
    library = None
    if args.library == "builtin:extended":
        library = extended_library()
    elif args.library:
        library = MonomerLibrary.from_json(Path(args.library).read_text(encoding="utf-8"))
    targets = export(args.manifest, args.catalog, library=library)
    with args.out.open("x") as stream:
        json.dump(targets, stream, separators=(",", ":"))
        stream.write("\n")
    print(json.dumps(targets["counts"]))


if __name__ == "__main__":
    main()
