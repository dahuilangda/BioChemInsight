from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from glyph.markush.data.pipeline import opt_to_standard_cxsmiles
from rdkit import Chem, rdBase

from molsight.structure import StructureError, parse_structure


POSITION_FIELD = re.compile(r"(?:^|,)m:(\d+:\d+(?:\.\d+)*(?:,\d+:\d+(?:\.\d+)*)*)")


def source_positions(extension: str) -> list[tuple[int, tuple[int, ...]]]:
    targets = []
    for field in POSITION_FIELD.finditer(extension):
        for item in field[1].split(","):
            anchor, candidates = item.split(":")
            targets.append((int(anchor), tuple(sorted(set(map(int, candidates.split(".")))))))
    return sorted(targets)


def export_positions(source: Path, output: Path) -> dict[str, int]:
    counts = dict(rows=0, position_rows=0, records=0)
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.parseName = False
    with source.open(encoding="utf-8") as entries, output.open("x", encoding="utf-8") as stream:
        for number, line in enumerate(entries, 1):
            counts["rows"] += 1
            row = json.loads(line)
            answer = next(message["content"] for message in row["messages"] if message["role"] == "assistant")
            optimized = answer.partition("<cxsmi>")[2].partition("</cxsmi>")[0]
            declared = source_positions(optimized.partition("|")[2])
            if not declared:
                continue
            image, = (Path(path) for path in row["images"])
            cxsmiles = opt_to_standard_cxsmiles(optimized)
            try:
                label = parse_structure(cxsmiles)
            except StructureError as error:
                raise ValueError(f"{source}:{number}: {error}") from error
            positions = source_positions(cxsmiles.partition(" |")[2])
            if positions != declared or len(positions) != len(label.variation_records):
                raise ValueError(f"{source}:{number}: position declarations changed")
            with rdBase.BlockLogs():
                molecule = Chem.MolFromSmiles(cxsmiles, params)
            if molecule is None:
                raise ValueError(f"{source}:{number}: cannot parse the source atom graph")
            for anchor, candidates in positions:
                if (
                    anchor >= molecule.GetNumAtoms()
                    or molecule.GetAtomWithIdx(anchor).GetDegree() != 1
                    or any(index >= molecule.GetNumAtoms() for index in candidates)
                ):
                    raise ValueError(f"{source}:{number}: invalid position indices")
            with image.open("rb") as image_stream:
                image_hash = hashlib.file_digest(image_stream, "sha256").hexdigest()
            record = {
                "source": row["source"],
                "source_id": row["source_id"],
                "image_path": str(image),
                "image_sha256": image_hash,
                "cxsmiles": cxsmiles,
                "atom_numbers": [atom.GetAtomicNum() for atom in molecule.GetAtoms()],
                "bonds": [
                    (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), str(bond.GetBondType()))
                    for bond in molecule.GetBonds()
                ],
                "positions": positions,
            }
            stream.write(json.dumps(record) + "\n")
            counts["position_rows"] += 1
            counts["records"] += len(positions)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(export_positions(args.source, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
