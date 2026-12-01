from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from molscribe.tokenizer import CharTokenizer
from rdkit import Chem


def read_records(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as stream:
        if path.suffix == ".jsonl":
            yield from (json.loads(line) for line in stream if line.strip())
        else:
            yield from json.load(stream)


def audit(path: Path, vocabulary: Path, *, max_tokens: int) -> dict:
    if max_tokens < 1:
        raise ValueError("Token budget must be positive")
    tokenizer = CharTokenizer(64, str(vocabulary), sep_xy=True)
    seen = set()
    lengths = []
    counts = Counter()
    by_size: dict[int, Counter] = {}
    publications = set()
    for row in read_records(path):
        smiles = row["SMILES"]
        if row.get("publication_id"):
            publications.add(row["publication_id"])
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            counts["invalid"] += 1
            continue
        canonical = Chem.MolToSmiles(molecule)
        if canonical in seen:
            counts["duplicate"] += 1
            continue
        seen.add(canonical)
        atom_count = molecule.GetNumAtoms()
        target, indices = tokenizer.smiles_to_sequence(smiles, [(0.0, 0.0)] * atom_count)
        lengths.append(len(target))
        if len(indices) != atom_count:
            outcome = "atom_alignment"
        elif tokenizer.stoi["<unk>"] in target:
            outcome = "unknown_token"
        elif len(target) > max_tokens:
            outcome = "over_budget"
        else:
            outcome = "fits"
        counts[outcome] += 1
        by_size.setdefault(atom_count // 50 * 50, Counter())[outcome] += 1
    return {
        "unique_structures": len(seen),
        "publications": len(publications),
        "max_tokens": max_tokens,
        "token_range": [min(lengths), max(lengths)] if lengths else None,
        "counts": dict(counts),
        "by_atom_count_lower_bound": dict(sorted(by_size.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=480)
    args = parser.parse_args()
    print(json.dumps(audit(args.records, args.vocab, max_tokens=args.max_tokens), indent=2))


if __name__ == "__main__":
    main()
