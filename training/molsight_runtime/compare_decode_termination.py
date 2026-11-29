import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from molscribe.tokenizer import UNK_ID, CharTokenizer

from compare_capability_panel import digest
from compare_cyclic_decoding import load_panel, load_predictions


def outcomes(row: dict, reference_atoms: int) -> dict[str, bool]:
    decode = row["decode_info"]
    terminated = decode["terminated"]
    atoms = decode["decoded_atoms"]
    return {
        "terminated": terminated,
        "terminated_with_atom_deficit": terminated and atoms < reference_atoms,
        "terminated_at_reference_atom_count": terminated and atoms == reference_atoms,
        "terminated_with_atom_surplus": terminated and atoms > reference_atoms,
        "graph_reconstructed": decode["graph_reconstructed"],
        "parse_success": row["parse_success"],
        "resolved_exact": row["resolved_exact"],
    }


def compare(
    panel: Path, before: Path, after: Path, vocabulary: Path, min_tokens: int
) -> dict:
    if min_tokens < 3:
        raise ValueError("The length threshold must be at least three tokens")
    panel_sha, references = load_panel(panel)
    old, old_exposed, old_meta = load_predictions(before, panel_sha, references)
    new, new_exposed, new_meta = load_predictions(after, panel_sha, references)
    excluded = old_exposed | new_exposed
    tokenizer = CharTokenizer(64, str(vocabulary), sep_xy=True)
    groups = defaultdict(Counter)
    for key, target in references.items():
        if key in excluded:
            continue
        tokens, atoms = tokenizer.smiles_to_sequence(target["SMILES"])
        length = len(tokens) + 2 * len(atoms)
        if UNK_ID in tokens:
            band = "unknown"
        else:
            band = "short" if length < min_tokens else "long"
        counts = groups[target["panel_group"], band]
        counts["images"] += 1
        baseline, candidate = outcomes(old[key], len(atoms)), outcomes(new[key], len(atoms))
        for metric, previous in baseline.items():
            current = candidate[metric]
            counts[metric, "before"] += previous
            counts[metric, "after"] += current
            counts[metric, "gained"] += current and not previous
            counts[metric, "lost"] += previous and not current

    domains = defaultdict(dict)
    for (domain, band), counts in sorted(groups.items()):
        metrics = defaultdict(dict)
        images = counts.pop("images")
        for (metric, label), value in counts.items():
            metrics[metric][label] = value
        domains[domain][band] = {"images": images, "metrics": dict(metrics)}
    return {
        "panel_sha256": panel_sha,
        "before": old_meta,
        "after": new_meta,
        "excluded_components": len(excluded),
        "vocabulary_sha256": digest(vocabulary),
        "length_threshold": min_tokens,
        "domains": dict(domains),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare paired free-decoding termination")
    parser.add_argument("panel", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("vocabulary", type=Path)
    parser.add_argument("--min-tokens", type=int, default=768)
    args = parser.parse_args()
    print(json.dumps(compare(args.panel, args.before, args.after, args.vocabulary, args.min_tokens),
                     indent=2))


if __name__ == "__main__":
    main()
