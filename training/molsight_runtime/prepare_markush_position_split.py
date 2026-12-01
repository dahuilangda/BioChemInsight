from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from score_markush_images import base_graph, file_hash


def prepare_split(source: Path, panel: Path, output: Path, max_residual: float) -> dict:
    with panel.open(encoding="utf-8") as stream:
        reference_graphs = {
            base_graph(json.loads(line)["cxsmiles_standard"]) for line in stream if line.strip()
        }
    if None in reference_graphs:
        raise ValueError("Evaluation panel contains an unreadable base graph")
    counts = Counter(evaluation_graph_overlap=0)
    groups = {"train": set(), "validation": set()}
    output.mkdir()
    with (
        source.open(encoding="utf-8") as stream,
        (output / "train.jsonl").open("x", encoding="utf-8") as train,
        (output / "validation.jsonl").open("x", encoding="utf-8") as validation,
    ):
        writers = {"train": train, "validation": validation}
        for line in stream:
            row = json.loads(line)
            graph = base_graph(row["cxsmiles"])
            if graph is None:
                raise ValueError(f"Unreadable base graph for {row['source_id']}")
            if graph in reference_graphs:
                counts["evaluation_graph_overlap"] += 1
                continue
            positions = row["positions"]
            eligible = sorted(set(range(len(row["atom_numbers"]))) - {a for a, _ in positions})
            targets = []
            for (anchor, allowed), score in zip(positions, row["position_pose_residuals"], strict=True):
                if score is not None and score <= max_residual:
                    if not set(allowed).issubset(eligible):
                        raise ValueError(f"Invalid candidates for {row['source_id']}")
                    targets.append({"anchor": anchor, "allowed": allowed})
            if not targets:
                counts["no_accepted_positions"] += 1
                continue
            key = hashlib.sha256(graph.encode()).hexdigest()
            split = "validation" if int(key[:8], 16) % 5 == 0 else "train"
            groups[split].add(key)
            row["base_graph_sha256"] = key
            row["eligible_atoms"] = eligible
            row["position_targets"] = targets
            print(json.dumps(row), file=writers[split])
            counts[f"{split}_images"] += 1
            counts[f"{split}_positions"] += len(targets)
    return {
        "sources": {"positions": file_hash(source), "evaluation_panel": file_hash(panel)},
        "max_residual": max_residual,
        "counts": dict(counts),
        "graphs": {split: len(keys) for split, keys in groups.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-residual", type=float, required=True)
    args = parser.parse_args()
    if not 0 < args.max_residual < 1:
        parser.error("--max-residual must be between zero and one")
    result = prepare_split(args.source, args.panel, args.output, args.max_residual)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
