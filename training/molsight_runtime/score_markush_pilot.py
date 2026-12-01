import argparse
import json
import re
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

from molsight.benchmark_formats import compare
from score_markush_images import base_graph, file_hash, indexed


def atom_label_only(target):
    optimized = target.get("cxsmiles_opt") or ""
    return (
        "<r>" in optimized
        and "Sg:n:" not in optimized
        and re.search(r"<(?:a|rc)>|[|,]m:[0-9]", optimized) is None
    )


def annotation_presence(text: str | None) -> dict[str, bool]:
    _, _, metadata = (text or "").partition("|")
    metadata = re.sub(r"\$[^$]*\$", "", metadata.split("|", 1)[0])
    return {
        "repeat": re.search(r"(?:^|,)Sg:n:", metadata) is not None,
        "variation": re.search(r"(?:^|,)m:\d+:", metadata) is not None,
    }


def paired_statistics(outcomes, gained="gained", lost="lost"):
    count = sum(map(len, outcomes.values()))
    wins = len(outcomes.get(gained, ()))
    losses = len(outcomes.get(lost, ()))
    discordant = wins + losses
    tail = sum(comb(discordant, k) for k in range(min(wins, losses) + 1))
    return {
        "records": count,
        "gained": wins,
        "lost": losses,
        "net_percentage_points": 100 * (wins - losses) / count if count else None,
        "mcnemar_exact_p": min(1.0, 2 * tail / (1 << discordant)),
    }


def compare_annotation_outcomes(before: list[dict], after: list[dict]) -> dict:
    transitions = defaultdict(Counter)
    changed = []
    reference_has_annotation = ("both_present", "missed")
    for old, new in zip(before, after, strict=True):
        if old["id"] != new["id"] or old["annotations"].keys() != new["annotations"].keys():
            raise ValueError("Annotation comparison uses different evaluation rows")
        for name, previous in old["annotations"].items():
            current = new["annotations"][name]
            if (previous in reference_has_annotation) != (current in reference_has_annotation):
                raise ValueError(f"Annotation reference differs at {old['id']}")
            transitions[name][f"{previous} -> {current}"] += 1
            if previous != current:
                changed.append(
                    {"id": old["id"], "annotation": name, "before": previous, "after": current}
                )
    return {"transitions": dict(transitions), "changed": changed}


def summarize(panel, baseline, predictions, image_root):
    targets = indexed(panel, "id")
    references = indexed(baseline, "id")
    candidates = indexed(predictions, "id")
    if not targets or targets.keys() != references.keys() or targets.keys() != candidates.keys():
        raise ValueError("Predictions and baseline must cover the full evaluation panel")

    changes = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    annotation_outcomes = {
        name: dict.fromkeys(("both_present", "missed", "extra", "both_absent"), 0)
        for name in annotation_presence(None)
    }
    presence_outcome = {
        (True, True): "both_present",
        (True, False): "missed",
        (False, True): "extra",
        (False, False): "both_absent",
    }
    rows = []
    for ident, target in targets.items():
        reference = references[ident]
        prediction = candidates[ident]
        if file_hash(image_root / target["image"]) != prediction["image_sha256"]:
            raise ValueError(f"Image hash mismatch at {ident}")

        gold = target["cxsmiles_standard"]
        text = prediction["prediction"]
        expected_annotations = annotation_presence(gold)
        predicted_annotations = annotation_presence(text)
        annotations = {
            name: presence_outcome[expected, predicted_annotations[name]]
            for name, expected in expected_annotations.items()
        }
        for name, outcome in annotations.items():
            annotation_outcomes[name][outcome] += 1
        gold_graph = base_graph(gold)
        scores = {
            "base_exact": gold_graph is not None and gold_graph == base_graph(text),
            "literal_exact": compare(gold, text)["literal_exact"],
        }
        stratum = reference["stratum"]
        groups = ["all", stratum]
        label_only = atom_label_only(target)
        if label_only:
            groups.append("atom_label_only")
        previous = reference["models"]["markushglyph"]
        for metric, correct in scores.items():
            before = bool(previous[metric])
            outcome = {
                (False, False): "both_wrong",
                (False, True): "gained",
                (True, False): "lost",
                (True, True): "both_correct",
            }[before, correct]
            for group in groups:
                changes[group][metric][outcome].append(ident)
        rows.append(
            {
                "id": ident,
                "stratum": stratum,
                "atom_label_only": label_only,
                "baseline": previous,
                "pilot": scores,
                "annotations": annotations,
            }
        )
    statistics = {
        group: {metric: paired_statistics(outcomes) for metric, outcomes in metrics.items()}
        for group, metrics in changes.items()
    }
    return {
        "changes": changes,
        "statistics": statistics,
        "annotation_outcomes": annotation_outcomes,
        "rows": rows,
    }


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    for name in ("panel", "baseline", "predictions", "image-root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_bytes())
    sources = {
        "panel": file_hash(args.panel),
        "baseline": file_hash(args.baseline),
        "predictions": file_hash(args.predictions),
    }
    if baseline["sources"]["panel"] != sources["panel"]:
        raise ValueError("Baseline uses a different evaluation panel")
    provenance = args.predictions.with_suffix(".sources.json")
    if provenance.exists():
        recorded = json.loads(provenance.read_bytes())
        for key in ("panel", "predictions"):
            if recorded[key] != sources[key]:
                raise ValueError(f"Prediction provenance mismatch for {key}")
        sources["adapter"] = recorded["adapter"]
        sources["base_weights"] = recorded["base_weights"]
    report = summarize(
        read_jsonl(args.panel), baseline["rows"], read_jsonl(args.predictions), args.image_root
    )
    report["sources"] = sources
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
