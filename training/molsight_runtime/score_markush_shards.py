import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from score_markush_images import file_hash, indexed, score


def summarize(panel, molsight, molnextr, glyph):
    targets = indexed(panel, "id")
    sight = indexed(molsight, "id")
    nextr = indexed(molnextr, "id")
    samples = indexed(glyph, "sample_id")
    if targets.keys() != sight.keys() or targets.keys() != nextr.keys():
        raise ValueError("Local predictions must cover the reference panel")
    if not samples or samples.keys() - targets.keys():
        raise ValueError("Glyph predictions must cover a nonempty subset of the panel")
    covered = [ident for ident in targets if ident in samples]
    references = [targets[ident] for ident in covered]
    sight_report = score(references, [sight[ident] for ident in covered], glyph)
    nextr_report = score(references, [nextr[ident] for ident in covered], glyph)
    totals = defaultdict(Counter)
    strata = defaultdict(lambda: defaultdict(Counter))
    rows = []
    for first, second in zip(sight_report["rows"], nextr_report["rows"], strict=True):
        row = {
            "id": first["id"],
            "stratum": first["stratum"],
            "repeat_groups": first["repeat_groups"],
            "models": {},
        }
        for name, source, key in (
            ("molsight", first, "native"),
            ("molnextr", second, "native"),
            ("markushglyph", first, "glyph"),
        ):
            counts = {
                "records": 1,
                "base_exact": int(source["base_exact"][key]),
                "literal_exact": int(
                    source["scores"].get(key, {}).get("literal_exact", False)
                ),
            }
            row["models"][name] = counts
            totals[name].update(counts)
            strata[row["stratum"]][name].update(counts)
        rows.append(row)
    return {
        "panel_records": len(targets),
        "covered_records": len(covered),
        "missing_ids": [ident for ident in targets if ident not in samples],
        "summary": totals,
        "strata": strata,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    for name in ("panel", "molsight", "molnextr", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--glyph", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    panel = [
        json.loads(line) for line in args.panel.read_text().splitlines() if line.strip()
    ]
    checksum = file_hash(args.panel)
    predictions = {}
    for name in ("molsight", "molnextr"):
        record = json.loads(getattr(args, name).read_bytes())
        if record["panel_sha256"] != checksum:
            raise ValueError(f"{name} predictions use a different panel")
        predictions[name] = record["rows"]
    glyph = [
        sample
        for path in args.glyph
        for sample in json.loads(path.read_bytes())["samples"]
    ]
    report = summarize(panel, predictions["molsight"], predictions["molnextr"], glyph)
    report["sources"] = {
        "panel": checksum,
        "molsight": file_hash(args.molsight),
        "molnextr": file_hash(args.molnextr),
        "glyph": {str(path): file_hash(path) for path in args.glyph},
    }
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
