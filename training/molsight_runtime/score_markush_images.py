import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from glyph.markush.data.pipeline import opt_to_standard_cxsmiles
from molsight.benchmark_formats import compare
from molsight.structure import StructureError, parse_structure


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexed(rows, key):
    result = {}
    for row in rows:
        ident = str(row[key])
        if ident in result:
            raise ValueError(f"Repeated prediction ID: {ident}")
        result[ident] = row
    return result


def score(panel, native, glyph):
    gold = indexed(panel, "id")
    first = indexed(native, "id")
    second = indexed(glyph, "sample_id")
    if not gold or gold.keys() != first.keys() or gold.keys() != second.keys():
        raise ValueError("Predictions must cover the same panel")
    rows = []
    for ident, record in gold.items():
        target = record["cxsmiles_standard"]
        image = Path(second[ident]["image_path"])
        if file_hash(image) != first[ident]["image_sha256"]:
            raise ValueError(f"Input image differs at {ident}")
        if target != first[ident]["gold"]:
            raise ValueError(f"Native target differs at {ident}")
        try:
            document = parse_structure(target)
            supported = True
        except StructureError:
            supported = False
        try:
            decoded = opt_to_standard_cxsmiles(second[ident]["prediction_cxsmiles"])
        except (ValueError, RuntimeError):
            decoded = ""
        candidates = {
            "native": (first[ident]["prediction"], "bracket-r"),
            "glyph": (decoded, "native"),
        }
        matches = (
            {
                name: compare(target, text, prediction_format=fmt)
                for name, (text, fmt) in candidates.items()
            }
            if supported
            else {}
        )
        if not supported:
            stratum = "unsupported"
        elif document.variation_records and "Sg:" in target:
            stratum = "position_and_repeat"
        elif document.variation_records:
            stratum = "position"
        elif "Sg:" in target:
            stratum = "repeat"
        else:
            stratum = "other"
        rows.append(
            {
                "id": ident,
                "gold_supported": supported,
                "stratum": stratum,
                "scores": matches,
            }
        )
    strata = defaultdict(Counter)
    for row in rows:
        counts = strata[row["stratum"]]
        counts["records"] += 1
        for name in ("native", "glyph"):
            counts[name] += row["scores"].get(name, {}).get("literal_exact", False)
    return {
        "records": len(rows),
        "gold_supported": sum(row["gold_supported"] for row in rows),
        "exact": {
            name: sum(
                row["scores"].get(name, {}).get("literal_exact", False) for row in rows
            )
            for name in ("native", "glyph")
        },
        "paired": dict(
            Counter(
                "both"
                if a and b
                else "native_only"
                if a
                else "glyph_only"
                if b
                else "neither"
                for row in rows
                for a, b in [
                    tuple(
                        row["scores"].get(n, {}).get("literal_exact", False)
                        for n in ("native", "glyph")
                    )
                ]
            )
        ),
        "strata": dict(sorted(strata.items())),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    for name in ("panel", "native", "glyph", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    panel = [
        json.loads(line) for line in args.panel.read_text().splitlines() if line.strip()
    ]
    native = json.loads(args.native.read_bytes())
    glyph = json.loads(args.glyph.read_bytes())
    panel_hash = file_hash(args.panel)
    if native["panel_sha256"] != panel_hash:
        raise ValueError("Native predictions use a different panel")
    report = score(panel, native["rows"], glyph["samples"])
    report["sources"] = {
        name: file_hash(getattr(args, name)) for name in ("panel", "native", "glyph")
    }
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
