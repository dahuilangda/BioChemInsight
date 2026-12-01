import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from molsight.benchmark_formats import compare
from molsight.structure import StructureError, parse_structure
from rdkit import Chem, rdBase


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def base_graph(text):
    text = re.sub(r"\[R[0-9]+\]", "*", text.partition("<sep>")[0].partition(" |")[0])
    options = Chem.SmilesParserParams()
    options.parseName = False
    options.allowCXSMILES = False
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(text, options)
    if molecule is None or not molecule.GetNumAtoms():
        return None
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetIsotope(0)
            atom.SetAtomMapNum(0)
    Chem.RemoveStereochemistry(molecule)
    return Chem.MolToSmiles(molecule)


def indexed(rows, key):
    result = {}
    for row in rows:
        ident = str(row[key])
        if ident in result:
            raise ValueError(f"Repeated prediction ID: {ident}")
        result[ident] = row
    return result


def score(panel, native, glyph):
    from glyph.markush.data.pipeline import opt_to_standard_cxsmiles

    candidates = []
    for row in glyph:
        try:
            prediction = opt_to_standard_cxsmiles(row["prediction_cxsmiles"])
        except (ValueError, RuntimeError):
            prediction = ""
        candidates.append(
            {
                "id": row["sample_id"],
                "image_sha256": file_hash(Path(row["image_path"])),
                "prediction": prediction,
            }
        )
    return score_pair(panel, native, candidates, "glyph", "native")


def score_pair(panel, native, candidate, candidate_name, candidate_format):
    gold = indexed(panel, "id")
    first = indexed(native, "id")
    second = indexed(candidate, "id")
    if not gold or gold.keys() != first.keys() or gold.keys() != second.keys():
        raise ValueError("Predictions must cover the same panel")
    names = ("native", candidate_name)
    rows = []
    for ident, record in gold.items():
        target = record["cxsmiles_standard"]
        if second[ident]["image_sha256"] != first[ident]["image_sha256"]:
            raise ValueError(f"Input image differs at {ident}")
        if target != first[ident]["gold"] or target != second[ident].get(
            "gold", target
        ):
            raise ValueError(f"Native target differs at {ident}")
        try:
            document = parse_structure(target)
            supported = True
        except StructureError:
            supported = False
        repeat_groups = (
            sum(
                group.GetProp("TYPE") == "SRU"
                for group in Chem.GetMolSubstanceGroups(document.molecule)
            )
            if supported
            else None
        )
        candidates = {
            "native": (first[ident]["prediction"], "bracket-r"),
            candidate_name: (second[ident]["prediction"], candidate_format),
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
        elif document.variation_records and (repeat_groups or document.repeat):
            stratum = "position_and_repeat"
        elif document.variation_records:
            stratum = "position"
        elif repeat_groups or document.repeat:
            stratum = "repeat"
        else:
            stratum = "other"
        gold_base = base_graph(target)
        rows.append(
            {
                "id": ident,
                "gold_supported": supported,
                "stratum": stratum,
                "repeat_groups": repeat_groups,
                "scores": matches,
                "base_exact": {
                    name: gold_base is not None and base_graph(text) == gold_base
                    for name, (text, _) in candidates.items()
                },
            }
        )
    strata = defaultdict(Counter)
    by_repeat_count = defaultdict(Counter)
    for row in rows:
        for counts in (strata[row["stratum"]], by_repeat_count[row["repeat_groups"]]):
            counts["records"] += 1
            for name in names:
                counts[name] += row["scores"].get(name, {}).get("literal_exact", False)
                counts[f"{name}_base_exact"] += row["base_exact"][name]
    return {
        "records": len(rows),
        "gold_supported": sum(row["gold_supported"] for row in rows),
        "exact": {
            name: sum(
                row["scores"].get(name, {}).get("literal_exact", False) for row in rows
            )
            for name in names
        },
        "base_exact": {
            name: sum(row["base_exact"][name] for row in rows) for name in names
        },
        "paired": dict(
            Counter(
                "both"
                if a and b
                else "native_only"
                if a
                else f"{candidate_name}_only"
                if b
                else "neither"
                for row in rows
                for a, b in [
                    tuple(
                        row["scores"].get(n, {}).get("literal_exact", False)
                        for n in names
                    )
                ]
            )
        ),
        "strata": dict(sorted(strata.items())),
        "by_repeat_count": {
            str(key) if key is not None else "unsupported": value
            for key, value in by_repeat_count.items()
        },
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    for name in ("panel", "native", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    candidate = parser.add_mutually_exclusive_group(required=True)
    candidate.add_argument("--glyph", type=Path)
    candidate.add_argument("--molnextr", type=Path)
    args = parser.parse_args()
    panel = [
        json.loads(line) for line in args.panel.read_text().splitlines() if line.strip()
    ]
    native = json.loads(args.native.read_bytes())
    panel_hash = file_hash(args.panel)
    if native["panel_sha256"] != panel_hash:
        raise ValueError("Native predictions use a different panel")
    if args.glyph:
        glyph = json.loads(args.glyph.read_bytes())
        report = score(panel, native["rows"], glyph["samples"])
        inputs = ("panel", "native", "glyph")
    else:
        molnextr = json.loads(args.molnextr.read_bytes())
        if molnextr["panel_sha256"] != panel_hash:
            raise ValueError("MolNexTR predictions use a different panel")
        report = score_pair(
            panel, native["rows"], molnextr["rows"], "molnextr", "bracket-r"
        )
        inputs = ("panel", "native", "molnextr")
    report["sources"] = {name: file_hash(getattr(args, name)) for name in inputs}
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
