"""Generate a cyclic peptide layout from SMILES or peptide notation."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from rdkit import Chem

from .api import depict, depict_sequence, render_svg


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--smiles")
    inputs.add_argument("--sequence")
    parser.add_argument("--format", choices=("HELM", "BILN", "FASTA", "sequence"))
    parser.add_argument("--library", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--maxiter", type=int, default=350)
    parser.add_argument("--time-budget", type=float)
    parser.add_argument(
        "--device",
        default="cpu",
        help="Search device (cpu, auto, cuda, cuda:all, or cuda:N[,M...])",
    )
    args = parser.parse_args(argv)
    if args.smiles is not None and (args.format or args.library):
        parser.error("--format and --library require --sequence")
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        options = {
            "seed": args.seed,
            "maxiter": args.maxiter,
            "time_budget": args.time_budget,
            "device": args.device,
        }
        if args.smiles is not None:
            text = sys.stdin.read().strip() if args.smiles == "-" else args.smiles
            result = depict(text, **options)
        else:
            from peptidecore import MonomerLibrary

            text = sys.stdin.read().strip() if args.sequence == "-" else args.sequence
            library = (
                MonomerLibrary.from_json(args.library.read_text(encoding="utf-8"))
                if args.library
                else None
            )
            result = depict_sequence(
                text, input_format=args.format or "HELM", library=library, **options
            )
    except (ImportError, OSError, ValueError) as error:
        (args.out / "report.json").write_text(
            json.dumps({"qa_pass": False, "error": str(error)}, indent=2) + "\n",
            encoding="utf-8",
        )
        return 2
    (args.out / "report.json").write_text(
        json.dumps(result.report, indent=2) + "\n", encoding="utf-8"
    )
    if not result.accepted:
        return 2
    Chem.MolToMolFile(result.molecule, str(args.out / "structure.mol"))
    (args.out / "structure.svg").write_text(render_svg(result), encoding="utf-8")
    return 0
