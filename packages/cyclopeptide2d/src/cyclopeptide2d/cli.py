"""Generate a cyclic peptide layout from SMILES or peptide notation."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from rdkit import Chem
from threadpoolctl import threadpool_limits

from .api import LayoutResult, depict, depict_many, depict_sequence, depict_sequences, render_svg


def _write_result(
    result: LayoutResult, destination: Path, *, width: int | None, height: int | None
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    mol_path = destination / "structure.mol"
    svg_path = destination / "structure.svg"
    if result.accepted:
        svg = render_svg(result, width=width, height=height)
        Chem.MolToMolFile(result.molecule, str(mol_path))
        svg_path.write_text(svg, encoding="utf-8")
    elif (destination / "report.json").is_file():
        mol_path.unlink(missing_ok=True)
        svg_path.unlink(missing_ok=True)
    (destination / "report.json").write_text(
        json.dumps(result.report, indent=2) + "\n", encoding="utf-8"
    )


def _read_entries(path: str, label: str) -> list[str]:
    source = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
    entries = [line.strip() for line in source.splitlines() if line.strip()]
    if not entries:
        raise ValueError(f"{label} file contains no structures")
    return entries


def _write_batch(results: list[LayoutResult], destination: Path, **canvas: int | None) -> int:
    for index, item in enumerate(results, start=1):
        _write_result(item, destination / str(index), **canvas)
    return 0 if all(item.accepted for item in results) else 2


def main(argv: Sequence[str] | None = None) -> int:
    formats = {"helm": "HELM", "biln": "BILN", "fasta": "FASTA", "sequence": "sequence"}
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--smiles")
    inputs.add_argument("--smiles-file", help="One SMILES per line, or - for stdin")
    inputs.add_argument("--sequence")
    inputs.add_argument("--sequence-file", help="One HELM, BILN or peptide sequence per line")
    parser.add_argument("--format", type=str.lower, choices=formats)
    parser.add_argument("--library", help="PeptideCore library snapshot path or builtin:extended")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--width", type=int, help="SVG canvas width in pixels")
    parser.add_argument("--height", type=int, help="SVG canvas height in pixels")
    parser.add_argument("--tight", action="store_true", help="Fit the SVG canvas to the full drawing")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--maxiter", type=int, default=350)
    parser.add_argument("--time-budget", type=float)
    parser.add_argument("--cpu-workers", type=int, help="CPU processes for file batches")
    parser.add_argument(
        "--device",
        default="cpu",
        help="Search device (cpu, auto, cuda, cuda:all, or cuda:N[,M...])",
    )
    args = parser.parse_args(argv)
    if args.sequence is None and args.sequence_file is None and (args.format or args.library):
        parser.error("--format and --library require --sequence or --sequence-file")
    if args.sequence_file is not None and args.format == "fasta":
        parser.error("--format fasta requires --sequence")
    if args.cpu_workers is not None and (
        (args.smiles_file is None and args.sequence_file is None) or args.device != "cpu"
    ):
        parser.error("--cpu-workers requires a file batch and --device cpu")
    dimensions = (args.width, args.height)
    if args.tight and any(value is not None for value in dimensions):
        parser.error("--tight cannot be combined with --width or --height")
    if any(value is not None and value < 1 for value in dimensions):
        parser.error("--width and --height must be positive")
    if not args.tight:
        args.width = 1000 if args.width is None else args.width
        args.height = 1000 if args.height is None else args.height
    with threadpool_limits(limits=1, user_api="blas"):
        return _run(args, formats)


def _run(args: argparse.Namespace, formats: dict[str, str]) -> int:
    canvas = {"width": args.width, "height": args.height}
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        options = {
            "seed": args.seed,
            "maxiter": args.maxiter,
            "time_budget": args.time_budget,
            "device": args.device,
        }
        if args.smiles_file is not None:
            results = depict_many(
                _read_entries(args.smiles_file, "SMILES"),
                report_invalid=True,
                cpu_workers=1 if args.cpu_workers is None else args.cpu_workers,
                **options,
            )
            return _write_batch(results, args.out, **canvas)
        if args.smiles is not None:
            text = sys.stdin.read().strip() if args.smiles == "-" else args.smiles
            result = depict(text, **options)
        else:
            from peptidecore import MonomerLibrary

            if args.library == "builtin:extended":
                from peptidecore import extended_library

                library = extended_library()
            else:
                library = (
                    MonomerLibrary.from_json(Path(args.library).read_text(encoding="utf-8"))
                    if args.library
                    else None
                )
            input_format = formats[args.format or "helm"]
            if args.sequence_file is not None:
                results = depict_sequences(
                    _read_entries(args.sequence_file, "Sequence"),
                    input_format=input_format,
                    library=library,
                    report_invalid=True,
                    cpu_workers=1 if args.cpu_workers is None else args.cpu_workers,
                    **options,
                )
                return _write_batch(results, args.out, **canvas)
            text = sys.stdin.read().strip() if args.sequence == "-" else args.sequence
            result = depict_sequence(text, input_format=input_format, library=library, **options)
    except (ImportError, OSError, ValueError) as error:
        _write_result(LayoutResult(None, {"qa_pass": False, "error": str(error)}), args.out, **canvas)
        return 2
    _write_result(result, args.out, **canvas)
    return 0 if result.accepted else 2
