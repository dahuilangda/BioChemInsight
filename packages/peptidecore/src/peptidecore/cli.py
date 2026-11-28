import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .biln import from_biln, to_biln
from .decomposition import decompose_smiles
from .helm import from_helm, to_helm
from .library import MonomerLibrary, core_library
from .sequence import from_fasta, from_sequence, to_sequence


def main(argv: Sequence[str] | None = None) -> int:
    readers = {"sequence": from_sequence, "fasta": from_fasta, "helm": from_helm, "biln": from_biln}
    parser = argparse.ArgumentParser(prog="peptidecore")
    commands = parser.add_subparsers(dest="command", required=True)
    forward = commands.add_parser("to-smiles")
    forward.add_argument("text", help="Peptide notation or - for stdin")
    forward.add_argument("--format", choices=tuple(readers), default="sequence")
    reverse = commands.add_parser("from-smiles")
    reverse.add_argument("text", help="SMILES or - for stdin")
    reverse.add_argument("--format", choices=("json", "helm", "biln", "sequence"), default="json")
    reverse.add_argument("--timeout", type=float, default=10.0)
    catalog = commands.add_parser("monomers")
    catalog.add_argument("query", nargs="?", default="")
    for command in (forward, reverse, catalog):
        command.add_argument("--library", type=Path, help="PeptideCore library snapshot")
    args = parser.parse_args(argv)
    try:
        library = (
            MonomerLibrary.from_json(args.library.read_text(encoding="utf-8"))
            if args.library
            else core_library()
        )
        if args.command == "monomers":
            query = args.query.casefold()
            matches = [
                monomer.as_helm_dict()
                for _, monomer in sorted(library.monomers.items())
                if query in monomer.symbol.casefold() or query in monomer.name.casefold()
            ]
            print(
                json.dumps(
                    {"library": library.name, "digest": library.digest, "monomers": matches},
                    ensure_ascii=False,
                )
            )
            return 0
        text = sys.stdin.read().strip() if args.text == "-" else args.text
        if args.command == "to-smiles":
            print(readers[args.format](text, library=library).smiles)
            return 0
        result = decompose_smiles(text, library=library, timeout=args.timeout)
        if args.format == "json" or not result.unique:
            stream = sys.stdout if args.format == "json" else sys.stderr
            print(json.dumps(result.as_dict(), ensure_ascii=False), file=stream)
            return 0 if result.unique else 2
        record = result.records[0]
        if args.format == "sequence":
            print(to_sequence(record))
        else:
            writer = to_helm if args.format == "helm" else to_biln
            print(writer(record.graph))
        return 0
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
