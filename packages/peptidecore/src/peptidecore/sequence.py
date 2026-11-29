"""Linear peptide sequence input and export."""

from __future__ import annotations

import re
from types import MappingProxyType

from .assembly import assemble
from .errors import PeptideError
from .library import MonomerLibrary
from .model import Chain, ChemicalRecord, PeptideGraph

SEQUENCE_MONOMERS = MappingProxyType(
    {**{symbol: symbol for symbol in "ACDEFGHIKLMNPQRSTVWY"}, "U": "seC", "O": "Pyl"}
)
MONOMER_CODES = MappingProxyType({value: key for key, value in SEQUENCE_MONOMERS.items()})
AMINO_ACIDS = frozenset(SEQUENCE_MONOMERS)
_SEQUENCE_TOKEN = re.compile(r"\s+|\[([^\[\]\s]+)\]|([A-Za-z])")


def _sequence_graph(text: str) -> PeptideGraph:
    sequence = "".join(text.split())
    symbols = sequence.upper()
    if not sequence.isascii() or not symbols or not set(symbols) <= AMINO_ACIDS:
        raise PeptideError(
            "unsupported_sequence_symbol", "Expected unambiguous protein amino-acid codes"
        )
    return PeptideGraph((Chain("PEPTIDE1", tuple(SEQUENCE_MONOMERS[s] for s in symbols)),))


def _named_sequence_graph(text: str) -> PeptideGraph:
    monomers = []
    offset = 0
    while offset < len(text):
        match = _SEQUENCE_TOKEN.match(text, offset)
        if match is None:
            raise PeptideError(
                "unsupported_sequence_symbol", f"Invalid sequence at position {offset + 1}"
            )
        name, code = match.groups()
        if name is not None:
            monomers.append(name)
        elif code is not None:
            symbol = SEQUENCE_MONOMERS.get(code.upper())
            if symbol is None:
                raise PeptideError("unsupported_sequence_symbol", f"Unknown amino-acid code {code!r}")
            monomers.append(symbol)
        offset = match.end()
    return PeptideGraph((Chain("PEPTIDE1", tuple(monomers)),))


def from_sequence(text: str, *, library: MonomerLibrary | None = None) -> ChemicalRecord:
    graph = _named_sequence_graph(text) if "[" in text else _sequence_graph(text)
    return assemble(graph, library=library, source=text, source_format="sequence")


def from_fasta(text: str, *, library: MonomerLibrary | None = None) -> ChemicalRecord:
    lines = text.strip().splitlines()
    if not lines or not lines[0].startswith(">") or any(line.startswith(">") for line in lines[1:]):
        raise PeptideError("invalid_fasta", "Expected one FASTA record")
    return assemble(
        _sequence_graph("".join(lines[1:])), library=library, source=text, source_format="FASTA"
    )


def to_sequence(
    record: ChemicalRecord,
    *,
    named_residues: bool = False,
    library: MonomerLibrary | None = None,
) -> str:
    graph = record.graph
    if len(graph.chains) != 1 or graph.connections:
        raise PeptideError(
            "sequence_information_loss", "Connections or multiple chains require HELM"
        )
    chain = graph.chains[0]
    if chain.polymer_type != "PEPTIDE" or any(
        symbol not in MONOMER_CODES
        and (not named_residues or _SEQUENCE_TOKEN.fullmatch(f"[{symbol}]") is None)
        for symbol in chain.monomers
    ):
        raise PeptideError(
            "sequence_information_loss", "Modified residues or terminal groups require HELM"
        )
    if assemble(graph, library=library if named_residues else None).smiles != record.smiles:
        raise PeptideError(
            "sequence_information_loss", "The structure differs from the standard sequence"
        )
    return "".join(MONOMER_CODES.get(symbol, f"[{symbol}]") for symbol in chain.monomers)
