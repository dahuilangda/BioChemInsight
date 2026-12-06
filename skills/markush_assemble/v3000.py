from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import rdMolEnumerator

_PREFIX = "M  V30 "


class V3000ParseError(ValueError):
    pass


def _logical_records(molblock: str) -> list[tuple[bool, str]]:
    records: list[tuple[bool, str]] = []
    pending: str | None = None
    for raw in molblock.splitlines():
        if not raw.startswith(_PREFIX):
            if pending is not None:
                records.append((True, pending))
                pending = None
            records.append((False, raw))
            continue
        body = raw[len(_PREFIX):]
        pending = (pending or "") + body
        if pending.rstrip().endswith("-"):
            pending = pending.rstrip()[:-1]
            continue
        records.append((True, pending))
        pending = None
    if pending is not None:
        records.append((True, pending))
    return records


def _linknode_line(tokens: list[str], notes: list[str]) -> str | None:
    try:
        args = [int(t) for t in tokens]
    except ValueError:
        raise V3000ParseError(
            f"LINKNODE has non-integer fields: {tokens}") from None
    if len(args) < 5 or len(args) != 3 + 2 * args[2]:
        raise V3000ParseError(
            f"LINKNODE field count does not match nbonds: {tokens}")
    minrep, maxrep, nbonds = args[:3]
    if minrep < 1 or maxrep < minrep:
        raise V3000ParseError(
            f"LINKNODE repeat interval [{minrep}, {maxrep}] is invalid")
    if nbonds != 2:
        notes.append(f"LINKNODE {tokens} dropped: RDKit's enumerator supports "
                     f"nbonds=2 only (spec-legal nbonds={nbonds} form)")
        return None
    (in1, out1), (in2, out2) = zip(args[3::2], args[4::2])
    if in1 != in2:
        raise V3000ParseError(
            f"LINKNODE tuples start at different atoms: {tokens}")
    if out1 == out2:
        raise V3000ParseError(f"LINKNODE anchors coincide: {tokens}")
    return _PREFIX + "LINKNODE " + " ".join(str(a) for a in args)


def normalize_linknodes(molblock: str) -> tuple[str, list[str]]:
    notes: list[str] = []
    links: list[str] = []
    kept: list[str] = []
    end_bond_at: int | None = None
    section: str | None = None
    for is_v30, text in _logical_records(molblock):
        if not is_v30:
            kept.append(text)
            continue
        tokens = text.split()
        head = tokens[0].upper() if tokens else ""
        if head == "BEGIN" and len(tokens) > 1:
            section = tokens[1].upper()
            if section != "LINKNODE":
                kept.append(_PREFIX + text)
            continue
        if head == "END" and len(tokens) > 1:
            ending = tokens[1].upper()
            if section == "LINKNODE" and ending == "LINKNODE":
                section = None
                continue
            section = None
            kept.append(_PREFIX + text)
            if ending == "BOND":
                end_bond_at = len(kept) - 1
            continue
        if section == "LINKNODE":
            line = _linknode_line(tokens, notes)
            if line:
                links.append(line)
            continue
        if head == "LINKNODE":
            line = _linknode_line(tokens[1:], notes)
            if line:
                links.append(line)
            continue
        kept.append(_PREFIX + text)
    if not links:
        return molblock, notes
    if end_bond_at is None:
        raise V3000ParseError(
            "LINKNODE specs present but the CTAB has no BOND block")
    out = kept[:end_bond_at + 1] + links + kept[end_bond_at + 1:]
    return "\n".join(out), notes


def enumerate_molblock(molblock: str) -> tuple[list[Chem.Mol], list[str]]:
    normalized, notes = normalize_linknodes(molblock)
    base = Chem.MolFromMolBlock(normalized, sanitize=False, removeHs=False)
    if base is None:
        raise V3000ParseError("RDKit rejected the molblock")
    has_variation = any(b.HasProp("_MolFileBondEndPts")
                        for b in base.GetBonds()) \
        or _PREFIX + "LINKNODE" in normalized
    if not has_variation:
        notes.append("no LINKNODE or position-variation bonds; "
                     "template used as-is")
        return [base], notes
    try:
        bundle = rdMolEnumerator.Enumerate(base)
    except (ValueError, RuntimeError) as exc:
        notes.append(f"rdMolEnumerator failed: {type(exc).__name__}: "
                     f"{str(exc)[:120]}")
        return [base], notes
    variants = [bundle.GetMol(i) for i in range(bundle.Size())]
    for i, mol in enumerate(variants):
        try:
            Chem.SanitizeMol(mol)
        except (Chem.MolSanitizeException, ValueError, RuntimeError) as exc:
            notes.append(f"variant {i + 1} kept unsanitized "
                         f"({type(exc).__name__}: {str(exc)[:80]})")
    if not variants:
        notes.append("rdMolEnumerator produced no variants (ATTACH=ALL bonds "
                     "are a multi-centre representation, not an enumeration); "
                     "template used as-is")
        return [base], notes
    notes.append(f"rdMolEnumerator produced {len(variants)} variants; "
                 "fragment lists apply per variant in order")
    return variants, notes
