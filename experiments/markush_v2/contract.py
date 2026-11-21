"""Markush v2 output contract (DESIGN.md §1): emitter, comparator, denominator.

Comparison pipeline (fail-closed, representation-invariant):
  1. parse_row — atom-indexed labels from the |$…;$| field list (trailing
     `;` dropped); gold `[k*]` numbering parses as dummy ISOTOPES and is
     treated as gold-private heterogeneity.
  2. _stabilize — one parse→MolToSmiles→parse roundtrip on BOTH sides so
     aromatic perception and implicit-H counts land on the same canonical
     state (raw parses of equivalent kekulé/aromatic forms disagree;
     CONTRACT_REVIEW.md N1).
  3. _graph_key — strip mapnum/isotope (numbering must never matter), clear
     aromatic flags, reduce in-ring bonds to single (kekulé phase is a
     drawing convention).
  4. comparison — graph isomorphism (atom counts, elements, degrees) +
     global-H gate on the stabilized forms (saturation level) + per-dummy
     glyph alignment over the enumerated isomorphisms.

Known limitations (disclosed, measured):
  - in-ring double-bond POSITION between non-aromatic-perceived rings is not
    compared (34/575 denominator rows exposed; distinguishing 1,3- from
    1,4-cyclohexadiene needs molfile-level comparison)
  - bracket-isotope atoms (`[13C]`) carry no implicit H per SMILES spec —
    asymmetric vs unbracketed carbons (rare; no occurrences in the 575)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.warning')

EXTENSION_BLOCK = re.compile(r'\|[^|]*\|')


@dataclass(frozen=True)
class Parsed:
    """Normalized view of one cxsmiles_dataset-style row.

    labels are ATOM-INDEXED (length == atom count, '' on non-dummy atoms).
    """
    ok: bool
    reason: str = ''
    mol: Chem.Mol | None = None
    labels: tuple[str, ...] = ()


def strip_extensions(text: str) -> str:
    return EXTENSION_BLOCK.sub('', text).strip()


def split_label_list(block: str) -> list[str]:
    fields = block.split(';')
    if fields and fields[-1] == '':
        fields = fields[:-1]
    return [f.strip() for f in fields]


def parse_row(cxsmiles_dataset: str) -> Parsed:
    """Parse one `core |$labels;$|` row into (core mol, atom-indexed labels)."""
    text = cxsmiles_dataset or ''
    core = strip_extensions(text)
    match = re.search(r'\|\$([^$]*)\$\|', text)
    label_fields = split_label_list(match.group(1)) if match else []
    mol = Chem.MolFromSmiles(core)
    if mol is None:
        return Parsed(ok=False, reason='core unparsable')
    labels = tuple((label_fields[i] if i < len(label_fields) else '')
                   for i in range(mol.GetNumAtoms()))
    return Parsed(ok=True, mol=mol, labels=labels)


def _stabilize(mol: Chem.Mol, labels: tuple[str, ...]):
    """One canonical SMILES roundtrip: re-parse so aromatic perception and
    implicit-H counts land on the canonical state, and re-index labels to
    the canonical atom order (MolToSmiles reorders atoms; the
    `_smilesAtomOutputOrder` property records the output sequence)."""
    smiles = Chem.MolToSmiles(mol)
    order_prop = (json.loads(mol.GetProp('_smilesAtomOutputOrder'))
                  if mol.HasProp('_smilesAtomOutputOrder')
                  else list(range(mol.GetNumAtoms())))
    stable = Chem.MolFromSmiles(smiles)
    if stable is None:
        return None, None
    stable_labels = tuple((labels[orig] if orig < len(labels) else '')
                          for orig in order_prop)
    return stable, stable_labels


def renumber(mol: Chem.Mol, labels: tuple[str, ...]) -> tuple[Chem.Mol, tuple[str, ...]]:
    """Emitter numbering: symbols numbered by first occurrence over atom
    index, same symbol reuses its k, glyph-less dummies take the next unused
    k. Sets dummy isotopes to k (the visible `[k*]` mechanism) and clears
    map numbers."""
    rw = Chem.RWMol(mol)
    symbol_to_k: dict[str, int] = {}
    next_k = 1
    order: list[tuple[int, str]] = []
    for atom in rw.GetAtoms():
        if atom.GetAtomicNum() != 0:
            continue
        symbol = labels[atom.GetIdx()] if atom.GetIdx() < len(labels) else ''
        if symbol:
            k = symbol_to_k.setdefault(symbol, next_k)
            if k == next_k:
                next_k += 1
            atom.SetIsotope(k)
            atom.SetAtomMapNum(0)
            order.append((k, symbol))
        else:
            atom.SetIsotope(next_k)
            atom.SetAtomMapNum(0)
            order.append((next_k, ''))
            next_k += 1
    label_list = [s for _, s in order]
    return rw.GetMol(), tuple(label_list)


def emit(mol: Chem.Mol, labels: tuple[str, ...]) -> str:
    """Emitter: `[k*]`-numbered dummies + one field per atom in the OUTPUT
    SMILES atom order, each field followed by `;`. Conforms to the gold
    majority form (694/745 measured rows: fields = atom count + 1)."""
    rw, _ = renumber(mol, labels)
    core = Chem.MolToSmiles(rw)
    order = (json.loads(rw.GetProp('_smilesAtomOutputOrder'))
             if rw.HasProp('_smilesAtomOutputOrder')
             else list(range(rw.GetNumAtoms())))
    fields = ''.join(
        f'{labels[i] if rw.GetAtomWithIdx(i).GetAtomicNum() == 0 else ""};'
        for i in order)
    return f'{core} |${fields}$|'


def _graph_key(mol: Chem.Mol) -> Chem.Mol:
    """Skeleton-normalized copy: no numbering (mapnums and dummy isotopes
    both stripped — numbering must never matter), no aromatic flags, in-ring
    bonds single (kekulé phase is a drawing convention)."""
    rw = Chem.RWMol(mol)
    for atom in rw.GetAtoms():
        atom.SetAtomMapNum(0)
        atom.SetIsotope(0)
        atom.SetIsAromatic(False)
    for bond in rw.GetBonds():
        bond.SetIsAromatic(False)
        if bond.IsInRing():
            bond.SetBondType(Chem.BondType.SINGLE)
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    return m


def strict_canon(predicted: str, gold: str) -> bool:
    """Primary metric — stabilization + skeleton isomorphism + H gate +
    glyph alignment. Non-equivalent scaffolds and swapped glyphs reject;
    numbering, kekulé phase and aromatic-flag differences never matter."""
    p = parse_row(predicted)
    g = parse_row(gold)
    if not p.ok or not g.ok:
        return False
    p_stable, p_labels = _stabilize(p.mol, p.labels)
    g_stable, g_labels = _stabilize(g.mol, g.labels)
    if p_stable is None or g_stable is None:
        return False
    # saturation gate on the STABLE forms: benzene 6H vs cyclohexane 12H —
    # taken before _graph_key, whose kekulé normalization would erase it
    p_stable.UpdatePropertyCache(strict=False)
    g_stable.UpdatePropertyCache(strict=False)
    if sum(a.GetTotalNumHs() for a in p_stable.GetAtoms()
           if a.GetAtomicNum() > 0) != sum(a.GetTotalNumHs() for a in g_stable.GetAtoms()
                                           if a.GetAtomicNum() > 0):
        return False
    pmol = _graph_key(p_stable)
    gmol = _graph_key(g_stable)
    if (pmol.GetNumAtoms() != gmol.GetNumAtoms()
            or pmol.GetNumBonds() != gmol.GetNumBonds()):
        return False
    matches = gmol.GetSubstructMatches(pmol, uniquify=False, useChirality=False,
                                       maxMatches=100000)
    dummy_idx = [a.GetIdx() for a in pmol.GetAtoms() if a.GetAtomicNum() == 0]
    for mapping in matches:
        if all(p_labels[i] == g_labels[j]
               for i, j in zip(dummy_idx, (mapping[i] for i in dummy_idx))):
            return True
    return False


def classify_dataset(rows: list[dict]) -> dict:
    """Fixed prior: Sg extensions (226) and multi-component cores (77) are
    excluded — union 303 on the 878 rows, denominator 575. Measured, never
    recomputed from run results."""
    excluded_sg = excluded_multi = 0
    denominator: list[dict] = []
    for row in rows:
        gold = row.get('cxsmiles_dataset') or ''
        if 'Sg:' in gold:
            excluded_sg += 1
            continue
        if '.' in strip_extensions(gold):
            excluded_multi += 1
            continue
        denominator.append(row)
    return {'denominator': denominator, 'excluded_sg': excluded_sg,
            'excluded_multi': excluded_multi}


def load_ip5m(path: Path) -> list[dict]:
    rows = []
    with open(path) as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows
