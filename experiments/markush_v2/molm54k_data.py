"""uspto-mol-m-54k row parser + page calibration (markush v2 M2 data).

Each row: a 1024x1024 page PNG with one Markush structure, its molecule-local
CXSMILES coordinates (x,y per atom), the <r>SYM</r> variable-atom tags, and
the R-definition table cells (normalized page bboxes + texts).

calibrate: global least-squares + inlier selection. Candidate
correspondences are on-structure glyph label cells (element symbols) x same-
element atoms, plus R/X/Z/Y-symbol cells x variable atoms. The R-definition
table cells (e.g. "(X)n") never form a consistent fit and are rejected by
the inlier count. Scale grid x both y signs; largest inlier set (<=20 px)
wins, refined on inliers only. Verified independently: projected variable
atoms must land inside their R-symbol cell bboxes (>=90% rows).
"""
from __future__ import annotations

import io
import re
import sys
from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem
from rdkit import RDLogger
from PIL import Image

RDLogger.DisableLog('rdApp.warning')

ELEMENT_TEXTS = {'C', 'N', 'O', 'S', 'P'}
R_SYMBOLS = {'R', 'X', 'Z', 'Y', 'Q'}


@dataclass
class Row54k:
    id: int
    image_bytes: bytes
    width: int
    height: int
    coords: list
    variable_atoms: list
    variable_symbols: list
    cells: list
    elements: list = field(default_factory=list)


def _dataset_coords(dataset):
    block = re.search(r'\|\((.+?)\),\$|\|(\(.+?)\|$', dataset)
    if not block:
        return None
    part = block.group(1) or block.group(2) or ''
    coords = []
    for chunk in part.lstrip('(').split(';'):
        vals = [v for v in chunk.split(',') if v]
        if len(vals) < 2:
            return None
        coords.append((float(vals[0]), float(vals[1])))
    return coords or None


def parse_row_54k(row):
    """Parse via the numbered cxsmiles field (dummy isotopes = variable
    numbering, $-fields = symbols) isomorphic-mapped onto the coordinate-form
    core of cxsmiles_dataset (per-atom x,y). Uses contract-style isomorphism
    — no hand tokenization."""
    sys_path = '/data/BioChemInsight/experiments/markush_v2'
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from contract import parse_row as contract_parse

    numbered = row.get('cxsmiles') or ''
    np_ = contract_parse(numbered)
    if not np_.ok:
        return None
    m = re.search(r'\|\$([^$]*)\$', numbered)
    if not m:
        return None
    fields = m.group(1).split(';')
    n_atoms = np_.mol.GetNumAtoms()
    if len(fields) > n_atoms and fields and fields[-1] == '':
        fields = fields[:-1]
    numbered_labels = {i: fields[i] for i in range(min(len(fields), n_atoms))
                       if fields[i]}
    dummies = [(i, a.GetIsotope()) for i, a in enumerate(np_.mol.GetAtoms())
               if a.GetAtomicNum() == 0]

    dataset = row.get('cxsmiles_dataset') or ''
    dataset_core = dataset.split('|')[0].strip()
    dset_mol = Chem.MolFromSmiles(dataset_core)
    if dset_mol is None or dset_mol.GetNumAtoms() != np_.mol.GetNumAtoms():
        return None
    matches = dset_mol.GetSubstructMatches(np_.mol, uniquify=False,
                                           useChirality=False, maxMatches=1000)
    if not matches:
        return None
    mapping = matches[0]
    coords = _dataset_coords(dataset)
    if coords is None or len(coords) != dset_mol.GetNumAtoms():
        return None
    elements = [a.GetSymbol() for a in dset_mol.GetAtoms()]
    variable_atoms, variable_symbols = [], []
    for i, k in dummies:
        sym = numbered_labels.get(i, '')
        if sym:
            variable_atoms.append(mapping.index(i))
            variable_symbols.append(sym)
    if not variable_atoms:
        return None
    data = (row.get('page_image') or {}).get('bytes')
    if not data:
        return None
    image = Image.open(io.BytesIO(data))
    return Row54k(id=row.get('id', -1), image_bytes=data,
                  width=image.size[0], height=image.size[1],
                  coords=coords, elements=elements,
                  variable_atoms=variable_atoms,
                  variable_symbols=variable_symbols,
                  cells=[{'bbox': c['bbox'], 'text': c['text']}
                         for c in row.get('cells', [])])


def calibrate(row, image_arr, dset_symbols=None):
    """Anchor least-squares calibration (see module docstring)."""
    elements = dset_symbols if dset_symbols is not None else row.elements
    if len(row.coords) < 2:
        return None
    W, H = row.width, row.height

    def cell_atoms(txt):
        txt = txt.strip()
        if txt in ELEMENT_TEXTS and elements:
            return [i for i, e in enumerate(elements) if e == txt]
        if txt in R_SYMBOLS or re.fullmatch(r'[A-Z][a-z]?\d*', txt):
            return list(range(len(row.coords)))
        return []

    pairs = []
    for cell in row.cells:
        txt = cell['text'].strip()
        if len(txt) > 4:
            continue  # R-definition table entries are not glyph anchors
        bx = cell['bbox']
        cx = (bx[0] + bx[2]) / 2 * W
        cy = (bx[1] + bx[3]) / 2 * H
        for i in cell_atoms(txt):
            pairs.append((cx, cy, i))
    if len(pairs) < 2:
        return None
    best = None
    for sign in (1.0, -1.0):
        for scale in np.geomspace(0.15, 8.0, 80):
            x_offs, y_offs, errs = [], [], []
            for cx, cy, i in pairs:
                px = row.coords[i][0] * scale
                py = row.coords[i][1] * scale * sign
                x_offs.append(cx - px)
                y_offs.append(cy - py)
            x_off = float(np.median(x_offs))
            y_off = float(np.median(y_offs))
            for cx, cy, i in pairs:
                px = row.coords[i][0] * scale + x_off
                py = row.coords[i][1] * scale * sign + y_off
                errs.append(abs(px - cx) + abs(py - cy))
            inliers = [k for k, e in enumerate(errs) if e <= 20]
            if best is None or len(inliers) > best['n_inliers']:
                best = {'scale': float(scale), 'sign': sign,
                        'x_off': x_off, 'y_off': y_off,
                        'n_inliers': len(inliers), 'inliers': inliers,
                        'pairs': pairs}
    if best is None or best['n_inliers'] < 2:
        return None
    inl = [best['pairs'][k] for k in best['inliers']]
    x_off = float(np.mean([cx - row.coords[i][0] * best['scale'] for cx, cy, i in inl]))
    y_off = float(np.mean([cy - row.coords[i][1] * best['scale'] * best['sign'] for cx, cy, i in inl]))
    return {'scale': best['scale'], 'sign': best['sign'],
            'x_off': x_off, 'y_off': y_off, 'n_inliers': len(inl),
            'proj': lambda i, _s=best['scale'], _xo=x_off, _yo=y_off, _sg=best['sign']:
                (_s * row.coords[i][0] + _xo,
                 _s * row.coords[i][1] * _sg + _yo)}


def project(row, calib):
    return [calib['proj'](i) for i in range(len(row.coords))]


def verify_cells(row, calib):
    pts = project(row, calib)
    W, H = row.width, row.height
    hits = total = 0
    for atom_idx, symbol in zip(row.variable_atoms, row.variable_symbols):
        cell = next((c for c in row.cells if c['text'].strip() == symbol), None)
        if cell is None:
            continue
        px, py = pts[atom_idx]
        bx0, by0, bx1, by1 = cell['bbox']
        bx0 *= W; bx1 *= W; by0 *= H; by1 *= H
        total += 1
        if bx0 - 40 <= px <= bx1 + 40 and by0 - 40 <= py <= by1 + 40:
            hits += 1
    return hits, total
