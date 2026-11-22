"""Markush synthetic corpus: self-annotated rendering.

Source: uspto-mol-m-54k numbered cxsmiles fields — dummy isotopes = variable
numbering, per-atom $ fields = variable glyph symbols. Each scaffold renders
with the dummy atom's label drawn at its position; RDKit GetDrawCoords gives
exact atom pixels, so R-node flags, glyph boxes and CTC glyph strings are
exact by construction — zero page calibration.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

sys.path.insert(0, '/data/BioChemInsight/experiments/markush_v2')

ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
OUT = ROOT / 'markush_render_v1'
TARGET_N = 20000


def render_one(scaffold, seed):
    """scaffold: {'core', 'fields', 'labels', 'n_dummies'}.
    Returns (record dict, png bytes) or raises ValueError with a reason."""
    from rdkit.Chem import rdMolDescriptors
    mol = Chem.MolFromSmiles(scaffold['core'])
    if mol is None:
        raise ValueError('core unparsable')
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if not dummies:
        raise ValueError('no dummy atoms')
    # dummy symbol = that dummy's atomLabel (rendered as glyph text)
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 0:
            sym = scaffold['labels'].get(str(a.GetIdx()), '')
            if not sym:
                raise ValueError('dummy without glyph symbol')
            a.SetProp('atomLabel', sym)
    drawer = rdMolDraw2D.MolDraw2DCairo(768, 768)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2
    opts.padding = 0.1
    opts.explicitMethyl = False
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    png = drawer.GetDrawingText()
    coords = [(drawer.GetDrawCoords(i).x, drawer.GetDrawCoords(i).y)
              for i in range(mol.GetNumAtoms())]
    rnodes = [(i, coords[i]) for i, a in enumerate(mol.GetAtoms())
              if a.GetAtomicNum() == 0]
    if not rnodes:
        raise ValueError('no R-nodes')
    formula = rdMolDescriptors.CalcMolFormula(mol)
    record = {
        'rnode_atoms': [i for i, _ in rnodes],
        'rnode_coords_px': [[round(x, 1), round(y, 1)] for _, (x, y) in rnodes],
        'glyph_symbols': [mol.GetAtomWithIdx(i).GetProp('atomLabel')
                          for i, _ in rnodes],
        'coords_px': [[round(x, 1), round(y, 1)] for x, y in coords],
        'num_atoms': mol.GetNumAtoms(),
        'formula': formula,
        'width': 768, 'height': 768,
    }
    return record, png, mol


def main(limit=None):
    pool = json.load(open('/tmp/markush_pool.json'))
    items = sorted(pool.items())
    if limit:
        items = items[:limit]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'images').mkdir(exist_ok=True)
    (OUT / 'labels').mkdir(exist_ok=True)
    import hashlib
    records, rejected = [], []
    for key, scaffold in items:
        seed = 5
        try:
            record, png, mol = render_one(scaffold, seed)
        except ValueError as error:
            rejected.append({'scaffold': key[:50], 'reason': str(error)[:70]})
            continue
        rk = hashlib.sha256(key.encode()).hexdigest()[:32]
        png_path = OUT / 'images' / f'{rk}.png'
        png_path.write_bytes(png)
        record['file_path'] = str(png_path)
        record['record_key'] = f'markush_render_v1:{rk}'
        record['scaffold_key'] = key[:50]
        record['source'] = 'uspto-mol-m-54k numbered cxsmiles, self-rendered'
        (OUT / 'labels' / f'{rk}.json').write_text(json.dumps(record, indent=1) + '\n')
        records.append(record)
    print(json.dumps({'rendered': len(records), 'rejected': len(rejected)}), flush=True)
    json.dump({'records': records,
               'rejections': rejected}, open(OUT / 'generation_report.json', 'w'),
              indent=1)
    print('written:', OUT, flush=True)


if __name__ == '__main__':
    import sys
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(limit)
