"""R1 round two: Indigo-layout page rendering (layout diversity shrinks the
detection domain gap).

Division of labor: Indigo mol.layout() produces 2D layouts different from
RDKit (bond-angle / ring-orientation patterns); saveMolfile bridges them
(isotope numbering preserved -> hard label-alignment check); RDKit
MolDraw2DCairo renders the ink with Indigo coordinates as fixed positions
(exact readback via GetDrawCoords). An R definition table is overlaid at
the bottom of the page (real-page layout).

Output markush_render_v6_indigo: pool scaffolds x 1 Indigo layout, for
detection fine-tuning round two (train_detection_markush reused with the
data directory switched to v6).
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog('rdApp.*')

sys.path.insert(0, '/data/BioChemInsight/experiments/markush_v2')

ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
OUT = ROOT / 'markush_render_v6_indigo'
CANVAS = 1024
MAX_DUMMIES = 8
MAX_SYMBOL_CHARS = 11


def render_indigo_page(scaff: dict) -> dict | None:
    """Indigo layout + RDKit ink + definition table. Isotope numbering serves
    as the hard label-alignment check."""
    from indigo import Indigo
    from markush_render_semantic import draw_definition_table
    from alternatives_gen import assign_alternatives

    mol_rd = Chem.MolFromSmiles(scaff['core'])
    if mol_rd is None:
        return None
    dummies = [a.GetIdx() for a in mol_rd.GetAtoms()
               if a.GetAtomicNum() == 0]
    if not dummies or len(dummies) > MAX_DUMMIES:
        return None
    idx_label = dict(scaff['labels'])

    indigo = Indigo()
    im = indigo.loadMolecule(scaff['core'])
    try:
        im.layout()
    except Exception:
        return None
    tmp_molfile = Path('/tmp') / f'indigo_{abs(hash(scaff["core"]))}.mol'
    im.saveMolfile(str(tmp_molfile))
    molblock = tmp_molfile.read_text()
    tmp_molfile.unlink()
    mb = Chem.MolFromMolBlock(molblock, removeHs=False)
    if mb is None or mb.GetNumAtoms() != mol_rd.GetNumAtoms():
        return None
    # hard index-alignment check (the molfile drops dummy isotopes --
    # verified empirically): atom counts, element sequences, and dummy
    # positions must all match element-wise before a direct index join is
    # allowed; any mismatch rejects the whole scaffold
    rd_elems = [a.GetSymbol() for a in mol_rd.GetAtoms()]
    mb_elems = [a.GetSymbol() for a in mb.GetAtoms()]
    mb_dummies = [a.GetIdx() for a in mb.GetAtoms() if a.GetAtomicNum() == 0]
    if rd_elems != mb_elems or mb_dummies != dummies:
        return None
    for i in mb_dummies:
        sym = idx_label.get(str(i), '')
        if not sym:
            return None
        mb.GetAtomWithIdx(i).SetProp('atomLabel', sym)
    # RDKit fixed-coordinate rendering (Indigo layout): mb's conformer
    # already carries the Indigo coordinates -- DrawMolecule adopts them
    # directly for molecules with a conformer and scales to fit the canvas
    drawer = rdMolDraw2D.MolDraw2DCairo(768, 768)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2
    opts.padding = 0.1
    opts.explicitMethyl = False
    drawer.DrawMolecule(mb)
    drawer.FinishDrawing()
    png = drawer.GetDrawingText()
    coords = [(drawer.GetDrawCoords(i).x, drawer.GetDrawCoords(i).y)
              for i in range(mb.GetNumAtoms())]
    rnodes = [(i, coords[i]) for i in mb_dummies]
    record = {
        'rnode_atoms': [i for i, _ in rnodes],
        'rnode_coords_px': [[round(x, 1), round(y, 1)] for _, (x, y) in rnodes],
        'glyph_symbols': [mb.GetAtomWithIdx(i).GetProp('atomLabel')
                          for i, _ in rnodes],
        'coords_px': [[round(x, 1), round(y, 1)] for x, y in coords],
        'num_atoms': mb.GetNumAtoms(),
        'width': 768, 'height': 768,
    }
    # definition table (robustifies detection to page layout + future table conditioning)
    rng = np.random.default_rng(int(hashlib.sha256(
        scaff['core'].encode()).hexdigest()[:8], 16))
    alternatives = assign_alternatives(scaff['core'], scaff['labels'], rng)
    if alternatives is None:
        alternatives = {sym: ['F', 'Cl'] for sym in record['glyph_symbols']}
    png, cells = draw_definition_table(png, alternatives)
    return {'record': record, 'png': png}


def main():
    from indigo import Indigo   # noqa: F401  fail early
    pool = json.load(open('/tmp/markush_pool.json'))
    items = sorted(pool.items())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'images').mkdir(exist_ok=True)
    (OUT / 'labels').mkdir(exist_ok=True)
    records, rejected = [], 0
    for key, scaff in items:
        try:
            res = render_indigo_page(scaff)
        except Exception:
            res = None
        if res is None:
            rejected += 1
            continue
        rec = res['record']
        rk = hashlib.sha256(f'indigo|{key}'.encode()).hexdigest()[:32]
        png_path = OUT / 'images' / f'{rk}.png'
        png_path.write_bytes(res['png'])
        rec['file_path'] = str(png_path)
        rec['record_key'] = f'markush_render_v6_indigo:{rk}'
        rec['scaffold_key'] = key[:50]
        rec['core_smiles'] = Chem.MolToSmiles(Chem.MolFromSmiles(scaff['core']))
        rec['source'] = 'Indigo layout + RDKit ink, definition table'
        (OUT / 'labels' / f'{rk}.json').write_text(
            json.dumps(rec, indent=1) + '\n')
        records.append(rec)
        if len(records) % 4000 == 0:
            print(f'rendered {len(records)}', flush=True)
    json.dump({'records': records, 'rejected': rejected},
              open(OUT / 'generation_report.json', 'w'), indent=1)
    print(json.dumps({'rendered': len(records), 'rejected': rejected}),
          flush=True)


if __name__ == '__main__':
    main()
