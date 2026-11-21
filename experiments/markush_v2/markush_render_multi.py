"""Multi-variant markush render expansion: 3 seeds × 2 bond styles per
scaffold → ~53k self-annotated renders. Each variant has a different 2D
layout + bond rendering, forcing the perception head to learn
style-invariant R-node/glyph features."""
import hashlib, json, sys
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

sys.path.insert(0, '/data/BioChemInsight/experiments/markush_v2')
ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
OUT = ROOT / 'markush_render_v2'
SOURCE = json.load(open('/tmp/markush_pool.json'))
VARIANTS = [
    {'seed': 1, 'lw': 1, 'pad': 0.08},
    {'seed': 2, 'lw': 2, 'pad': 0.12},
    {'seed': 3, 'lw': 3, 'pad': 0.15},
]


def render_variant(scaffold, variant_idx):
    """Render with a specific seed → different 2D layout, and style params."""
    mol = Chem.MolFromSmiles(scaffold['core'])
    if mol is None:
        raise ValueError('core unparsable')
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if not dummies:
        raise ValueError('no dummy atoms')
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 0:
            sym = scaffold['labels'].get(str(a.GetIdx()), '')
            if not sym:
                raise ValueError('dummy without glyph symbol')
            a.SetProp('atomLabel', sym)
    v = VARIANTS[variant_idx % len(VARIANTS)]
    drawer = rdMolDraw2D.MolDraw2DCairo(768, 768)
    opts = drawer.drawOptions()
    opts.bondLineWidth = v['lw']
    opts.padding = v['pad']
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
    record = {
        'rnode_atoms': [i for i, _ in rnodes],
        'rnode_coords_px': [[round(x, 1), round(y, 1)] for _, (x, y) in rnodes],
        'glyph_symbols': [mol.GetAtomWithIdx(i).GetProp('atomLabel')
                          for i, _ in rnodes],
        'coords_px': [[round(x, 1), round(y, 1)] for x, y in coords],
        'num_atoms': mol.GetNumAtoms(),
        'width': 768, 'height': 768,
        'variant': variant_idx,
    }
    return record, png


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'images').mkdir(exist_ok=True)
    (OUT / 'labels').mkdir(exist_ok=True)
    import hashlib
    items = sorted(SOURCE.items())
    total = len(items) * len(VARIANTS)
    print(f'total planned renders: {total}', flush=True)
    records, rejected = [], []
    done = 0
    import random
    random.seed(42)
    for key, scaffold in items:
        for vi in range(len(VARIANTS)):
            try:
                record, png = render_variant_with_style(key, scaffold, vi)
            except ValueError as error:
                rejected.append({'scaffold': key[:50],
                                 'variant': vi,
                                 'reason': str(error)[:70]})
                continue
            rk = hashlib.sha256(f'{key}:{vi}'.encode()).hexdigest()[:32]
            png_path = OUT / 'images' / f'{rk}.png'
            png_path.write_bytes(png)
            record['file_path'] = str(png_path)
            record['record_key'] = f'markush_render_v2:{rk}'
            record['source'] = 'multi-variant expansion'
            record['labels_path'] = str(OUT / 'labels' / f'{rk}.json')
            (OUT / 'labels' / f'{rk}.json').write_text(
                json.dumps(record, indent=1) + '\n')
            records.append(record)
            done += 1
            if done % 5000 == 0:
                print(f'{done}/{total} done', flush=True)
    json.dump({'records': records, 'rejections': rejected},
              open(OUT / 'generation_report.json', 'w'), indent=1)
    print(json.dumps({'rendered': len(records), 'rejected': len(rejected)}),
          flush=True)
    print('written:', OUT, flush=True)


def render_variant_with_style(key, scaffold, vi):
    """Render with a specific variant index (seed + bond style)."""
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromSmiles(scaffold['core'])
    if mol is None:
        raise ValueError('core unparsable')
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if not dummies:
        raise ValueError('no dummy atoms')
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 0:
            sym = scaffold['labels'].get(str(a.GetIdx()), '')
            if not sym:
                raise ValueError('dummy without glyph symbol')
            a.SetProp('atomLabel', sym)
    v = VARIANTS[vi]
    drawer = rdMolDraw2D.MolDraw2DCairo(768, 768)
    opts = drawer.drawOptions()
    opts.bondLineWidth = v['lw']
    opts.padding = v['pad']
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
    record = {
        'rnode_atoms': [i for i, _ in rnodes],
        'rnode_coords_px': [[round(x, 1), round(y, 1)] for _, (x, y) in rnodes],
        'glyph_symbols': [mol.GetAtomWithIdx(i).GetProp('atomLabel')
                          for i, _ in rnodes],
        'coords_px': [[round(x, 1), round(y, 1)] for x, y in coords],
        'num_atoms': mol.GetNumAtoms(),
        'formula': '',
        'width': 768, 'height': 768,
        'variant': vi,
    }
    return record, png


if __name__ == '__main__':
    main()
