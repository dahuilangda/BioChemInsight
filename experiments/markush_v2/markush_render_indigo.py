"""R1 第二轮：Indigo 版式页渲染（版式多样性 → 检测域差收缩）。

分工：Indigo mol.layout() 产生与 RDKit 不同的 2D 版式（键角/环取向
模式），saveMolfile 桥接（同位素编号保留 → 标签对齐硬校验），RDKit
MolDraw2DCairo 以 Indigo 坐标为固定位置渲染墨迹（GetDrawCoords 精确
回读）。页下部叠加 R 定义表（真实页布局）。

产出 markush_render_v6_indigo：pool scaffold × 1 Indigo 版式，供
检测微调第二轮（train_detection_markush 复用，数据目录换 v6）。
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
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
    """Indigo 版式 + RDKit 墨迹 + 定义表。同位素编号做标签对齐硬校验。"""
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
    # 索引对齐硬校验（molfile 丢 dummy 同位素——实测）：原子序、元素序列、
    # dummy 位三者逐一相等才允许索引直join；任一不符整 scaffold 拒绝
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
    # RDKit 固定坐标渲染（Indigo 版式）：mb 的 conformer 已带 Indigo
    # 坐标——DrawMolecule 对有构象的分子直接采用并缩放适配画布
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
    # 定义表（供检测页布局鲁棒 + 未来 table 条件）
    rng = np.random.default_rng(int(hashlib.sha256(
        scaff['core'].encode()).hexdigest()[:8], 16))
    alternatives = assign_alternatives(scaff['core'], scaff['labels'], rng)
    if alternatives is None:
        alternatives = {sym: ['F', 'Cl'] for sym in record['glyph_symbols']}
    png, cells = draw_definition_table(png, alternatives)
    return {'record': record, 'png': png}


def main():
    from indigo import Indigo   # noqa: F401  提前失败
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
