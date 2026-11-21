"""M5 语义语料管线：渲染时按符号生成 (symbol → alternatives) 对并落盘
（DESIGN §3.5 替代集监督唯一稠密来源）。

扩展 markush_render：scaffold 渲染后用 PIL 在页面下方叠加 R 定义表
（真实 markush 页语义，供未来 table_cell 条件），每行
「SYM = alt1, alt2, …」；记录 cell bbox（table_cell 监督数据）。
每个符号的替代集经 RDKit 替换验证（化学有效硬保证）。

产出：
  markush_render_v5         训练语料（v2 pool 17,072 scaffold × 1 风格）
  markush_render_semheldout 语义 held-out（协议 test 分片未见 scaffold，
                            与感知 held-out 同一接受逻辑——三级不相交）
确定性：每 scaffold 的 rng = key 哈希种子，可复现。
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')

sys.path.insert(0, '/data/BioChemInsight/experiments/markush_v2')

ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
OUT_TRAIN = ROOT / 'markush_render_v5'
OUT_HELD = ROOT / 'markush_render_semheldout'
CANVAS = 1024          # 页面画布（表在下部；结构区仍 768）
MAX_SYMBOL_CHARS = 11
MAX_DUMMIES = 8


def draw_definition_table(png_bytes: bytes,
                          alternatives: dict[str, list[str]]):
    """在结构图下方叠加 R 定义表。返回 (新 PNG, cell 记录含 bbox)。"""
    base = Image.open(io.BytesIO(png_bytes)).convert('RGB')
    page = Image.new('RGB', (CANVAS, CANVAS), 'white')
    page.paste(base, (0, 0))
    draw = ImageDraw.Draw(page)
    cells = []
    y = 790.0
    line_h = 34.0
    x0 = 40.0
    for symbol in sorted(alternatives):
        text = f'{symbol} = ' + ', '.join(alternatives[symbol])
        left, top, right, bottom = draw.textbbox((x0, y), text)
        draw.text((x0, y), text, fill='black')
        cells.append({'bbox': [round(x0 / CANVAS, 4), round(y / CANVAS, 4),
                               round(right / CANVAS, 4),
                               round((bottom + 4) / CANVAS, 4)],
                      'text': text, 'symbol': symbol,
                      'alternatives': alternatives[symbol]})
        y += line_h
        if y > CANVAS - 20:
            break
    buf = io.BytesIO()
    page.save(buf, format='PNG')
    return buf.getvalue(), cells


def build_one(key: str, scaff: dict, rng, assign_variant: int = 0) -> dict | None:
    """单 scaffold 的语义渲染。assign_variant 决定替代集分配种子——
    同 scaffold 多变体分配使 scaffold→alternatives 查表失效（记忆捷径
    移除），读 defn 文本成为唯一可学策略。"""
    from markush_render_multi import render_variant
    from alternatives_gen import assign_alternatives
    mol = Chem.MolFromSmiles(scaff['core'])
    if mol is None:
        return None
    dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if not dummies or len(dummies) > MAX_DUMMIES:
        return None
    rng_assign = np.random.default_rng(int(hashlib.sha256(
        f'{key}|{assign_variant}'.encode()).hexdigest()[:8], 16))
    alternatives = assign_alternatives(scaff['core'], scaff['labels'],
                                       rng_assign)
    if not alternatives:
        return None
    try:
        record, png = render_variant(scaff, 0)
    except ValueError:
        return None
    # 全符号覆盖约束：每个渲染出的字形符号必须有替代集（语义监督完整性）
    if set(record['glyph_symbols']) != set(alternatives.keys()):
        return None
    syms = list(alternatives.keys())
    if max(len(s) for s in syms) > MAX_SYMBOL_CHARS:
        return None
    png, cells = draw_definition_table(png, alternatives)
    rk = hashlib.sha256(f'sem|{key}|{assign_variant}'.encode()).hexdigest()[:32]
    return {'record': record, 'png': png, 'rk': rk,
            'alternatives': alternatives, 'cells': cells,
            'core': scaff['core'], 'assign_variant': assign_variant}


def write_corpus(out_dir: Path, items: list[tuple[str, dict]], source: str,
                 assign_variant: int = 0):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'images').mkdir(exist_ok=True)
    (out_dir / 'labels').mkdir(exist_ok=True)
    records, rejected = [], []
    for key, scaff in items:
        seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        res = build_one(key, scaff, rng, assign_variant)
        if res is None:
            rejected.append(key[:50])
            continue
        rec = res['record']
        rk = res['rk']
        png_path = out_dir / 'images' / f'{rk}.png'
        png_path.write_bytes(res['png'])
        rec['file_path'] = str(png_path)
        rec['record_key'] = f'{out_dir.name}:{rk}'
        rec['scaffold_key'] = key[:50]
        rec['core_smiles'] = res['core']
        rec['variant'] = 0
        rec['alternatives'] = res['alternatives']
        rec['table_cells'] = res['cells']
        rec['source'] = source
        (out_dir / 'labels' / f'{rk}.json').write_text(
            json.dumps(rec, indent=1) + '\n')
        records.append(rec)
    json.dump({'records': records, 'rejected': len(rejected),
               'note': 'DESIGN §3.5: 替代集监督 100% 渲染器提供'},
              open(out_dir / 'generation_report.json', 'w'), indent=1)
    print(f'{out_dir.name}: rendered {len(records)} rejected {len(rejected)}',
          flush=True)
    return records


def murcko_mol(mol):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol,
                                                   includeChirality=False)
    except Exception:
        return None


def heldout_items():
    """test 分片重扫描：与 build_heldout_corpus 同一接受逻辑（索引配对
    + 原子数一致 + ≤8 dummy + 字符集 + 三级不相交），产出 scaffold 字典。"""
    pool = json.load(open('/tmp/markush_pool.json'))
    used_exact = set(pool)
    used_canon, used_murcko = set(), set()
    for key in pool:
        m = Chem.MolFromSmiles(key)
        if m is None:
            continue
        used_canon.add(Chem.MolToSmiles(m))
        mk = murcko_mol(m)
        if mk:
            used_murcko.add(mk)
    train_report = json.load(open(ROOT / 'markush_render_v2' /
                                  'generation_report.json'))
    charset = {ch for r in train_report['records']
               if max(len(s) for s in r['glyph_symbols']) <= MAX_SYMBOL_CHARS
               for sym in r['glyph_symbols'] for ch in sym}
    snap = Path('/home/dahuilangda/.cache/huggingface/hub/datasets--'
                'docling-project--MarkushGrapher-2-Datasets/snapshots/'
                'e90868cdd3b62f1fe175d9ede9e0c65485c4a96c')
    import pyarrow.parquet as pq
    items = []
    seen = set()
    for shard in ['uspto-mol-m-54k/test-00000-of-00001.parquet',
                  'm2s/test-00000-of-00001.parquet',
                  'uspto-markush/test-00000-of-00001.parquet']:
        table = pq.read_table(snap / shard, columns=['cxsmiles'])
        for numbered in table.column('cxsmiles').to_pylist():
            if not numbered or not isinstance(numbered, str) or \
                    '|$' not in numbered:
                continue
            m = re.search(r'\|\$([^$]*)\$', numbered)
            fields = m.group(1).split(';')
            core = numbered.split('|')[0].strip()
            params = Chem.SmilesParserParams()
            params.removeHs = False
            mol_raw = Chem.MolFromSmiles(core, params)
            if mol_raw is None:
                continue
            n_atoms = mol_raw.GetNumAtoms()
            if len(fields) > n_atoms and fields and fields[-1] == '':
                fields = fields[:-1]
            if len(fields) != n_atoms:
                continue
            mol = Chem.MolFromSmiles(core)
            if mol is None or mol.GetNumAtoms() != n_atoms:
                continue
            dummies = [a.GetIdx() for a in mol.GetAtoms()
                       if a.GetAtomicNum() == 0]
            if not dummies or len(dummies) > MAX_DUMMIES:
                continue
            labels = {}
            ok = True
            for i in dummies:
                sym = fields[i] if i < len(fields) else ''
                if not sym or mol.GetAtomWithIdx(i).GetAtomicNum() != 0:
                    ok = False
                    break
                labels[str(i)] = sym
            if not ok:
                continue
            syms = [labels[str(i)] for i in dummies]
            if max(len(s) for s in syms) > MAX_SYMBOL_CHARS:
                continue
            if any(ch not in charset for s in syms for ch in s):
                continue
            canon_core = Chem.MolToSmiles(mol)
            if canon_core in seen:
                continue
            mk = murcko_mol(mol)
            if (core in used_exact or canon_core in used_canon or
                    (mk and mk in used_murcko)):
                continue
            seen.add(canon_core)
            used_exact.add(core)
            used_canon.add(canon_core)
            if mk:
                used_murcko.add(mk)
            items.append((canon_core, {'core': core, 'labels': labels,
                                       'n_dummies': len(dummies)}))
    print(f'语义 held-out 候选: {len(items)} scaffold', flush=True)
    return items


def main():
    pool = json.load(open('/tmp/markush_pool.json'))
    # 变体由 argv[1] 选择（0=既有 v5；1=同 scaffold 新替代集分配 → v5b）
    variant = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if variant == 0:
        write_corpus(OUT_TRAIN, sorted(pool.items()),
                     'semantic corpus: scaffold + R-definition table + '
                     '(symbol->alternatives) self-annotation')
        write_corpus(OUT_HELD, heldout_items(),
                     'semantic held-out: protocol test-shard scaffolds, '
                     'pool-disjoint')
    elif variant == -1:
        # 评测扩展：held-out scaffold × 分配变体 1..3（符号 500+ 可分辨性）
        out_ext = ROOT / 'markush_render_semheldout_ext'
        merged = []
        for av in (1, 2, 3, 4, 5):
            merged += write_corpus(out_ext, heldout_items(),
                                   'semantic held-out EXT: assign variants '
                                   '1..5 per scaffold (500+ symbols)', av)
        json.dump({'records': merged,
                   'note': 'EXT: 3 assignment variants per scaffold'},
                  open(out_ext / 'generation_report.json', 'w'), indent=1)
        print(f'EXT merged records: {len(merged)}', flush=True)
    else:
        # variant 1→v5b, 2→v5c, 3→v5d …（各变体独立输出目录）
        suffix = chr(ord('b') + variant - 1)
        out_v = ROOT / f'markush_render_v5{suffix}'
        write_corpus(out_v, sorted(pool.items()),
                     f'semantic corpus assign-variant {variant}: 同 scaffold '
                     '新替代集分配（查表失效 → 强制读 defn）', variant)
        # semheldout 不重建：评测集替代集分配保持既有口径（AR 基线可比）


if __name__ == '__main__':
    main()
