"""Held-out markush render corpus: scaffolds disjoint from training pool.

v2 训练语料 = 17,072 scaffold × 3 bond styles，全部出自 54k train 分片。
此前 eval 取 v1 语料尾部 300 条——同 scaffold 不同画法，属 scaffold 污染，
不是泛化评测。本脚本从协议级 held-out 的三个 test 分片取 scaffold：
  m2s test (100 可解析) + uspto-markush test (70) 全部与 pool 不相交；
  54k test (200) 中 54 条 canon-fresh。
排除判据三级：精确 core ∈ pool ∨ canonical core ∈ pool ∨ Murcko ∈ pool。
每 scaffold 渲染 3 个风格 variant（与训练 VARIANTS 同参数）→ ~650 条
双重建构（未见 scaffold × 未见风格组合）的 held-out 评测集。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')

sys.path.insert(0, '/data/BioChemInsight/experiments/markush_v2')

ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
OUT = ROOT / 'markush_render_heldout'
POOL = json.load(open('/tmp/markush_pool.json'))
N_VARIANTS = 3
MAX_SYMBOL_CHARS = 11   # 与 train_perception.load_records 同约束 (CTC T=24)
SHARDS = ['uspto-mol-m-54k/test-00000-of-00001.parquet',
          'm2s/test-00000-of-00001.parquet',
          'uspto-markush/test-00000-of-00001.parquet']


def murcko_mol(mol):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return None


def main():
    from markush_render_multi import render_variant
    import hashlib

    # 训练排除宇宙：pool 全 key 的精确 / canonical / Murcko 索引
    used_exact = set(POOL)
    used_canon, used_murcko = set(), set()
    for key in POOL:
        m = Chem.MolFromSmiles(key)
        if m is None:
            continue
        used_canon.add(Chem.MolToSmiles(m))
        mk = murcko_mol(m)
        if mk:
            used_murcko.add(mk)
    print(f'exclusion universe: {len(used_exact)} exact / '
          f'{len(used_canon)} canon / {len(used_murcko)} murcko', flush=True)

    # 训练字形词表（评测符号必须 ⊆ 训练 charset，见 markush_head docstring）。
    # 与 load_records 同过滤（≤11 字符）——词表由实际参与训练的记录构成
    train_report = json.load(open(ROOT / 'markush_render_v2' /
                                  'generation_report.json'))
    train_charset = {ch for r in train_report['records']
                     if max(len(s) for s in r['glyph_symbols']) <= MAX_SYMBOL_CHARS
                     for sym in r['glyph_symbols'] for ch in sym}

    snap = Path('/home/dahuilangda/.cache/huggingface/hub/datasets--'
                'docling-project--MarkushGrapher-2-Datasets/snapshots/'
                'e90868cdd3b62f1fe175d9ede9e0c65485c4a96c')
    import pyarrow.parquet as pq

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'images').mkdir(exist_ok=True)
    (OUT / 'labels').mkdir(exist_ok=True)

    records, rejected = [], []
    stats = {'rows': 0, 'parse_fail': 0, 'in_pool': 0, 'charset': 0,
             'render_fail': 0, 'accepted_scaffolds': 0}
    for shard_name in SHARDS:
        table = pq.read_table(snap / shard_name, columns=['cxsmiles'])
        fresh_here = 0
        for numbered in table.column('cxsmiles').to_pylist():
            stats['rows'] += 1
            if not numbered or not isinstance(numbered, str) or '|$' not in numbered:
                stats['parse_fail'] += 1
                continue
            m = re.search(r'\|\$([^$]*)\$', numbered)
            fields = m.group(1).split(';')
            core = numbered.split('|')[0].strip()
            # 标签按原始 SMILES 原子序（$ fields 即按此序）索引配对。
            # removeHs=False 解析：bracket [H] 会被默认 removeHs 合并、
            # 索引后移（REVIEW HIGH：plain * dummy 的 isotope=0 会让
            # isotope join 把多位点坍缩成同一符号——禁止 isotope join）。
            # 一致性约束：渲染解析（removeHs=True）必须同原子数，否则
            # 索引错位 → 整行拒绝，不猜测。
            params = Chem.SmilesParserParams()
            params.removeHs = False
            mol_raw = Chem.MolFromSmiles(core, params)
            if mol_raw is None:
                stats['parse_fail'] += 1
                continue
            n_atoms = mol_raw.GetNumAtoms()
            if len(fields) > n_atoms and fields and fields[-1] == '':
                fields = fields[:-1]
            if len(fields) != n_atoms:
                stats['parse_fail'] += 1
                continue
            mol = Chem.MolFromSmiles(core)   # render_variant 同一解析方式
            if mol is None or mol.GetNumAtoms() != n_atoms:
                stats['parse_fail'] += 1
                continue
            dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
            if not dummies or len(dummies) > 8:
                stats['parse_fail'] += 1
                continue
            labels = {}
            for i in dummies:
                sym = fields[i] if i < len(fields) else ''
                # 索引处必须仍是 dummy（索引对齐的硬校验）
                if not sym or mol.GetAtomWithIdx(i).GetAtomicNum() != 0:
                    labels = None
                    break
                labels[str(i)] = sym   # render_variant 以 str(idx) 查表
            if labels is None:
                stats['parse_fail'] += 1
                continue
            syms = [labels[str(i)] for i in dummies]
            if max(len(s) for s in syms) > MAX_SYMBOL_CHARS:
                stats['charset'] += 1
                continue
            if any(ch not in train_charset for s in syms for ch in s):
                stats['charset'] += 1
                continue
            canon_core = Chem.MolToSmiles(mol)
            mk = murcko_mol(mol)
            if mk is None:
                # Murcko 失败 = 第三级排除不可用 → fail-closed 拒绝
                stats['parse_fail'] += 1
                continue
            # 三级不相交性：精确 / canonical / Murcko 任一命中即排除
            if (core in used_exact or canon_core in used_canon or
                    (mk and mk in used_murcko)):
                stats['in_pool'] += 1
                continue
            scaffold = {'core': core, 'labels': labels,
                        'n_dummies': len(dummies)}
            scaffold_key = canon_core
            used_exact.add(core)
            used_canon.add(canon_core)
            if mk:
                used_murcko.add(mk)
            rk = hashlib.sha256(scaffold_key.encode()).hexdigest()[:32]
            ok_variants = 0
            for vi in range(N_VARIANTS):
                try:
                    record, png = render_variant(scaffold, vi)
                except ValueError as error:
                    rejected.append({'scaffold': scaffold_key[:50],
                                     'reason': str(error)[:70]})
                    stats['render_fail'] += 1
                    break
                suffix = f'{rk}v{vi}'
                png_path = OUT / 'images' / f'{suffix}.png'
                png_path.write_bytes(png)
                record['file_path'] = str(png_path)
                record['record_key'] = f'markush_render_heldout:{suffix}'
                record['scaffold_key'] = scaffold_key[:50]
                record['core_smiles'] = canon_core   # 金标 emit 重建用
                record['variant'] = vi
                record['source'] = (f'{shard_name} test scaffold, '
                                    'pool-disjoint (exact+canon+murcko)')
                (OUT / 'labels' / f'{suffix}.json').write_text(
                    json.dumps(record, indent=1) + '\n')
                records.append(record)
                ok_variants += 1
            if ok_variants:
                stats['accepted_scaffolds'] += 1
                fresh_here += 1
        print(f'  {shard_name}: fresh scaffolds {fresh_here}, '
              f'records so far {len(records)}', flush=True)

    json.dump({'records': records, 'rejections': rejected, 'stats': stats,
               'disjointness': 'exact+canonical+murcko vs full 17778-key '
                               'train pool; scaffolds from protocol-held-out '
                               'test shards'},
              open(OUT / 'generation_report.json', 'w'), indent=1)
    print(json.dumps({'heldout_records': len(records),
                      'heldout_scaffolds': stats['accepted_scaffolds'],
                      'stats': stats}), flush=True)


if __name__ == '__main__':
    main()
