"""54k CXSMILES → MarkushGenerator 渲染输入格式转换。

源：MarkushGrapher-2 parquet `cxsmiles` 列（[n*] 同位素 dummy +
|$label 槽|$ + Sg/m 扩展）。目标：裸 `*` + `|$label 槽|$`（CDK
dummyLabel 直接可读）+ Sg/m 原样保留。

输出 JSONL：{id, cxsmiles}，仅保留 RDKit 可解析且槽位数 == 原子数的条目。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

SNAP = Path('/home/dahuilangda/.cache/huggingface/hub/'
            'datasets--docling-project--MarkushGrapher-2-Datasets/'
            'snapshots/e90868cdd3b62f1fe175d9ede9e0c65485c4a96c')

ISOTOPE_DUMMY = re.compile(r'\[(\d+)\*]')


def strip_isotope_dummies(smiles: str) -> str:
    """[n*] → *（标签槽序与原子序不变，同位素只是编号，渲染层不需要）。"""
    return ISOTOPE_DUMMY.sub('*', smiles)


def validate(cxsmiles: str):
    """RDKit 可解析 + $ 槽数 == 原子数。返回 (ok, 原子数)。"""
    main = cxsmiles.split(' |')[0]
    mol = Chem.MolFromSmiles(main, sanitize=False)
    if mol is None:
        return False, 0
    m = re.search(r'\|\$([^$]*)\$\|?', cxsmiles)
    if m is None:
        return False, mol.GetNumAtoms()
    n_slots = len(m.group(1).split(';'))
    return n_slots == mol.GetNumAtoms(), mol.GetNumAtoms()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subdir', default='uspto-mol-m-54k')
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    files = sorted((SNAP / args.subdir).glob('*.parquet'))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_written = n_bad_parse = n_bad_slots = 0
    with out.open('w') as fo:
        for f in files:
            t = pq.read_table(f, columns=['id', 'cxsmiles'])
            for r in t.to_pylist():
                if args.limit and n_written >= args.limit:
                    break
                cx = str(r['cxsmiles'] or '')
                if '|' not in cx:
                    continue
                conv = strip_isotope_dummies(cx)
                ok, _ = validate(conv)
                if not ok:
                    if '$' in conv:
                        n_bad_slots += 1
                    else:
                        n_bad_parse += 1
                    continue
                fo.write(json.dumps({
                    'id': str(r['id']),
                    'cxsmiles': conv,
                    'smiles_primary': cx.split(' |')[0],
                }) + '\n')
                n_written += 1
    print(f'written={n_written} bad_parse={n_bad_parse} '
          f'bad_slots={n_bad_slots} -> {out}')


if __name__ == '__main__':
    main()
