"""Convert 54k CXSMILES into the MarkushGenerator rendering input format.

Source: the MarkushGrapher-2 parquet `cxsmiles` column ([n*] isotope dummies
+ |$label slots|$ + Sg/m extensions). Target: bare `*` + `|$label slots|$`
(readable directly as CDK dummyLabel) + Sg/m kept as-is.

Output JSONL: {id, cxsmiles}; keeps only entries that RDKit can parse and
whose slot count == atom count.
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
    """[n*] -> * (label slot order and atom order unchanged; the isotope is
    just a number that the rendering layer does not need)."""
    return ISOTOPE_DUMMY.sub('*', smiles)


def validate(cxsmiles: str):
    """RDKit-parseable + $ slot count == atom count. Returns (ok, atom count)."""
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
