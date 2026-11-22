"""Held-out markush render corpus: scaffolds disjoint from training pool.

The v2 training corpus = 17,072 scaffolds x 3 bond styles, all drawn from
the 54k train shard. Earlier evals took the last 300 records of the v1
corpus -- same scaffold, different drawing, i.e. scaffold contamination,
not a generalization evaluation. This script takes scaffolds from the three
protocol-level held-out test shards:
  m2s test (100 parseable) + uspto-markush test (70) all disjoint from the
  pool; 54 of the 54k test (200) are canon-fresh.
Three-level exclusion criteria: exact core in pool OR canonical core in
pool OR Murcko in pool.
Each scaffold renders 3 style variants (same parameters as the training
VARIANTS) -> ~650 doubly held-out records (unseen scaffold x unseen style
combination) for the held-out evaluation set.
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
MAX_SYMBOL_CHARS = 11   # same constraint as train_perception.load_records (CTC T=24)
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

    # training exclusion universe: exact / canonical / Murcko indices over all pool keys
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

    # training glyph vocabulary (evaluation symbols must be a subset of the
    # training charset; see the markush_head docstring). Same filtering as
    # load_records (<= 11 chars) -- the vocabulary is built from the records
    # that actually participated in training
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
            # Labels are paired by original SMILES atom order (the $ fields
            # follow exactly that order).
            # removeHs=False parse: bracket [H] atoms would be merged away by
            # the default removeHs and shift indices downstream; the plain *
            # dummy's isotope=0 would let an isotope join collapse multiple
            # sites into one symbol -- isotope joins are forbidden.
            # Consistency constraint: the render parse (removeHs=True) must
            # yield the same atom count, otherwise indices are misaligned ->
            # reject the whole row rather than guess.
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
            mol = Chem.MolFromSmiles(core)   # same parse as render_variant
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
                # the indexed position must still be a dummy
                # (hard check for index alignment)
                if not sym or mol.GetAtomWithIdx(i).GetAtomicNum() != 0:
                    labels = None
                    break
                labels[str(i)] = sym   # render_variant looks up by str(idx)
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
                # Murcko failure = third exclusion level unavailable ->
                # fail-closed rejection
                stats['parse_fail'] += 1
                continue
            # three-level disjointness: excluded if exact / canonical / Murcko hits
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
                record['core_smiles'] = canon_core   # for gold emit reconstruction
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
