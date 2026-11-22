"""Semantic corpus pipeline: generates (symbol -> alternatives) pairs at
render time and writes them to disk (dense source of alternatives
supervision).

Extends markush_render: after rendering the scaffold, overlays an R
definition table below the structure with PIL (real markush-page semantics,
for future table_cell conditioning), one line per entry, "SYM = alt1,
alt2, ..."; records cell bboxes (table_cell supervision data). Each
symbol's alternatives are validated by RDKit substitution (hard
chemical-validity guarantee).

Outputs:
  markush_render_v5         training corpus (v2 pool 17,072 scaffolds x 1 style)
  markush_render_semheldout semantic held-out (unseen scaffolds from the
                            protocol test shards; same acceptance logic as
                            the perception held-out -- three-level disjointness)
Determinism: each scaffold's rng is seeded from the key hash; reproducible.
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
CANVAS = 1024          # page canvas (table in the lower part; structure area still 768)
MAX_SYMBOL_CHARS = 11
MAX_DUMMIES = 8


def draw_definition_table(png_bytes: bytes,
                          alternatives: dict[str, list[str]]):
    """Overlay the R definition table below the structure. Returns the new
    PNG and the cell records (with bboxes)."""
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
    """Semantic render of a single scaffold. assign_variant decides the
    alternatives-assignment seed -- multiple assignment variants per scaffold
    invalidate the scaffold -> alternatives lookup table (removes the
    memorization shortcut), making reading the definition text the only
    learnable strategy."""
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
    # full-symbol coverage constraint: every rendered glyph symbol must have
    # alternatives (semantic supervision completeness)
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
               'note': 'alternatives supervision provided 100% by the renderer'},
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
    """Rescan of the test shards: same acceptance logic as
    build_heldout_corpus (index pairing + matching atom counts + <= 8
    dummies + charset + three-level disjointness); produces the scaffold
    dictionary."""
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
    print(f'semantic held-out candidates: {len(items)} scaffolds', flush=True)
    return items


def main():
    pool = json.load(open('/tmp/markush_pool.json'))
    # variant selected by argv[1] (0 = existing v5; 1 = new alternatives
    # assignment for the same scaffolds -> v5b)
    variant = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if variant == 0:
        write_corpus(OUT_TRAIN, sorted(pool.items()),
                     'semantic corpus: scaffold + R-definition table + '
                     '(symbol->alternatives) self-annotation')
        write_corpus(OUT_HELD, heldout_items(),
                     'semantic held-out: protocol test-shard scaffolds, '
                     'pool-disjoint')
    elif variant == -1:
        # evaluation extension: held-out scaffolds x assignment variants 1..3
        # (500+ symbols for discriminability)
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
        # variant 1 -> v5b, 2 -> v5c, 3 -> v5d, ... (independent output dir
        # per variant)
        suffix = chr(ord('b') + variant - 1)
        out_v = ROOT / f'markush_render_v5{suffix}'
        write_corpus(out_v, sorted(pool.items()),
                     f'semantic corpus assign-variant {variant}: new '
                     'alternatives assignment for the same scaffolds '
                     '(lookup table invalidated -> forced to read defn)',
                     variant)
        # semheldout is not rebuilt: the evaluation set keeps its existing
        # alternatives assignment (comparable AR baseline)


if __name__ == '__main__':
    main()
