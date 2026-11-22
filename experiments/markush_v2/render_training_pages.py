"""Render synthetic training pages from the USPTO mol-m CXSMILES corpus.

The pipeline renders each scaffold with CDK (via the MarkushGenerator
Depictor), parses the written V3000 molfile for atom coordinates and
bonds, composes a page with distractor text below the structure, applies
scan-degradation augmentation, and writes a MolScribe-format training
CSV (file_path, SMILES, node_coords, edges).

Coordinate semantics match the MolScribe training contract: coordinates
are min-max normalized per molecule by the data pipeline, so any uniform
scale works; the y axis must follow the image convention handled by
`normalize_nodes`.

Usage:
    python render_training_pages.py --inputs cxsmiles.jsonl --out <dir> \
        --limit 500 [--workers 12]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
import concurrent.futures
from pathlib import Path

import cairosvg

MG_ROOT = Path('/tmp/MarkushGenerator')
DEPICTOR_DIR = MG_ROOT / 'markushgenerator' / 'image_generation'
REPO_DATA = MG_ROOT / 'data' / 'dataset'


def v3000_parse(mol_path: Path):
    """Parse a V3000 molfile into atom and bond lists.

    Returns (atoms, bonds) where atoms are dicts with symbol, isotope
    (R-group number or None), alias, x, y; bonds are (a, b, type) with
    type in {1,2,3,4} and attachment bonds skipped.
    """
    lines = mol_path.read_text().splitlines()
    in_atom = in_bond = False
    atoms, bonds = [], []
    for ln in lines:
        s = ln.strip()
        if s.startswith('M  V30 BEGIN ATOM'):
            in_atom, in_bond = True, False
            continue
        if s.startswith('M  V30 BEGIN BOND'):
            in_atom, in_bond = False, True
            continue
        if s.startswith('M  V30 END ATOM'):
            in_atom = False
            continue
        if s.startswith('M  V30 END BOND'):
            in_bond = False
            continue
        if s.startswith('M  V30 COUNTS') or not s.startswith('M  V30 '):
            continue
        body = s[len('M  V30 '):]
        parts = body.split()
        if in_atom and len(parts) >= 4:
            idx, symbol, x, y = parts[0], parts[1], parts[2], parts[3]
            isotope = None
            alias = None
            m = re.search(r'RGROUPS=\(1 (\d+)\)', body)
            if m:
                isotope = int(m.group(1))
            if symbol == 'R#':
                symbol = '*'
            m_alias = re.search(r'^(?:A:)?(\S+)$', symbol)
            if symbol.startswith('_'):
                alias = symbol
                symbol = '*'
            atoms.append({'idx': int(idx), 'symbol': symbol,
                          'isotope': isotope, 'alias': alias,
                          'x': float(x), 'y': float(y)})
        elif in_bond and len(parts) >= 3 and 'ATTACH' not in body.upper():
            t = int(parts[1])
            a, b = int(parts[2]), int(parts[3])
            bonds.append((a, b, t))
    return atoms, bonds


def element_sequence(atoms):
    """(symbol, isotope) sequence for order verification against SMILES."""
    return [(a['symbol'], a['isotope']) for a in atoms]


def smiles_sequence(smiles: str):
    """(symbol, isotope) sequence parsed from the primary SMILES."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return None
    out = []
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        if a.GetAtomicNum() == 0:
            sym = '*'
        iso = a.GetIsotope() or None
        out.append((sym, iso))
    return out


def render_one(item, dataset: str):
    """Render one CXSMILES entry via the CDK Depictor. Returns bool."""
    cmd = (f'java -cp "../../lib/*":. Depictor "{item["cxsmiles"]}" '
           f'"{item["id"]}" "{dataset}"')
    proc = subprocess.run(cmd, shell=True, cwd=DEPICTOR_DIR,
                          capture_output=True, timeout=30)
    return proc.returncode == 0


def compose_page(struct_png, rng):
    """Paste the structure on a white canvas with text distractors below."""
    from PIL import Image, ImageDraw
    from augment_realistic import augment_realistic

    sw, sh = struct_png.size
    canvas_w = int(max(760, min(1100, sw * rng.uniform(1.15, 1.6))))
    canvas_h = int(canvas_w * rng.uniform(0.9, 1.25))
    page = Image.new('RGB', (canvas_w, canvas_h), 'white')
    ox = rng.randint(8, max(9, canvas_w - sw - 8))
    oy = rng.randint(8, max(9, max(8, (canvas_h - sh) // 3)))
    page.paste(struct_png, (ox, oy))

    # Distractor definition text under the structure, patent-style lines
    draw = ImageDraw.Draw(page)
    ty = min(canvas_h - 20, oy + sh + rng.randint(20, 60))
    n_lines = rng.randint(1, 4)
    for _ in range(n_lines):
        pieces = [f'{rng.choice(["R", "X", "Y", "Z", "A", "B"])}'
                  f'{rng.randint(1, 40)} is ' +
                  ', '.join(rng.sample(
                      ['methyl', 'ethyl', 'propyl', 'phenyl', 'halogen',
                       'hydroxy', 'amino', 'carboxyl', 'cycloalkyl'],
                      k=rng.randint(1, 3)))
                  for _ in range(rng.randint(1, 2))]
        line = '; '.join(pieces) + ';'
        draw.text((ox + rng.randint(0, 40), ty), line, fill=(20, 20, 20))
        ty += rng.randint(24, 40)
        if ty > canvas_h - 16:
            break

    if rng.random() < 0.7:
        page = page.rotate(rng.uniform(-1.2, 1.2), fillcolor='white',
                           resample=Image.BICUBIC)
    page = augment_realistic(page, rng)
    return page


def build_rows(inputs, out_dir: Path, dataset: str, workers: int):
    """Render, compose, verify, and collect training rows."""
    import random
    from PIL import Image

    svg_dir = REPO_DATA / dataset / 'images'
    mol_dir = REPO_DATA / dataset / 'molfiles'
    svg_dir.mkdir(parents=True, exist_ok=True)
    mol_dir.mkdir(parents=True, exist_ok=True)
    img_out = out_dir / 'images'
    img_out.mkdir(parents=True, exist_ok=True)

    # Compile the Depictor once; the reference pipeline recompiles per call.
    subprocess.run('javac -cp "../../lib/*":. Depictor.java', shell=True,
                   cwd=DEPICTOR_DIR, capture_output=True, timeout=60)

    rows, rejects = [], []
    rng = random.Random(47)

    def work(item):
        ok = render_one(item, dataset)
        return item, ok

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(work, item) for item in inputs]
        for n, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            item, ok = fut.result()
            rid = str(item['id'])
            mol_path = mol_dir / f'{rid}.mol'
            svg_path = svg_dir / f'{rid}.svg'
            if not ok or not mol_path.exists() or not svg_path.exists():
                rejects.append({'id': rid, 'stage': 'render'})
                continue
            try:
                atoms, bonds = v3000_parse(mol_path)
                got = element_sequence(atoms)
                want = smiles_sequence(item['smiles_primary'])
                if want is None or got != want:
                    rejects.append({'id': rid, 'stage': 'atom_order'})
                    continue
                png_bytes = cairosvg.svg2png(
                    url=str(svg_path), output_width=512, output_height=512,
                    background_color='white')
                struct = Image.open(io.BytesIO(png_bytes)).convert('RGB')
                page = compose_page(struct, rng)
                img_path = img_out / f'{rid}.png'
                page.save(img_path)
                coords = [[a['x'], a['y']] for a in atoms]
                edges = [[a - 1, b - 1, t] for a, b, t in bonds]
                rows.append({'file_path': str(img_path),
                             'SMILES': item['smiles_primary'],
                             'node_coords': repr(coords),
                             'edges': repr([tuple(e) for e in edges])})
            except Exception as exc:
                rejects.append({'id': rid, 'stage': f'build:{type(exc).__name__}'})
            if n % 200 == 0:
                print(f'{n}/{len(inputs)} rendered, {len(rows)} rows, '
                      f'{len(rejects)} rejects', flush=True)
    return rows, rejects


def self_check(rows):
    """Verify atom-token count equals coordinate count for every row."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    bad = []
    for r in rows:
        mol = Chem.MolFromSmiles(r['SMILES'], sanitize=False)
        n = mol.GetNumAtoms() if mol else -1
        coords = eval(r['node_coords'])
        if n != len(coords):
            bad.append(r['file_path'])
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dataset', default='train54k_synth')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.inputs)]
    if args.limit:
        items = items[:args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, rejects = build_rows(items, out_dir, args.dataset, args.workers)
    bad = self_check(rows)
    if bad:
        print(f'{len(bad)} rows failed the coordinate self-check')

    csv_path = out_dir / 'synthetic.csv'
    with csv_path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['file_path', 'SMILES',
                                          'node_coords', 'edges'])
        w.writeheader()
        w.writerows(rows)
    (out_dir / 'rejects.json').write_text(json.dumps(rejects, indent=1))
    print(f'rows={len(rows)} rejects={len(rejects)} -> {csv_path}')


if __name__ == '__main__':
    main()
