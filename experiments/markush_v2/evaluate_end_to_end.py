"""End-to-end cross-domain real-page gate: strict / Tanimoto / sanitize
evaluation of a MolScribe checkpoint on the local MarkushGrapher-2 real-page
splits.

Run inside molscribe_ft_env (torch 2.1.2+cu121, matching MolScribe training):
  /home/dahuilangda/molsight_work/molscribe_ft_env/bin/python evaluate_end_to_end.py \
      --ckpt <swin_base_transformer_best.pth> \
      --splits ip5-markush,m2s,uspto-markush [--limit N]
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

_REPO = '/data/BioChemInsight/experiments/raster_to_coords/MolScribe'
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')

from molscribe import MolScribe

SNAP = Path('/home/dahuilangda/.cache/huggingface/hub/'
            'datasets--docling-project--MarkushGrapher-2-Datasets/'
            'snapshots/e90868cdd3b62f1fe175d9ede9e0c65485c4a96c')
OUT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1/m5_e2e_gate')
FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def standard_mol(smiles: str):
    """Parse + normalize (strip dummy isotopes, clear atom maps, disable
    isomerism) -> SMILES. Returns None on parse failure."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetIsotope(0)
        a.SetAtomMapNum(0)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    smi = Chem.MolToSmiles(mol, isomericSmiles=False)
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def tanimoto(smi_a: str, smi_b: str):
    a = Chem.MolFromSmiles(smi_a)
    b = Chem.MolFromSmiles(smi_b)
    if a is None or b is None:
        return None
    fa = FPGEN.GetFingerprint(a)
    fb = FPGEN.GetFingerprint(b)
    return DataStructs.TanimotoSimilarity(fa, fb)


def gold_primary(cxsmiles: str) -> str:
    return cxsmiles.split(' |')[0].strip()


def load_split(split: str, limit: int):
    import pyarrow.parquet as pq
    parquet = sorted((SNAP / split).glob('*.parquet'))
    rows = []
    for f in parquet:
        t = pq.read_table(f, columns=['id', 'page_image', 'cxsmiles'])
        rows.extend(t.to_pylist())
    if limit > 0:
        rows = rows[:limit]
    pages = []
    for r in rows:
        img = Image.open(io.BytesIO(r['page_image']['bytes'])).convert('RGB')
        gold = gold_primary(r['cxsmiles'])
        gold_std = standard_mol(gold)
        pages.append({'id': r['id'], 'image': np.asarray(img),
                      'gold': gold, 'gold_std': gold_std})
    return pages


def predict_all(model: MolScribe, pages: list, batch_size: int):
    preds = []
    t0 = time.monotonic()
    for i in range(0, len(pages), batch_size):
        batch = [p['image'] for p in pages[i:i + batch_size]]
        preds.extend(model.predict_images(batch, batch_size=batch_size))
        done = min(i + batch_size, len(pages))
        if done % (batch_size * 10) < batch_size or done == len(pages):
            rate = done / max(1e-6, time.monotonic() - t0)
            print(f'  {done}/{len(pages)} ({rate:.1f} pages/s)', flush=True)
    return preds


def score_split(model: MolScribe, split: str, limit: int, batch_size: int):
    pages = load_split(split, limit)
    print(f'{split}: {len(pages)} pages', flush=True)
    preds = predict_all(model, pages, batch_size)
    n_emit = n_both = n_strict = 0
    tanis = []
    rows = []
    for p, pred in zip(pages, preds):
        smi = (pred.get('smiles') or '').strip()
        pred_std = standard_mol(smi) if smi else None
        emit = pred_std is not None
        strict = bool(emit and p['gold_std'] is not None
                      and pred_std == p['gold_std'])
        tni = None
        if emit and p['gold_std'] is not None:
            tni = tanimoto(pred_std, p['gold_std'])
            n_both += 1
            if tni is not None:
                tanis.append(tni)
        n_emit += emit
        n_strict += strict
        rows.append({'id': p['id'], 'gold': p['gold'], 'pred': smi,
                     'strict': strict,
                     'tanimoto': round(tni, 4) if tni is not None else None})
    report = {
        'split': split, 'n': len(pages),
        'emit_rate': round(n_emit / len(pages), 4),
        'strict': n_strict,
        'strict_rate': round(n_strict / len(pages), 4),
        'tanimoto_mean': round(float(np.mean(tanis)), 4) if tanis else None,
        'tanimoto_median': round(float(np.median(tanis)), 4) if tanis else None,
        'n_tanimoto_pairs': len(tanis),
    }
    return report, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--splits', default='ip5-markush,m2s,uspto-markush')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--batch', type=int, default=16)
    args = ap.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = MolScribe(args.ckpt, device=device)
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt_stem = Path(args.ckpt).stem

    for split in args.splits.split(','):
        split = split.strip()
        if not split:
            continue
        report, rows = score_split(model, split, args.limit, args.batch)
        out = OUT / f'{split}_{ckpt_stem}.json'
        out.write_text(json.dumps({'report': report, 'pages': rows},
                                  indent=1) + '\n')
        print(json.dumps(report), flush=True)
        print(f'-> {out}', flush=True)


if __name__ == '__main__':
    main()
