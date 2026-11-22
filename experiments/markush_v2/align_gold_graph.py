"""Graph-to-image alignment: RANSAC similarity-transform matching between the
gold molecular graph (RDKit 2D embed) and the detected point set. Aligned
pages yield per-atom real-page supervision (element / bond order / aromatic).

Method:
1. Gold cxsmiles -> RDKit Compute2DCoords -> normalized gold coordinates
2. RANSAC: sample 3 gold points + 3 detected points -> similarity transform
   (reflection allowed; 2D depictions draw chiral mirror images) -> project
   all gold atoms -> greedy one-to-one inlier matching (eps = 0.45 l-hat)
3. Inlier ratio >= 0.8 -> least-squares refinement + rematch
Output: alignments.json {page: [{det,gold,elem}, ...], inlier, residual} --
itself the decisive measurement of how many real pages can carry per-atom
supervision.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from PIL import Image

RDLogger.DisableLog('rdApp.*')

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, '/data/BioChemInsight')
sys.path.insert(0, '/data/BioChemInsight/training/molsight_runtime')

import torch
from training.molsight_dense.inputs import native_input
from training.molsight_dense.model import sample_points
from evaluate_two_stage_joint import load_joint, page_rows

ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
CACHE = ROOT / 'm5_elements_hist' / 'cache'
OUT = ROOT / 'm5_align' / 'alignments.json'
DEVICE = 'cuda:0'
SEED = 47


def gold_coords(gold: str):
    """Dual layouts: default RDKit + CoordGen (different topological layouts
    double the alignment hypotheses; reflection is covered by the similarity
    transform -> 4 hypothesis bases per molecule)."""
    from rdkit.Chem import rdDepictor
    base = gold.split(' |')[0] if ' |' in gold else gold
    layouts = []
    for prefer in (False, True):
        for canon in (True, False):
            mol = Chem.MolFromSmiles(base)
            if mol is None:
                continue
            rdDepictor.SetPreferCoordGen(prefer)
            AllChem.Compute2DCoords(mol, canonOrient=canon)
            conf = mol.GetConformer()
            xy = np.array([[conf.GetAtomPosition(i).x,
                            conf.GetAtomPosition(i).y]
                           for i in range(mol.GetNumAtoms())])
            layouts.append(xy)
    if layouts:
        mol0 = Chem.MolFromSmiles(base)
        elems = [a.GetSymbol() for a in mol0.GetAtoms()]
        bonds = [(min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                  max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                  str(b.GetBondType()).split('.')[-1])
                 for b in mol0.GetBonds()]
        rdDepictor.SetPreferCoordGen(False)
        return layouts, elems, bonds
    return None, None, None

def _similarity(a: np.ndarray, b: np.ndarray, allow_reflection=True):
    """Kabsch similarity transform (rotation + scale + translation, with
    optional reflection): a -> b. Returns (R, s, t)."""
    ca, cb = a.mean(0), b.mean(0)
    a0, b0 = a - ca, b - cb
    scale = np.sqrt((b0 ** 2).sum() / max(1e-9, (a0 ** 2).sum()))
    H = a0.T @ b0
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, d if allow_reflection else 1])
    R = Vt.T @ D @ U.T
    return R, scale, cb - scale * R @ ca


def greedy_match(proj: np.ndarray, det: np.ndarray, eps: float):
    """Greedy one-to-one matching: |proj - det| < eps.
    Returns {gold_idx: det_idx}."""
    pairs = []
    for gi, g in enumerate(proj):
        for di, dpt in enumerate(det):
            dd = float(np.hypot(*(g - dpt)))
            if dd <= eps:
                pairs.append((dd, gi, di))
    pairs.sort()
    used_g, used_d, out = set(), set(), {}
    for dd, gi, di in pairs:
        if gi in used_g or di in used_d:
            continue
        used_g.add(gi)
        used_d.add(di)
        out[gi] = (di, dd)
    return out


def ransac_align(gold_layouts, gold_bonds, det_xy, iters=1600,
                 min_inlier=0.8):
    """Bond-seeded hypotheses (gold bonds x detected pairs within the bond
    length band) as the primary sampler, random triangles as the fallback;
    layouts compete and the best one wins. Returns {'matches', 'inlier',
    'residual_px', 'layout'} or None."""
    N = len(det_xy)
    d = np.hypot(det_xy[:, None, 0] - det_xy[None, :, 0],
                 det_xy[:, None, 1] - det_xy[None, :, 1])
    np.fill_diagonal(d, np.inf)
    ell = float(np.median(d.min(axis=1)))
    if not (0.005 < ell < 0.15):
        return None
    # isolated-point prefilter (rejected experimentally: 109 -> 86, it drops
    # genuine endpoints of sparse depictions) -- off by default
    import os as _os
    if _os.environ.get('ALIGN_PREFILTER') == '1':
        keep_mask = d.min(axis=1) <= 1.6 * ell
        if keep_mask.sum() < 4:
            return None
        keep_idx = np.nonzero(keep_mask)[0]
        det_xy = det_xy[keep_idx]
        N = len(det_xy)
        d = np.hypot(det_xy[:, None, 0] - det_xy[None, :, 0],
                     det_xy[:, None, 1] - det_xy[None, :, 1])
        np.fill_diagonal(d, np.inf)
    keep_idx = np.arange(len(det_xy))
    eps = 0.45 * ell
    rng = np.random.default_rng(SEED)
    cand_det = [(i, j, d[i, j]) for i in range(N)
                for j in range(i + 1, N) if 0.55 * ell <= d[i, j] <= 1.6 * ell]
    best = {'matches': {}, 'layout': None}

    def consider(g, proj):
        matches = greedy_match(proj, det_xy, eps)
        if len(matches) > len(best['matches']):
            best['matches'] = matches
            best['layout'] = g

    for g in gold_layouts:
        n = len(g)
        if n < 4 or N < n:
            continue
        gold_bond_list = [(a, b) for a, b, _t in gold_bonds
                          if a < n and b < n]
        for it in range(iters):
            if gold_bond_list and it % 2 == 0:
                ga, gb_ = gold_bond_list[rng.integers(0, len(gold_bond_list))]
                Lg = float(np.hypot(*(g[gb_] - g[ga])))
                if not cand_det:
                    continue
                p, q, Ld = cand_det[rng.integers(0, len(cand_det))]
                ang_g = np.arctan2(g[gb_, 1] - g[ga, 1],
                                   g[gb_, 0] - g[ga, 0])
                ang_d = np.arctan2(det_xy[q, 1] - det_xy[p, 1],
                                   det_xy[q, 0] - det_xy[p, 0])
                s = Ld / max(1e-9, Lg)
                dth = ang_d - ang_g
                R = np.array([[np.cos(dth), -np.sin(dth)],
                              [np.sin(dth), np.cos(dth)]])
                pts = g
                if rng.random() < 0.15:          # reflection variant
                    pts = g * np.array([1.0, -1.0])
                proj = (R @ pts.T).T * s + det_xy[p]
            else:
                gi3 = rng.choice(n, 3, replace=False)
                di3 = rng.choice(N, 3, replace=False)
                R, s, t = _similarity(g[gi3], det_xy[di3])
                proj = (R @ g.T).T * s + t
            consider(g, proj)

    if best['layout'] is None or len(best['matches']) < min_inlier * \
            len(best['layout']):
        return None
    matches = best['matches']
    g = best['layout']
    for _ in range(2):                            # least-squares refine + rematch
        gi_arr = np.array(sorted(matches))
        di_arr = np.array([matches[gi][0] for gi in gi_arr])
        R, s, t = _similarity(g[gi_arr], det_xy[di_arr])
        proj = (R @ g.T).T * s + t
        matches = greedy_match(proj, det_xy, eps)
    resid = float(np.mean([matches[gi][1] for gi in matches]))
    return {'matches': {int(gi): int(keep_idx[matches[gi][0]])
                        for gi in matches},
            'inlier': len(matches) / len(g), 'residual_px': resid * 768,
            'ell_norm': ell}


def main():
    torch.manual_seed(SEED)
    model, mh = load_joint(str(ROOT / 'm5_domain_joint5' / 'train' /
                                'joint5_final.pth'), 0.3)
    denom = page_rows()
    out = {}
    stats = {'aligned': 0, 'tested': 0, 'no_atoms': 0,
                 'skip_small_gold': 0}
    for ri, row in enumerate(denom):
        gold = row.get('cxsmiles_dataset') or ''
        layouts, gelems, gbonds = gold_coords(gold)
        if layouts is None:
            continue
        if len(gelems) < 6:
            stats['skip_small_gold'] += 1
            continue
        f = CACHE / f'p{ri:04d}.pt'
        if not f.exists():
            img = Image.open(io.BytesIO(row['page_image']['bytes']))
            image, _, _ = native_input(img, np.empty((0, 2)), 768,
                                       augment=False)
            t = image.unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                semantic = model.backbone.get_image_features(t)
                encoded = model.head.encode(t, semantic)
                try:
                    points, _ = model.head.peaks(encoded)
                except Exception:
                    points = torch.zeros((1, 0, 2), device=DEVICE)
                torch.save({'visual': encoded['visual'][0].half().cpu(),
                            'points': points[0].cpu()}, f)
        d = torch.load(f, map_location='cpu')
        det = d['points'].numpy()
        stats['tested'] += 1
        if len(det) == 0:
            stats['no_atoms'] += 1
            continue
        # bond-connectivity prefilter: keep points with bond connections
        # (removes text false positives); predict bonds on the current
        # points with the readout head, keep points with >= 1 bond
        try:
            vis_t = d['visual'].float().unsqueeze(0).to(DEVICE)
            pts_t = d['points'].to(DEVICE).unsqueeze(0)
            with torch.no_grad():
                feat = sample_points(vis_t, pts_t)
                four = coord_fourier(pts_t.float()).to(feat.dtype)
                nd = model.head.node(torch.cat([feat, four], dim=-1))
                nd = model.head.atom_transformer(nd)
                jb, _dd = model.head.bonds(vis_t, pts_t, nd, 768)
            cls = jb[0].argmax(-1).cpu()
            has_bond = (cls > 0).any(dim=-1).numpy()
            if has_bond.sum() >= 4:
                det = det[has_bond]
        except Exception:
            pass
        al = ransac_align(layouts, gbonds, det)
        if al is None:
            continue
        al['elems'] = [gelems[gi] for gi in sorted(al['matches'])]
        al['n_gold'] = len(layouts[0])
        out[str(ri)] = al
        stats['aligned'] += 1
        if stats['aligned'] % 25 == 0:
            print(f'  aligned {stats["aligned"]} / tested '
                  f'{stats["tested"]}', flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({'stats': stats, 'pages': out}, indent=1))
    print(json.dumps(stats), flush=True)


if __name__ == '__main__':
    main()
