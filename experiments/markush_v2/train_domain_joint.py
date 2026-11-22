"""Joint domain adaptation: engineered detection head + geometric
augmentation + real-page calibration.

On top of joint_final:
1. model.head is swapped for DetectionHead (CenterNet-style detection trunk
   + Fourier geometric readout); compatible weights load with strict=False
   (center/offset/node fresh, the rest inherited)
2. Geometric augmentation enabled: keypoints=(coords+rnode_coords) are
   merged and passed to native_input (augment=True takes the molsight_spatial
   geometric branch and transforms them in sync; previously the keypoints
   were not passed in, so the geometric augmentation was entirely inactive)
3. Four-way supervision (detection gamma=1 / readout / rnode / CTC), with
   real-page calibration embedded
"""
from __future__ import annotations

import dataclasses
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, '/data/BioChemInsight')
sys.path.insert(0, '/data/BioChemInsight/training/molsight_runtime')

from PIL import Image
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

from training.molsight_dense.artifact import load_artifact
from training.molsight_dense.inputs import native_input
from training.molsight_dense.model import sample_points
from training.molsight_dense.objectives import center_targets, \
    balanced_pair_loss
from eval_perception import GLYPH_HALF_H, GLYPH_HALF_W_PER_CHAR
from markush_head import MarkushHead, glyph_ctc_loss
from detection_heads import DetectionHead
from train_detection import center_loss_sharp, augment_img, \
    load_real_calibration

ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
BASE_CKPT = Path(os.environ.get(
    'JOINT5_BASE', str(ROOT / 'm5_domain_joint' / 'train' /
                       'joint_final.pth')))
DET_CORPORA = [ROOT / n for n in ('markush_render_v5', 'markush_render_v5b',
                                  'markush_render_v6_indigo')]
DEVICE = 'cuda:0'
UPDATES = int(os.environ.get('JOINT5_UPDATES', 30000))
BATCH = 1
ACCUM = 2
LR = 1e-4
SEED = 47
PER_CORPUS_CAP = 1200
INPUT_SIZE = 768


def load_pages():
    pages = []
    for corpus in DET_CORPORA:
        cdir = corpus / 'labels'
        if not cdir.exists():
            continue
        n = 0
        for lf in sorted(cdir.glob('*.json')):
            if n >= PER_CORPUS_CAP:
                break
            rec = json.load(open(lf))
            png = rec.get('file_path')
            mol = Chem.MolFromSmiles(rec.get('core_smiles', ''))
            coords = rec.get('coords_px')
            if not png or not Path(png).exists() or mol is None:
                continue
            if not coords or len(coords) != mol.GetNumAtoms():
                continue
            if not rec.get('rnode_atoms') or not rec.get('glyph_symbols'):
                continue
            elements = [a.GetAtomicNum() for a in mol.GetAtoms()]
            joint = torch.zeros(mol.GetNumAtoms(), mol.GetNumAtoms(),
                                dtype=torch.long)
            for b in mol.GetBonds():
                kind = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2,
                        Chem.BondType.TRIPLE: 3}.get(b.GetBondType())
                if kind:
                    i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                    joint[i, j] = joint[j, i] = kind
            pages.append({'png': Path(png).read_bytes(), 'coords': coords,
                          'elements': elements, 'joint': joint,
                          'rnode_atoms': rec['rnode_atoms'],
                          'rnode_coords': rec['rnode_coords_px'],
                          'glyphs': rec['glyph_symbols']})
            n += 1
    print(f'joint5 train pages: {len(pages)}', flush=True)
    return pages


def build_v2():
    model, _ = load_artifact(str(ROOT / 'production_v2' / 'accept_artifact'),
                             DEVICE)
    v3 = torch.load(ROOT / 'm2_perception_train_v3' / 'train' /
                    'final_head.pth', map_location='cpu', weights_only=False)
    model.backbone.load_state_dict(v3['backbone'])
    model.head.config = dataclasses.replace(
        model.head.config, peak_threshold=0.3)
    # V2 head: compatible-weight inheritance (center/offset/node fresh, the
    # rest inherited from the v3 head)
    model.head = DetectionHead(model.head.config)
    joint = torch.load(BASE_CKPT, map_location='cpu', weights_only=False)
    model.backbone.load_state_dict(joint['backbone'])
    cur = dict(model.head.state_dict())
    matched = {k: v for k, v in joint['dense_head'].items()
               if k in cur and cur[k].shape == v.shape}
    fresh = [k for k in cur if k not in matched]
    model.head.load_state_dict(matched, strict=False)
    print(f'V2 head: inherited {len(matched)} tensors, fresh {len(fresh)} '
          f'({sorted(set(k.split(".")[0] for k in fresh))})', flush=True)
    ckpt = torch.load(ROOT / 'm26_perception_ft' / 'train' /
                      'final_head.pth', map_location='cpu',
                      weights_only=False)
    mid_cfg = __import__('training.molsight_dense.model',
                         fromlist=['DenseConfig']).DenseConfig(
        peak_threshold=.3, channels=96, node_dim=256, line_channels=16)
    mh = MarkushHead(mid_cfg)
    mh_state = {k: v for k, v in joint['mh'].items()
                if not k.startswith('backbone.')}
    mh.load_state_dict(mh_state, strict=False)
    mh = mh.to(DEVICE)
    mh.backbone = model.backbone
    model = model.to(DEVICE)
    model.eval()
    mh.eval()
    return model, mh, ckpt['vocab']


def param_groups_v2(model, mh):
    groups = []
    allowed = []

    def add(named, lr):
        params = [p for _, p in named]
        if params:
            groups.append({'params': params, 'lr': lr})
            allowed.extend(params)

    bb_named = [(f'backbone.image_encoder.stages.{si}.{n}', p)
                for si in (2, 3) for n, p in
                model.backbone.image_encoder.stages[si].named_parameters()]
    add(bb_named, 2e-5)
    det_named = [(f'head.{n}', p) for n, p in
                 model.head.named_parameters()
                 if n.split('.')[0] in ('center', 'offset', 'fuse',
                                        'pixel', 'semantic', 'det_trunk')]
    add(det_named, 1e-4)
    # node is fresh weights (Fourier inputs) — goes into the 1e-4 group
    node_named = [(f'head.{n}', p) for n, p in
                  model.head.named_parameters()
                  if n.startswith('node.')]
    add(node_named, 1e-4)
    read_named = [(f'head.{n}', p) for n, p in
                  model.head.named_parameters()
                  if n.split('.')[0] in ('atom_transformer', 'states',
                                         'bonds')]
    add(read_named, 2e-5)
    mh_named = [(f'mh.{n}', p) for n, p in mh.named_parameters()
                if n.split('.')[0] in ('node', 'atom_transformer', 'ctc')
                or n.startswith('states.rnode')]
    add(mh_named, 2e-5)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in mh.parameters():
        p.requires_grad_(False)
    for p in allowed:
        p.requires_grad_(True)
    return groups


def main():
    torch.manual_seed(SEED)
    pages = load_pages()
    model, mh, vocab = build_v2()
    real_cal = load_real_calibration()
    groups = param_groups_v2(model, mh)
    n_train = sum(p.numel() for g in groups for p in g['params'])
    print(f'trainable params: {n_train / 1e6:.1f}M '
          f'({[(g["lr"], len(g["params"])) for g in groups]})', flush=True)
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    rng = np.random.default_rng(SEED)
    out_dir = ROOT / 'm5_domain_joint5'
    (out_dir / 'train').mkdir(parents=True, exist_ok=True)
    log = (out_dir / 'train' / 'updates.jsonl').open('w')
    began = time.monotonic()

    for update in range(1, UPDATES + 1):
        opt.zero_grad(set_to_none=True)
        losses = []
        t0 = time.monotonic()
        for _ in range(BATCH * ACCUM):
            page = pages[int(rng.integers(0, len(pages)))]
            img = Image.open(io.BytesIO(page['png'])).convert('RGB')
            pts_px = np.asarray(page['coords'], dtype=np.float32)
            rn_px = np.asarray(page['rnode_coords'], dtype=np.float32)
            img_aug = augment_img(img, rng)
            t1 = time.monotonic()
            if update <= 3:
                print(f'  u{update}: open+aug={t1-t0:.2f}s', flush=True)
            # Geometric augmentation enabled: coords+rnode_coords merged and
            # passed to native_input (the augment=True geometric branch
            # transforms all keypoints in sync)
            all_pts = np.concatenate([pts_px, rn_px], 0)
            try:
                image, coords_all, _ = native_input(img_aug, all_pts,
                                                    INPUT_SIZE,
                                                    seed=update * 7 + ri % 7,
                                                    augment=True)
            except ValueError:
                # white-crop bounds validation (rare pages with an edge rnode
                # point out of bounds) — skip
                continue
            t2 = time.monotonic()
            if update <= 3:
                print(f'  u{update}: inp={t2-t1:.2f}s', flush=True)
            image = image.unsqueeze(0).to(DEVICE)
            coords_all = coords_all.to(DEVICE)
            coords_t = coords_all[None, :len(pts_px)].contiguous()
            rn_t = coords_all[None, len(pts_px):].contiguous()
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                semantic = model.backbone.get_image_features(image)
                if update <= 3:
                    torch.cuda.synchronize()
                    print(f'  u{update}: backbone done', flush=True)
                encoded = model.head.encode(image, semantic)
                if update <= 3:
                    torch.cuda.synchronize()
                    print(f'  u{update}: encode done', flush=True)
                h, w = encoded['heatmap'].shape[-2:]
                terms = []
                try:
                    target, indices, offsets = center_targets(coords_t[0],
                                                              h, w)
                except ValueError as error:
                    if update <= 5:
                        print(f'  u{update}: skip {str(error)[:50]} '
                              f'coords_t={tuple(coords_t.shape)} '
                              f'coords_all={tuple(coords_all.shape)}',
                              flush=True)
                    continue
                terms.append(center_loss_sharp(encoded['heatmap'][0, 0],
                                               target))
                pred_off = encoded['offset'][0, :, indices[:, 1],
                                             indices[:, 0]].transpose(0, 1)
                terms.append(F.l1_loss(pred_off.float(), offsets.float())
                             * 0.5)
            gold_e = torch.tensor(page['elements'], dtype=torch.long,
                                  device=DEVICE)
            gold_j = page['joint'].to(DEVICE)
            read = model.head.read(encoded, coords_t, INPUT_SIZE)
            if read['elements'][0].shape[0] == gold_e.shape[0]:
                terms.append(F.cross_entropy(read['elements'][0].float(),
                                             gold_e) * 0.5)
                terms.append(balanced_pair_loss(read['joint_bonds'],
                                                gold_j.unsqueeze(0)) * 0.5)
            nodes_mh = mh.atom_transformer(
                mh.node(sample_points(encoded['visual'], coords_t)))
            rnode_logits = mh.states['rnode'](nodes_mh)
            rnode = np.zeros(len(pts_px), dtype=np.int64)
            for i in page['rnode_atoms']:
                rnode[i] = 1
            rt = torch.as_tensor(rnode, device=DEVICE)
            ce = F.cross_entropy(rnode_logits.reshape(-1, 2), rt,
                                 reduction='none')
            alpha_t = torch.where(rt == 1, 0.75, 0.25)
            pt = torch.exp(-ce)
            terms.append((alpha_t * (1 - pt) ** 2 * ce).mean())
            scale = INPUT_SIZE / max(img.size)
            boxes = []
            for (x, y), sym in zip(rn_t[0].tolist(), page['glyphs']):
                hw = GLYPH_HALF_W_PER_CHAR * len(sym)
                boxes.append([x, y, hw, GLYPH_HALF_H])
            box_t = torch.tensor(boxes, device=DEVICE).unsqueeze(0)
            ctc_logits = mh.ctc(encoded['visual'], box_t)
            ctc_tgt = [[vocab[ch] for ch in sym if ch in vocab]
                       for sym in page['glyphs']]
            if all(ctc_tgt):
                terms.append(glyph_ctc_loss(ctc_logits, [ctc_tgt]) * 0.5)
            last_terms = [round(float(x), 4) for x in terms]
            page_loss = torch.stack(terms).sum() / (BATCH * ACCUM)
            if update <= 3:
                torch.cuda.synchronize()
                print(f'  u{update}: fwd done loss={float(page_loss):.3f}',
                      flush=True)
            # Per-page backward: with the backbone carrying gradients, holding
            # two page graphs at once doubles activation memory
            page_loss.backward()
            t3 = time.monotonic()
            if update <= 20:
                torch.cuda.synchronize()
                print(f'  u{update}: fwd+bwd={t3-t2:.2f}s', flush=True)
            losses.append(page_loss.detach())
        if not losses:
            continue
        loss = torch.stack(losses).mean()
        group_params = [p for g in groups for p in g['params']]
        if all(p.grad is None for p in group_params):
            raise RuntimeError('zero gradients across all optimizer groups')
        # The completeness check must run after backward and before zero_grad
        # (after set_to_none every grad is None by construction)
        if update % 200 == 0:
            n_dead = sum(1 for p in group_params
                         if p.grad is None
                         or float(p.grad.abs().sum()) == 0)
            if n_dead == len(group_params):
                raise RuntimeError('checkpoint all-zero grad group')
        torch.nn.utils.clip_grad_norm_(group_params, 5.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if update % 200 == 0:
            model.eval()
            peaks, real_peaks = [], []
            with torch.no_grad():
                for page in pages[:8]:
                    img = Image.open(io.BytesIO(page['png'])).convert('RGB')
                    image, _, _ = native_input(img, np.empty((0, 2)),
                                               INPUT_SIZE, augment=False)
                    image = image.unsqueeze(0).to(DEVICE)
                    encoded = model.head.encode(
                        image, model.backbone.get_image_features(image))
                    peaks.append(round(float(
                        encoded['heatmap'].sigmoid().max()), 3))
                for rc in real_cal:
                    image, _, _ = native_input(rc['png'], np.empty((0, 2)),
                                               INPUT_SIZE, augment=False)
                    image = image.unsqueeze(0).to(DEVICE)
                    encoded = model.head.encode(
                        image, model.backbone.get_image_features(image))
                    real_peaks.append(round(float(
                        encoded['heatmap'].sigmoid().max()), 3))
            row = {'update': update, 'loss': round(float(loss), 4),
                   'peak_max_8pages': peaks,
                   'real_peak_max_8pages': real_peaks,
                   'terms': last_terms,
                   'dead_groups': n_dead,
                   'seconds': round(time.monotonic() - began, 1)}
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)
        if update % 5000 == 0:
            torch.save({'dense_head': model.head.state_dict(),
                        'mh': mh.state_dict(),
                        'backbone': model.backbone.state_dict(),
                        'updates': update},
                       out_dir / 'train' / f'joint5_{update:06d}.pth')
    torch.save({'dense_head': model.head.state_dict(), 'mh': mh.state_dict(),
                'backbone': model.backbone.state_dict(),
                'updates': UPDATES},
               out_dir / 'train' / 'joint5_final.pth')
    print('joint5 done', flush=True)


if __name__ == '__main__':
    main()
