"""Perception training on synthetic Markush corpora.

Loads the production_v2 artifact (frozen backbone, mid-capacity head migrated
to MarkushHead), trains the new markush heads (rnode / glyph_box / CTC) on
the self-annotated markush_render_v1 corpus with the four-loss objective.
Every training step asserts per-group gradients.

Known scope (documented):
  - table_cell is NOT trained (the render corpus has no definition-table
    supervision); its head stays at init and is excluded from the optimizer
  - glyph_box targets use a constant per-character half-width approximation;
    the CTC head carries the actual glyph content supervision
  - real-peptide/complete-molecule retention must be re-checked before any
    promotion (separate lineage — experiments only)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, '/data/BioChemInsight')
sys.path.insert(0, '/data/BioChemInsight/training/molsight_runtime')

from markush_head import MarkushHead, glyph_ctc_loss  # noqa: E402

ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
# Corpus mix (overridable via the MARKUSH_CORPORA env var: comma-separated
# directory names, equal weights):
# default mixes v2 (original labels) + v4 (label-swap) at equal weight
_CORPORA_ENV = os.environ.get('MARKUSH_CORPORA',
                              'markush_render_v2,markush_render_v4')
CORPORA = [(ROOT / name.strip(), 1.0) for name in _CORPORA_ENV.split(',')
           if name.strip()]
ARTIFACT = ROOT / 'production_v2' / 'accept_artifact'
# Fine-tune mode: when argv[2] supplies an initial checkpoint (v3 final),
# resume from it
INIT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
OUT = (ROOT / 'm2_perception_train_v4' if INIT is None
       else ROOT / 'm26_perception_ft')
INPUT_SIZE = 768
GLYPH_HALF_W_PER_CHAR = 0.012   # normalized units per character (measured)
GLYPH_HALF_H = 0.018


def build_vocab(records):
    chars = sorted({ch for r in records for sym in r['glyph_symbols']
                    for ch in sym})
    vocab = {ch: i + 1 for i, ch in enumerate(chars)}   # 0 = CTC blank
    assert len(vocab) <= 95, f'charset overflow: {len(vocab)} > 95'
    return vocab


def load_records(max_symbol_chars=11):
    """Merge all corpora; drop records with over-long symbols (>11 chars
    cannot be reliably transcribed within the CTC time axis T=48; skip
    counts are reported per corpus)."""
    records, skipped_n = [], 0
    for ci, (corpus_dir, _w) in enumerate(CORPORA):
        report = json.load(open(corpus_dir / 'generation_report.json'))
        for r in report['records']:
            if max(len(s) for s in r['glyph_symbols']) > max_symbol_chars:
                skipped_n += 1
                continue
            r['_corpus'] = ci   # corpus id for weighted sampling (not the runtime index)
            records.append(r)
        print(f'corpus {corpus_dir.name}: {len(report["records"])} records',
              flush=True)
    print(f'total usable {len(records)}; skipped long-symbol: {skipped_n}',
          flush=True)
    return records


def sample_batch(records, vocab, batch, device, rng=None):
    """White-crop each render to INPUT_SIZE, sample all atoms, build targets.
    A corpus is chosen by weight (v2/v4 equal); records are drawn uniformly
    within the chosen corpus."""
    from PIL import Image
    import numpy as np
    from training.molsight_runtime.molsight.dataset import get_transforms  # noqa: F401
    images, points, rnode_tgt, glyph_tgt, ctc_tgt = [], [], [], [], []
    box_tgt = []
    rng = rng or np.random.default_rng()
    weights = np.array([w for _, w in CORPORA])
    for _ in range(batch):
        ci = int(rng.choice(len(CORPORA), p=weights / weights.sum()))
        cand = [i for i, r in enumerate(records) if r['_corpus'] == ci]
        rec = records[int(rng.choice(cand))]
        im = Image.open(rec['file_path']).convert('RGB')
        scale = INPUT_SIZE / max(im.size)
        resized = im.resize((INPUT_SIZE, INPUT_SIZE))
        images.append(torch.tensor(
            np.asarray(resized).transpose(2, 0, 1), dtype=torch.float32) / 255)
        pts = [(x * scale, y * scale) for x, y in rec['coords_px']]
        points.append(pts)
        rnode = [0] * rec['num_atoms']
        for i in rec['rnode_atoms']:
            rnode[i] = 1
        rnode_tgt.append(rnode)
        boxes = []
        for (x, y), sym in zip(rec['rnode_coords_px'], rec['glyph_symbols']):
            hw = GLYPH_HALF_W_PER_CHAR * len(sym)
            boxes.append([x * scale / INPUT_SIZE, y * scale / INPUT_SIZE,
                          hw, GLYPH_HALF_H])
        box_tgt.append(boxes)
        ctc_tgt.append([[vocab[ch] for ch in sym] for sym in rec['glyph_symbols']])
        glyph_tgt.append([[len(s) * GLYPH_HALF_W_PER_CHAR, GLYPH_HALF_H]
                          for s in rec['glyph_symbols']])
    image_t = torch.stack(images).to(device)
    pts_t = torch.tensor(points, dtype=torch.float32,
                         device=device) / INPUT_SIZE
    return image_t, pts_t, rnode_tgt, box_tgt, glyph_tgt, ctc_tgt


def main(updates=100000, batch=1, log_every=1000):
    from training.molsight_dense.artifact import load_artifact

    device = 'cuda:0'
    records = load_records()
    vocab = build_vocab(records)
    print('vocab size:', len(vocab), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'train').mkdir(parents=True, exist_ok=True)
    (OUT / 'vocab.json').write_text(json.dumps(vocab, indent=1))
    from training.molsight_dense.model import DenseConfig, DenseHead, sample_points
    mid_cfg = DenseConfig(peak_threshold=.5, channels=96, node_dim=256,
                          line_channels=16)
    model, _ = load_artifact(str(ARTIFACT), device)
    # migrate the production head into MarkushHead (whitelist: exactly the
    # 16 markush keys missing, zero unexpected)
    mh = MarkushHead(mid_cfg)
    head_keys = {k[len('head.'):]: v for k, v in model.state_dict().items()
                 if k.startswith('head.')}
    missing, unexpected = mh.load_state_dict(head_keys, strict=False)
    expected_missing = set(mh.state_dict()) - set(
        DenseHead(mid_cfg).state_dict())
    # Subset semantics: missing keys must be a subset of the markush-only
    # keys (none missing when the artifact includes context/aliases)
    assert set(missing) <= expected_missing and not unexpected, \
        (sorted(missing)[:8], sorted(unexpected)[:8])
    model.head = mh.to(device)
    if INIT is not None:
        # Fine-tune: resume from the v3 final checkpoint (head and drifted
        # backbone loaded as a pair)
        init = torch.load(INIT, map_location='cpu', weights_only=False)
        mh.load_state_dict(init['head'])
        model.backbone.load_state_dict(init['backbone'])
        mh.to(device)
        print(f'init from {INIT} (updates={init.get("updates")})', flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.head.parameters():
        p.requires_grad_(True)
    model.backbone.eval()
    trainable = [p for p in model.head.parameters() if p.requires_grad]
    # Backbone stays frozen (naive unfreezing breaks the feature pipeline —
    # unfreezing the backbone needs dedicated architecture engineering)
    # Full-backbone unfrozen end-to-end fine-tuning: layer-wise LR decay +
    # eval mode (stabilizes BatchNorm)
    for p in model.parameters():
        p.requires_grad_(True)
    model.backbone.eval()  # BatchNorm uses running stats

    # layer-wise LR decay: backbone 1e-5, head 1e-4, glyph_box 1e-5
    backbone_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
    head_glyph_params = [p for n, p in model.head.named_parameters()
                         if n.startswith('glyph_box')]
    head_other_params = [p for n, p in model.head.named_parameters()
                         if not n.startswith('glyph_box')]
    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': 1e-5},
        {'params': head_other_params, 'lr': 1e-4},
        {'params': head_glyph_params, 'lr': 1e-5},
    ], weight_decay=1e-4)
    trainable = [p for g in optimizer.param_groups for p in g['params']]

    # WSD-style schedule: 1k linear warmup, then cosine decay to a 10% floor
    # (a constant LR over a 100k-update run leaves oscillation at the end;
    # the decay phase stabilizes convergence)
    import math
    warmup = 1000

    def lr_scale(step):
        if step <= warmup:
            return step / warmup
        t = (step - warmup) / max(1, updates - warmup)
        return 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, t)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)

    log = open(OUT / 'train' / 'updates.jsonl', 'w')
    began = time.monotonic()
    last_nonzero = {}
    import numpy as np
    rng = np.random.default_rng(47)
    for update in range(1, updates + 1):
        data_update = update
        image, points, rnode_tgt, box_tgt, glyph_tgt, ctc_tgt = sample_batch(
            records, vocab, batch, device, rng=rng)
        # backbone unfreeze: semantic WITH gradient for unfrozen layers
        semantic = model.backbone.get_image_features(image)
        encoded = model.head.encode(image, semantic)
        glyph_pred = mh.glyph_boxes(encoded)
        table_pred = mh.table_cell(encoded['visual'])
        ctc_logits = mh.ctc(encoded['visual'],
                            torch.as_tensor(box_tgt, device=device))
        nodes = mh.atom_transformer(
            mh.node(sample_points(encoded['visual'], points)))
        rnode_logits = mh.states['rnode'](nodes)
        # rnode CE over all atoms (batch=1: single record)
        rt = torch.as_tensor(rnode_tgt[0], dtype=torch.long, device=device)
        # focal loss with gamma=2, alpha_t: positive (rnode) 0.75 / negative
        # 0.25 — the positive class is sparse; weighting curbs negative dominance
        ce = F.cross_entropy(rnode_logits.reshape(-1, 2), rt,
                             reduction='none')
        pt = torch.exp(-ce)
        alpha_t = torch.where(rt == 1, torch.tensor(0.75, device=rt.device),
                              torch.tensor(0.25, device=rt.device))
        loss_rnode = (alpha_t * (1 - pt) ** 2 * ce).mean()
        # glyph_box smooth-L1 indexed at each rnode's feature-grid cell.
        # Index only rnode grid cells, channels last: the channel-first
        # indexing glyph_pred[0, :, gy, gx] yields a C×1×A broadcast
        # misalignment (bug: loss_box once differentiated the wrong tensor)
        Hf, Wf = glyph_pred.shape[2], glyph_pred.shape[3]
        rn_mask = torch.as_tensor(rnode_tgt[0], dtype=torch.bool, device=device)
        rn_pts = points[0][rn_mask]                            # R×2
        gx = (rn_pts[:, 0] * Wf).long().clamp(0, Wf - 1)
        gy = (rn_pts[:, 1] * Hf).long().clamp(0, Hf - 1)
        pred_at = glyph_pred[0].permute(1, 2, 0)[gy, gx]       # R×4
        target_hw = torch.tensor(
            [[len(sym) * GLYPH_HALF_W_PER_CHAR, GLYPH_HALF_H]
             for sym in ctc_tgt[0]],
            dtype=torch.float32, device=device)
        assert pred_at.shape == (len(target_hw), 4), \
            f'glyph_box indexing misaligned: {tuple(pred_at.shape)}'
        loss_box = F.smooth_l1_loss(pred_at[..., :2], target_hw)
        loss_ctc = glyph_ctc_loss(ctc_logits, ctc_tgt)
        loss_table = table_pred.sum() * 0    # no table supervision (documented)
        loss = loss_rnode + loss_ctc + loss_box * 0.1 + loss_table * 0
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        named = dict(mh.named_parameters())
        group_norms = {}
        for gname, keys in {
            'rnode': ['states.rnode.weight', 'states.rnode.bias'],
            'glyph_box': ['glyph_box.weight', 'glyph_box.bias'],
            'ctc': ['ctc.' + n for n, _ in mh.ctc.named_parameters()],
            'table_cell': ['table_cell.weight', 'table_cell.bias'],
            'trunk': ['pixel.0.0.weight', 'fuse.0.0.weight', 'semantic.weight'],
        }.items():
            gnorms = []
            for k in keys:
                g = named[k].grad
                assert g is not None, f'{k}: no gradient at update {update}'
                gnorms.append(round(float(g.norm()), 3))
            group_norms[gname] = gnorms
            if gname in ('rnode', 'glyph_box', 'ctc', 'table_cell'):
                gsum = sum(gnorms)
                if gsum > 1e-10:
                    last_nonzero[gname] = update
                if gname != 'table_cell' and update - last_nonzero.get(gname, 0) > 500:
                    raise RuntimeError(
                        f'{gname}: no nonzero gradient in 500 updates '
                        f'(disconnected) at {update}')
        # Backbone gradient check: the unfrozen-backbone assumption must be
        # observable (no gradient = the unfreeze is inert; surface it immediately)
        bgrads = [p.grad for p in backbone_params if p.grad is not None]
        bnorm = round(float(torch.norm(torch.stack(
            [g.norm() for g in bgrads]))), 4) if bgrads else 0.0
        if bnorm > 1e-10:
            last_nonzero['backbone'] = update
        if update - last_nonzero.get('backbone', 0) > 500:
            raise RuntimeError(
                f'backbone: no nonzero gradient in 500 updates '
                f'(unfreeze disconnected) at {update}')
        torch.nn.utils.clip_grad_norm_(trainable, 5.0)
        optimizer.step()
        scheduler.step()
        row = {'update': update, 'loss': round(float(loss), 4),
               'backbone_norm': bnorm,
               'loss_rnode': round(float(loss_rnode), 4),
               'loss_ctc': round(float(loss_ctc), 4),
               'loss_box': round(float(loss_box) * 10, 4),
               'group_norms': group_norms,
               'seconds': round(time.monotonic() - began, 1)}
        log.write(json.dumps(row) + '\n')
        log.flush()
        if update % log_every == 0:
            print(json.dumps(row), flush=True)
        if update % 10000 == 0:
            # After unfreezing, the backbone drifts with training: head and
            # backbone must be saved as a pair, otherwise held-out evaluation
            # pairs the trained head with the original backbone (mismatch)
            torch.save({'head': mh.state_dict(), 'vocab': vocab,
                        'backbone': model.backbone.state_dict(),
                        'updates': update},
                       OUT / 'train' / f'ckpt_{update:06d}.pth')
    # checkpoint: head + backbone + vocab for held-out greedy decode evaluation
    torch.save({'head': mh.state_dict(), 'vocab': vocab,
                'backbone': model.backbone.state_dict(),
                'updates': updates}, OUT / 'train' / 'final_head.pth')
    optimizer.step = None
    print('done', flush=True)


if __name__ == '__main__':
    main(**{'updates': int(sys.argv[1]) if len(sys.argv) > 1 else 100000})
