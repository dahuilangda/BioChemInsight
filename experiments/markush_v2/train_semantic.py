"""Semantic head training: one-shot condition cache generation -> DFM
masked-core training -> strict symbol-level alternative-set evaluation on
synthetic held-out data.

Supervision = markush_render_v5 / semheldout renderer self-annotation
(symbol -> alternatives) (100% renderer-provided, no manual labeling).
Conditions = v3 frozen perception (GT point-position convention): node
tokens / attachment vectors / glyph ROI / CTC conv / definition text
(detached).

Usage:
  python train_semantic.py cache    # perception condition cache (GPU)
  python train_semantic.py train    # DFM training, 20k updates (CPU/GPU after caching)
  python train_semantic.py eval     # semheldout symbol-level alternative-set strict
"""
from __future__ import annotations

import hashlib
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

from rflow_semantic import (MAX_DEFN, MAX_LEN, MAX_SLOTS, PAD_ID,
                            RFlowSemantic, VOCAB_OFFSET)
from training.molsight_dense.model import sample_points
from eval_perception import GLYPH_HALF_H, GLYPH_HALF_W_PER_CHAR

ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
INPUT_SIZE = 768
DEVICE = 'cuda:0'
SEED = 47
LR = 1e-4          # base lr for trunk/embed/head (at 5e-5, fewer than 1%
                   # of Adam steps are effective -> systematic
                   # undertraining)
LR_COND = 3e-4     # group lr for the condition path (cond_enc/cross) --
                   # after the dead-connection fix this path needs more
                   # effective steps
UPDATES = int(os.environ.get('MARKUSH_SEM_UPDATES', 40000))
BATCH = 8
DEFN_VOCAB_CAP = 96   # hard cap on ConditionEncoder defn_vocab


def load_perception():
    from markush_head import MarkushHead
    from training.molsight_dense.artifact import load_artifact
    from training.molsight_dense.model import DenseConfig
    # pair the semantic condition cache with the perception checkpoint
    # (overridable via env; defaults to the best perception checkpoint)
    ckpt_path = Path(os.environ.get(
        'MARKUSH_SEM_CKPT',
        str(ROOT / 'm26_perception_ft' / 'train' / 'final_head.pth')))
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    mid_cfg = DenseConfig(peak_threshold=.5, channels=96, node_dim=256,
                          line_channels=16)
    model, _ = load_artifact(str(ROOT / 'production_v2' / 'accept_artifact'),
                             DEVICE)
    mh = MarkushHead(mid_cfg)
    mh.load_state_dict(ckpt['head'])
    mh = mh.to(DEVICE)
    model.backbone.load_state_dict(ckpt['backbone'])
    mh.backbone = model.backbone
    mh.eval()
    return mh, ckpt['vocab']


def corpus_vocabs(records):
    """Target vocabulary for alternative strings + definition-text
    vocabulary (closed set, computed over the corpus)."""
    tgt_chars = sorted({ch for r in records
                        for alts in r['alternatives'].values()
                        for a in alts for ch in a})
    defn_chars = sorted({ch for r in records
                         for sym, alts in r['alternatives'].items()
                         for ch in (f'{sym} = ' + ', '.join(alts))})
    tgt_stoi = {c: VOCAB_OFFSET + i for i, c in enumerate(tgt_chars)}
    defn_stoi = {c: VOCAB_OFFSET + i for i, c in enumerate(defn_chars)}
    return tgt_stoi, defn_stoi


def build_targets(alts: list[str], tgt_stoi):
    """Alternative string list -> (targets (K,L), slot_exists (K,))."""
    targets = torch.full((MAX_SLOTS, MAX_LEN), PAD_ID, dtype=torch.long)
    slot_exists = torch.zeros(MAX_SLOTS)
    for ki, alt in enumerate(sorted(alts)[:MAX_SLOTS]):
        slot_exists[ki] = 1
        for li, ch in enumerate(alt[:MAX_LEN]):
            targets[ki, li] = tgt_stoi[ch]
    return targets, slot_exists


def build_defn(symbol: str, alts: list[str], defn_stoi):
    """'SYM = a, b, c' -> fixed-length tokens (truncated when longer,
    PAD-padded when shorter)."""
    text = f'{symbol} = ' + ', '.join(sorted(alts))
    ids = [defn_stoi[ch] for ch in text[:MAX_DEFN]]
    ids += [PAD_ID] * (MAX_DEFN - len(ids))
    return torch.tensor(ids, dtype=torch.long)


def extract_conditioning(mh, vocab, rec, tgt_stoi, defn_stoi):
    """Perception conditions + supervision targets (GT point-position
    convention, same terms as eval).
    Semantic corpus pages are 1024px while mh was trained on full-page
    resize-to-768 frames: resize the full page to 768 and scale
    coordinates by (768/max(w,h))/768 (consistent with the
    train_perception frame)."""
    img = Image.open(rec['file_path']).convert('RGB')
    factor = INPUT_SIZE / max(img.size)
    im = np.asarray(img.resize((INPUT_SIZE, INPUT_SIZE)))
    t = torch.tensor(im.transpose(2, 0, 1), dtype=torch.float32,
                     device=DEVICE) / 255
    with torch.no_grad():
        semantic = mh.backbone.get_image_features(t.unsqueeze(0))
        encoded = mh.encode(t.unsqueeze(0), semantic)
        vis = encoded['visual']
        pts = torch.tensor([[x * factor / INPUT_SIZE,
                             y * factor / INPUT_SIZE]
                            for x, y in rec['coords_px']],
                           device=DEVICE).unsqueeze(0)
        nodes = mh.atom_transformer(mh.node(sample_points(vis, pts)))
        idx = rec['rnode_atoms']
        node_feat = nodes[:, idx]                                   # (1,R,256)
        coords = rec['coords_px']
        attach = []
        for i in idx:
            dists = [(j, np.hypot(coords[j][0] - coords[i][0],
                                  coords[j][1] - coords[i][1]))
                     for j in range(rec['num_atoms']) if j != i]
            j, d = min(dists, key=lambda p: p[1])
            dx = (coords[j][0] - coords[i][0]) / INPUT_SIZE
            dy = (coords[j][1] - coords[i][1]) / INPUT_SIZE
            attach.append([dx, dy, float(d / INPUT_SIZE)])
        attach_t = torch.tensor(attach, device=DEVICE).unsqueeze(0)
        symbols = rec['glyph_symbols']
        rois, ctcs = [], []
        for (x, y), sym in zip(rec['rnode_coords_px'], symbols):
            hw = GLYPH_HALF_W_PER_CHAR * len(sym)
            # coordinates scaled by factor, then divided by INPUT_SIZE;
            # hw/GLYPH_HALF_H is already in normalized units (0.012 per
            # char) and is not scaled
            box = torch.tensor([[(x * factor / INPUT_SIZE,
                                  y * factor / INPUT_SIZE,
                                  hw, GLYPH_HALF_H)]], device=DEVICE)
            g = mh.ctc.roi_grid(box).unsqueeze(2)
            fv = F.grid_sample(vis, g, align_corners=False)
            fv = fv.reshape(1, 96, 16, 48)
            fc = mh.ctc.conv(fv)
            rois.append(fv.mean(dim=(2, 3)).squeeze(0))
            ctcs.append(fc.mean(dim=(2, 3)).squeeze(0))
        roi_t = torch.stack(rois).unsqueeze(0)
        ctc_t = torch.stack(ctcs).unsqueeze(0)
        tgt_list, se_list, defn_list = [], [], []
        for sym in symbols:
            alts = rec['alternatives'][sym]
            tg, se = build_targets(alts, tgt_stoi)
            tgt_list.append(tg)
            se_list.append(se)
            defn_list.append(build_defn(sym, alts, defn_stoi))
    return {
        'node': node_feat[0].half().cpu(),       # (R,256)
        'attach': attach_t[0].half().cpu(),      # (R,3)
        'roi': roi_t[0].half().cpu(),            # (R,96)
        'ctc': ctc_t[0].half().cpu(),            # (R,64)
        'defn': torch.stack(defn_list).cpu(),    # (R,MAX_DEFN)
        'targets': torch.stack(tgt_list).cpu(),  # (R,K,L)
        'slot_exists': torch.stack(se_list).cpu(),  # (R,K)
        'symbols': symbols,
        'alternatives': rec['alternatives'],
    }


def mode_cache():
    mh, vocab = load_perception()
    corpora = [(ROOT / 'markush_render_v5', 'v5'),
               (ROOT / 'markush_render_semheldout_ext', 'semext')]
    for suffix in ('b', 'c', 'd'):
        extra = ROOT / f'markush_render_v5{suffix}'
        if extra.exists():
            corpora.append((extra, f'v5{suffix}'))
    for corpus, name in corpora:
        records = json.load(open(corpus / 'generation_report.json'))['records']
        tgt_stoi, defn_stoi = corpus_vocabs(records)
        cache_dir = corpus / 'cache'
        cache_dir.mkdir(exist_ok=True)
        json.dump({'tgt_stoi': tgt_stoi, 'defn_stoi': defn_stoi},
                  open(corpus / 'cache' / 'vocabs.json', 'w'))
        began = time.monotonic()
        for ri, rec in enumerate(records):
            rk = hashlib.sha256(rec['record_key'].encode()).hexdigest()[:16]
            out = cache_dir / f'{rk}.pt'
            if out.exists():
                continue
            data = extract_conditioning(mh, vocab, rec, tgt_stoi, defn_stoi)
            data.pop('symbols')
            data.pop('alternatives')
            torch.save(data, out)
            if (ri + 1) % 500 == 0:
                el = time.monotonic() - began
                print(f'  {name} {ri+1}/{len(records)} {el:.0f}s', flush=True)
    print('cache done', flush=True)


def load_split(corpus: Path, canon=None):
    """Load cache; when canon=(tgt_stoi, defn_stoi) is given, remap
    per-corpus ids to the global vocabulary (each corpus vocabulary
    encodes sorted chars independently, so shared chars get different ids
    in different corpora -- mixing the two id spaces in cross-corpus
    training, or feeding cached ids directly in cross-corpus evaluation,
    gives the model garbled definition text and completely masks the
    DFM's true held-out capability)."""
    records = json.load(open(corpus / 'generation_report.json'))['records']
    vocabs = json.load(open(corpus / 'cache' / 'vocabs.json'))
    cache = corpus / 'cache'
    items = []
    for rec in records:
        rk = hashlib.sha256(rec['record_key'].encode()).hexdigest()[:16]
        f = cache / f'{rk}.pt'
        if f.exists():
            d = torch.load(f, map_location='cpu')
            if canon is not None:
                d = dict(d)
                d['defn'] = remap_ids(d['defn'], vocabs['defn_stoi'],
                                      canon[1])
                d['targets'] = remap_ids(d['targets'], vocabs['tgt_stoi'],
                                         canon[0])
            items.append((rec, d))
    return items, vocabs


def canonical_vocabs(corpus_names: list[str]):
    """Cross-corpus unified defn/tgt vocabularies (the other half of the
    H2 fix: training-side corpora share a single id space; the global
    vocabulary is saved in the checkpoint for eval-time remapping)."""
    tgt_chars, defn_chars = set(), set()
    for name in corpus_names:
        v = json.load(open(str(ROOT / name / 'cache' / 'vocabs.json')))
        tgt_chars |= set(v['tgt_stoi'])
        defn_chars |= set(v['defn_stoi'])
    assert len(defn_chars) + VOCAB_OFFSET <= DEFN_VOCAB_CAP, \
        f'defn vocabulary exceeds cap: {len(defn_chars)} chars (cap {DEFN_VOCAB_CAP})'
    tgt_stoi = {c: VOCAB_OFFSET + i for i, c in enumerate(sorted(tgt_chars))}
    defn_stoi = {c: VOCAB_OFFSET + i for i, c in enumerate(sorted(defn_chars))}
    return tgt_stoi, defn_stoi


def remap_ids(t: torch.Tensor, from_stoi: dict, to_stoi: dict) -> torch.Tensor:
    """per-corpus id -> global id. Control ids (< VOCAB_OFFSET) stay
    constant; chars missing from the target vocabulary -> PAD(1) (an
    information loss on the defn side; should not occur on the targets
    side for training data)."""
    lut = torch.arange(VOCAB_OFFSET, dtype=torch.long)
    mx = max(from_stoi.values()) + 1 if from_stoi else VOCAB_OFFSET
    lut = torch.cat([lut, torch.full((mx - VOCAB_OFFSET,), PAD_ID,
                                     dtype=torch.long)])
    for old, ch in ((v, k) for k, v in from_stoi.items()):
        lut[old] = to_stoi.get(ch, PAD_ID)
    return lut[t]


def param_groups(model, cond_prefixes=('cond_enc.',)):
    """Separate lr group for the condition path (cond_enc / cross):
    condition injection and alignment are concentrated in this path, which
    needs more effective steps than the trunk. '.cross.' and
    startswith('cross.') together cover both submodules and top-level
    cross.*."""
    cond, base = [], []
    for name, p in model.named_parameters():
        (cond if name.startswith(cond_prefixes) or '.cross.' in name
         or name.startswith('cross.')
         else base).append(p)
    return [{'params': cond, 'lr': LR_COND},
            {'params': base, 'lr': LR}]


def sem_corpora():
    return [ROOT / n.strip() for n in os.environ.get(
        'MARKUSH_SEM_CORPORA',
        'markush_render_v5,markush_render_v5b').split(',') if n.strip()]


def mode_train():
    torch.manual_seed(SEED)
    corpora = sem_corpora()
    canon_t, canon_d = canonical_vocabs([c.name for c in corpora])
    items = []
    for corpus in corpora:
        more, _ = load_split(corpus, canon=(canon_t, canon_d))
        items = items + more
    print(f'train items: {len(items)}', flush=True)
    n_tgt = max(canon_t.values())
    model = RFlowSemantic(n_tgt).to(DEVICE)
    opt = torch.optim.AdamW(param_groups(model), weight_decay=1e-4)
    rng = np.random.default_rng(SEED)
    out_dir = ROOT / 'm5_semantic_train'
    (out_dir / 'train').mkdir(parents=True, exist_ok=True)
    log = (out_dir / 'train' / 'updates.jsonl').open('w')
    began = time.monotonic()
    for update in range(1, UPDATES + 1):
        picks = rng.choice(len(items), size=BATCH, replace=False)
        # per-sample symbol counts differ (ragged R) -> per-sample
        # (1,R,...) forward, then aggregate
        losses = []
        for i in picks:
            d = items[int(i)][1]
            # Perception-feature dropout (p=0.5, whole samples zeroed):
            # cuts off the "memorize scaffold -> alternatives" shortcut
            # and forces the semantic head to read the defn text
            # (counterfactual probes show the channel works but is
            # suppressed by the memorization route -- the held-out
            # failure mode)
            drop = rng.random() < 0.5
            node_f = torch.zeros_like(d['node']) if drop else d['node']
            roi_f = torch.zeros_like(d['roi']) if drop else d['roi']
            ctc_f = torch.zeros_like(d['ctc']) if drop else d['ctc']
            out = model(node_f.unsqueeze(0).to(DEVICE).float(),
                        d['attach'].unsqueeze(0).to(DEVICE).float(),
                        roi_f.unsqueeze(0).to(DEVICE).float(),
                        ctc_f.unsqueeze(0).to(DEVICE).float(),
                        d['targets'].unsqueeze(0).to(DEVICE),
                        d['slot_exists'].unsqueeze(0).to(DEVICE),
                        defn_ids=d['defn'].unsqueeze(0).to(DEVICE))
            losses.append(out['loss'])
        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if update % 200 == 0:
            row = {'update': update, 'loss': round(float(loss), 4),
                   'seconds': round(time.monotonic() - began, 1)}
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)
        if update % 5000 == 0:
            torch.save({'model': model.state_dict(),
                        'tgt_stoi': canon_t, 'defn_stoi': canon_d,
                        'updates': update},
                       out_dir / 'train' / f'dfm_{update:06d}.pth')
    torch.save({'model': model.state_dict(), 'tgt_stoi': canon_t,
                'defn_stoi': canon_d, 'updates': UPDATES},
               out_dir / 'train' / 'dfm_final.pth')
    print('train done', flush=True)


def mode_eval(ckpt_path=None):
    ckpt_path = ckpt_path or (ROOT / 'm5_semantic_train' / 'train' /
                              'dfm_final.pth')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    n_tgt = max(int(v) for v in ckpt['tgt_stoi'].values())
    model = RFlowSemantic(n_tgt).to(DEVICE)
    model.load_state_dict(ckpt['model'])
    model.eval()
    tgt_itos = {v: k for k, v in ckpt['tgt_stoi'].items()}
    items, held_vocabs = load_split(ROOT / 'markush_render_semheldout_ext')
    # held-out cached defn ids live in the corpus's own vocabulary space
    # -- remap to the checkpoint's global vocabulary before feeding the
    # model
    for i, (rec, d) in enumerate(items):
        rd = dict(d)
        rd['defn'] = remap_ids(d['defn'], held_vocabs['defn_stoi'],
                               ckpt['defn_stoi'])
        items[i] = (rec, rd)
    print(f'heldout items: {len(items)}', flush=True)
    sym_total = sym_hit = 0
    dfm_preds = {}
    for rec, d in items:
        with torch.no_grad():
            sets = model.decode_sets(
                d['node'].unsqueeze(0).to(DEVICE).float(),
                d['attach'].unsqueeze(0).to(DEVICE).float(),
                d['roi'].unsqueeze(0).to(DEVICE).float(),
                d['ctc'].unsqueeze(0).to(DEVICE).float(),
                tgt_itos, defn_ids=d['defn'].unsqueeze(0).to(DEVICE))
        pred_sets = sets[0]
        dfm_preds[rec['record_key']] = {
            sym: sorted(pred_sets[ni]) if ni < len(pred_sets) else []
            for ni, sym in enumerate(rec['glyph_symbols'])}
        for ni, sym in enumerate(rec['glyph_symbols']):
            gold = set(rec['alternatives'][sym])
            pred = pred_sets[ni] if ni < len(pred_sets) else set()
            sym_total += 1
            sym_hit += int(pred == gold)
    report = {'heldout_scaffolds': len(items), 'symbols': sym_total,
              'set_strict': sym_hit,
              'set_strict_rate': round(sym_hit / max(1, sym_total), 4)}
    print(json.dumps(report), flush=True)
    out = ROOT / 'm5_semantic_train' / 'semheldout_eval_dfm.json'
    out.write_text(json.dumps({'report': report,
                               'predictions': dfm_preds}, indent=1) + '\n')


def mode_train_ar():
    """AR semantic head: same cached supervision, same update count
    (same-budget comparison with the DFM).
    MARKUSH_SEM_CORPORA accepts multiple corpora (e.g. v5+v5b: dual
    assignments of the same scaffold invalidate lookup and force reading
    the defn). Global vocabulary (H2) + defn_stoi saved in the checkpoint
    for eval-time remapping."""
    torch.manual_seed(SEED)
    from ar_semantic import ArcSemantic, ar_build_sequence, ar_build_vocab
    corpora = sem_corpora()
    canon_t, canon_d = canonical_vocabs([c.name for c in corpora])
    items = []
    for corpus in corpora:
        more, _ = load_split(corpus, canon=(canon_t, canon_d))
        items = items + more
    print(f'train items: {len(items)}', flush=True)
    ar_stoi, _ = ar_build_vocab(canon_t)
    n_char = max(ar_stoi.values()) + 1
    model = ArcSemantic(n_char + 4).to(DEVICE)
    opt = torch.optim.AdamW(param_groups(model), weight_decay=1e-4)
    rng = np.random.default_rng(SEED)
    out_dir = ROOT / 'm5_semantic_train'
    (out_dir / 'train').mkdir(parents=True, exist_ok=True)
    log = (out_dir / 'train' / 'updates_ar.jsonl').open('w')
    began = time.monotonic()
    for update in range(1, UPDATES + 1):
        picks = rng.choice(len(items), size=BATCH, replace=False)
        losses = []
        for i in picks:
            rec, d = items[int(i)]
            # Perception-feature dropout (same shortcut-removal discipline as the DFM)
            drop = rng.random() < 0.5
            node_f = torch.zeros_like(d['node']) if drop else d['node']
            roi_f = torch.zeros_like(d['roi']) if drop else d['roi']
            ctc_f = torch.zeros_like(d['ctc']) if drop else d['ctc']
            alts_per_symbol = [rec['alternatives'][sym]
                               for sym in rec['glyph_symbols']]
            seq = ar_build_sequence(alts_per_symbol, ar_stoi).to(DEVICE)
            defn = d['defn'].unsqueeze(0).to(DEVICE)
            cond = model.cond_enc(node_f.unsqueeze(0).to(DEVICE).float(),
                                  d['attach'].unsqueeze(0).to(DEVICE).float(),
                                  roi_f.unsqueeze(0).to(DEVICE).float(),
                                  ctc_f.unsqueeze(0).to(DEVICE).float(),
                                  defn)
            kp = model.cond_enc.defn_pad_mask(defn)
            losses.append(model.loss(seq, cond, key_padding=kp))
        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if update % 200 == 0:
            row = {'update': update, 'loss': round(float(loss), 4),
                   'seconds': round(time.monotonic() - began, 1)}
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)
        if update % 5000 == 0:
            torch.save({'model': model.state_dict(), 'ar_stoi': ar_stoi,
                        'defn_stoi': canon_d, 'updates': update},
                       out_dir / 'train' / f'ar_{update:06d}.pth')
    torch.save({'model': model.state_dict(), 'ar_stoi': ar_stoi,
                'defn_stoi': canon_d, 'updates': UPDATES},
               out_dir / 'train' / 'ar_final.pth')
    print('ar train done', flush=True)


def mode_eval_ar(ckpt_path=None):
    from ar_semantic import ArcSemantic, ar_build_vocab
    ckpt_path = ckpt_path or (ROOT / 'm5_semantic_train' / 'train' /
                              'ar_final.pth')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    ar_stoi = ckpt['ar_stoi']
    ar_itos = {v: k for k, v in ar_stoi.items()}
    n_char = max(ar_stoi.values()) + 1
    model = ArcSemantic(n_char + 4).to(DEVICE)
    model.load_state_dict(ckpt['model'])
    model.eval()
    items, held_vocabs = load_split(ROOT / 'markush_render_semheldout_ext')
    # held-out defn ids -> remap to the checkpoint's global vocabulary
    for i, (rec, d) in enumerate(items):
        rd = dict(d)
        rd['defn'] = remap_ids(d['defn'], held_vocabs['defn_stoi'],
                               ckpt['defn_stoi'])
        items[i] = (rec, rd)
    sym_total = sym_hit = 0
    preds = {}
    for rec, d in items:
        with torch.no_grad():
            defn = d['defn'].unsqueeze(0).to(DEVICE)
            cond = model.cond_enc(d['node'].unsqueeze(0).to(DEVICE).float(),
                                  d['attach'].unsqueeze(0).to(DEVICE).float(),
                                  d['roi'].unsqueeze(0).to(DEVICE).float(),
                                  d['ctc'].unsqueeze(0).to(DEVICE).float(),
                                  defn)
            kp = model.cond_enc.defn_pad_mask(defn)
            sets = model.greedy(cond, ar_itos, key_padding=kp)
        key = rec['record_key']
        preds[key] = {sym: sorted(s) for sym, s in
                      zip(rec['glyph_symbols'], sets)}
        for ni, sym in enumerate(rec['glyph_symbols']):
            gold = set(rec['alternatives'][sym])
            pred = sets[ni] if ni < len(sets) else set()
            sym_total += 1
            sym_hit += int(pred == gold)
    report = {'heldout_scaffolds': len(items), 'symbols': sym_total,
              'set_strict': sym_hit,
              'set_strict_rate': round(sym_hit / max(1, sym_total), 4)}
    json.dump({'report': report, 'predictions': preds},
              open(ROOT / 'm5_semantic_train' / 'semheldout_eval_ar.json',
                   'w'), indent=1)
    print(json.dumps(report), flush=True)


def mode_judge():
    """Primary evaluation: DFM vs AR symbol-level alternative-set strict
    + paired bootstrap CI."""
    import numpy as np
    dfm = json.load(open(ROOT / 'm5_semantic_train' /
                         'semheldout_eval_dfm.json'))
    ar = json.load(open(ROOT / 'm5_semantic_train' / 'semheldout_eval_ar.json'))
    d_pred = dfm['predictions']
    a_pred = ar['predictions']
    records = json.load(open(ROOT / 'markush_render_semheldout_ext' /
                             'generation_report.json'))['records']
    diffs = []
    d_hit = a_hit = total = 0
    for rec in records:
        key = rec['record_key']
        if key not in d_pred or key not in a_pred:
            continue
        for sym in rec['glyph_symbols']:
            gold = set(rec['alternatives'][sym])
            hd = int(set(d_pred[key].get(sym, [])) == gold)
            ha = int(set(a_pred[key].get(sym, [])) == gold)
            d_hit += hd
            a_hit += ha
            total += 1
            diffs.append(ha - hd)
    diffs = np.array(diffs)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(10000):
        idx = rng.integers(0, len(diffs), len(diffs))
        boots.append(float(diffs[idx].mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    diff_pt = round(100 * (a_hit - d_hit) / max(1, total), 2)
    ci = [round(100 * lo, 2), round(100 * hi, 2)]
    if ci[1] < 0 or (diff_pt <= -1.5 and ci[0] < 0):
        verdict = f'DFM wins (AR-DFM {diff_pt}pt, 95% CI {ci}, CI excludes 0)'
    elif ci[0] > 0 or (diff_pt >= 1.5 and ci[1] > 0):
        verdict = f'AR wins (AR-DFM {diff_pt}pt, 95% CI {ci}, CI excludes 0)'
    else:
        verdict = f'tie (AR-DFM {diff_pt}pt, 95% CI {ci} includes 0)'
    report = {'symbols': total,
              'dfm_strict': d_hit, 'dfm_rate': round(d_hit / max(1, total), 4),
              'ar_strict': a_hit, 'ar_rate': round(a_hit / max(1, total), 4),
              'ar_minus_dfm_pt': diff_pt,
              'bootstrap95CI_pt': ci,
              'verdict': verdict}
    out = ROOT / 'm5_semantic_train' / 'judge_ar_vs_dfm.json'
    out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)




def mode_train_pointer():
    """pointer/copy AR: same cached supervision (v5+v5b+c+d
    multi-assignment).
    copy_map: defn id -> AR target id (copyable chars); non-copyable =
    AR_PAD."""
    torch.manual_seed(SEED)
    from ar_pointer import ArcPointer
    from ar_semantic import (ar_build_sequence, ar_build_vocab,
                             AR_FIRST_CHAR, AR_PAD)
    corpora = [ROOT / n.strip() for n in os.environ.get(
        'MARKUSH_SEM_CORPORA',
        'markush_render_v5,markush_render_v5b,markush_render_v5c,'
        'markush_render_v5d').split(',') if n.strip()]
    # multi-corpus always goes through the global vocabulary + remap
    # (per-corpus id spaces are mutually incompatible)
    canon_t, canon_d = canonical_vocabs([c.name for c in corpora])
    items = []
    for corpus in corpora:
        more, _ = load_split(corpus, canon=(canon_t, canon_d))
        items = items + more
    print(f'train items: {len(items)}', flush=True)
    ar_stoi, _ = ar_build_vocab(canon_t)
    defn_stoi = canon_d
    n_defn = max(defn_stoi.values()) + 3
    copy_map = torch.full((n_defn + 1,), AR_PAD, dtype=torch.long)
    for ch, ar_id in ar_stoi.items():
        d_id = defn_stoi.get(ch)
        if d_id is not None:
            copy_map[d_id] = AR_FIRST_CHAR + ar_id
    n_char = max(ar_stoi.values()) + 1
    model = ArcPointer(n_char + 4, n_defn + 1, copy_map).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    rng = np.random.default_rng(SEED)
    out_dir = ROOT / 'm5_semantic_train'
    log = (out_dir / 'train' / 'updates_ptr.jsonl').open('w')
    began = time.monotonic()
    for update in range(1, UPDATES + 1):
        picks = rng.choice(len(items), size=BATCH, replace=False)
        losses = []
        for i in picks:
            rec, d = items[int(i)]
            drop = rng.random() < 0.5
            node_f = torch.zeros_like(d['node']) if drop else d['node']
            roi_f = torch.zeros_like(d['roi']) if drop else d['roi']
            ctc_f = torch.zeros_like(d['ctc']) if drop else d['ctc']
            alts_per_symbol = [rec['alternatives'][sym]
                               for sym in rec['glyph_symbols']]
            seq = ar_build_sequence(alts_per_symbol, ar_stoi).to(DEVICE)
            cond = model.cond_enc(node_f.unsqueeze(0).to(DEVICE).float(),
                                  d['attach'].unsqueeze(0).to(DEVICE).float(),
                                  roi_f.unsqueeze(0).to(DEVICE).float(),
                                  ctc_f.unsqueeze(0).to(DEVICE).float(),
                                  d['defn'].unsqueeze(0).to(DEVICE))
            losses.append(model.loss(seq, cond,
                                     d['defn'].unsqueeze(0).to(DEVICE)))
        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if update % 200 == 0:
            row = {'update': update, 'loss': round(float(loss), 4),
                   'seconds': round(time.monotonic() - began, 1)}
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)
        if update % 5000 == 0:
            torch.save({'model': model.state_dict(), 'ar_stoi': ar_stoi,
                        'defn_stoi': defn_stoi, 'updates': update},
                       out_dir / 'train' / f'ptr_{update:06d}.pth')
    torch.save({'model': model.state_dict(), 'ar_stoi': ar_stoi,
                'defn_stoi': defn_stoi, 'updates': UPDATES},
               out_dir / 'train' / 'ptr_final.pth')
    print('pointer train done', flush=True)


def mode_eval_pointer(ckpt_path=None):
    from ar_pointer import ArcPointer
    from ar_semantic import ar_build_vocab, AR_FIRST_CHAR, AR_PAD
    ckpt_path = ckpt_path or (ROOT / 'm5_semantic_train' / 'train' /
                              'ptr_final.pth')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    ar_stoi = ckpt['ar_stoi']
    ar_itos = {v: k for k, v in ar_stoi.items()}
    n_char = max(ar_stoi.values()) + 1
    # take the full training-time defn vocabulary (from the checkpoint) to
    # keep embed shapes consistent
    defn_stoi = ckpt['defn_stoi']
    n_defn = max(defn_stoi.values()) + 3
    copy_map = torch.full((n_defn + 1,), AR_PAD, dtype=torch.long)
    for ch, ar_id in ar_stoi.items():
        d_id = defn_stoi.get(ch)
        if d_id is not None:
            copy_map[d_id] = AR_FIRST_CHAR + ar_id
    model = ArcPointer(n_char + 4, n_defn + 1, copy_map).to(DEVICE)
    model.load_state_dict(ckpt['model'])
    model.eval()
    sym_total = sym_hit = 0
    preds = {}
    items, held_vocabs = load_split(ROOT / 'markush_render_semheldout_ext')
    # held-out defn ids -> remap to the checkpoint's global vocabulary
    for i, (rec, d) in enumerate(items):
        rd = dict(d)
        rd['defn'] = remap_ids(d['defn'], held_vocabs['defn_stoi'],
                               defn_stoi)
        items[i] = (rec, rd)
    for rec, d in items:
        with torch.no_grad():
            cond = model.cond_enc(d['node'].unsqueeze(0).to(DEVICE).float(),
                                  d['attach'].unsqueeze(0).to(DEVICE).float(),
                                  d['roi'].unsqueeze(0).to(DEVICE).float(),
                                  d['ctc'].unsqueeze(0).to(DEVICE).float(),
                                  d['defn'].unsqueeze(0).to(DEVICE))
            # stopping is decided by the model itself (does not read the
            # gold symbol count)
            sets = model.greedy(cond, d['defn'].unsqueeze(0).to(DEVICE),
                                ar_itos)
        key = rec['record_key']
        preds[key] = {sym: sorted(s) for sym, s in
                      zip(rec['glyph_symbols'], sets)}
        for ni, sym in enumerate(rec['glyph_symbols']):
            gold = set(rec['alternatives'][sym])
            pred = sets[ni] if ni < len(sets) else set()
            sym_total += 1
            sym_hit += int(pred == gold)
    report = {'heldout_scaffolds': len(items), 'symbols': sym_total,
              'set_strict': sym_hit,
              'set_strict_rate': round(sym_hit / max(1, sym_total), 4)}
    json.dump({'report': report, 'predictions': preds},
              open(ROOT / 'm5_semantic_train' / 'semheldout_eval_ptr.json',
                   'w'), indent=1)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'cache'
    if mode == 'eval' and len(sys.argv) > 2:
        mode_eval(sys.argv[2])
    elif mode == 'eval_ar' and len(sys.argv) > 2:
        mode_eval_ar(sys.argv[2])
    elif mode == 'eval_ptr' and len(sys.argv) > 2:
        mode_eval_pointer(sys.argv[2])
    else:
        {'cache': mode_cache, 'train': mode_train, 'eval': mode_eval,
         'train_ar': mode_train_ar, 'eval_ar': mode_eval_ar,
         'train_ptr': mode_train_pointer, 'eval_ptr': mode_eval_pointer,
         'judge': mode_judge}[mode]()
