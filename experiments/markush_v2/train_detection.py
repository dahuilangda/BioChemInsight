"""Detection domain adaptation: center_loss positive-term saturation fix +
scan-degradation augmentation.

On v5 training pages the heatmap peak plateau is 0.43-0.63; on the real
IP5-M denominator (100 pages) the median of per-page maxima is 0.356 and
only 12/100 exceed 0.5 — the positive term (1-p)² of objectives.center_loss
has vanishing gradients from p≈0.5 onward, so the loss converges to
half-confidence centers. This round: the positive term switches to gamma=1
((1-p)) so centers must be pushed to 1.0; scan-degradation augmentation
(blur / MinFilter thickening / JPEG / contrast) is stacked on top to narrow
the synthetic-to-real domain gap; the training loop embeds observation on
8 real IP5-M calibration pages (heatmap statistics only, no labels,
no training).

Compatibility discipline: the shared production objectives.center_loss
stays untouched; the sharpened loss lives in this script.
"""
from __future__ import annotations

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

from PIL import Image, ImageEnhance, ImageFilter

from training.molsight_dense.artifact import load_artifact
from training.molsight_dense.inputs import native_input
from training.molsight_dense.objectives import center_targets

ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
DET_CORPORA = [ROOT / n.strip() for n in os.environ.get(
    'MARKUSH_DET_CORPORA',
    'markush_render_v5,markush_render_v5b,markush_render_v6_indigo'
).split(',') if n.strip()]
DEVICE = 'cuda:0'
UPDATES = 20000
LR = 1e-4
BATCH = 2
SEED = 47


def center_loss_sharp(logits, target):
    """Sharpened center loss: positive term with gamma=1 ((1-p)² leaves a
    gradient weight of only 0.09 at p≈0.6, so centers cannot reach 1).
    The negative term keeps (1-target)⁴ suppression."""
    value = logits.float()
    positive = target.eq(1)
    negative = target.lt(1)
    probability = value.sigmoid()
    positive_loss = -F.logsigmoid(value) * (1 - probability) * positive
    negative_loss = (-F.logsigmoid(-value) * probability.square()
                     * (1 - target).pow(4) * negative)
    return (positive_loss.sum() + negative_loss.sum()) \
        / positive.sum().clamp_min(1)


def augment_img(img: Image.Image, rng) -> Image.Image:
    """Scan-degradation augmentation: narrows the ink-statistics gap
    between synthetic and real pages."""
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.MinFilter(3))   # thicken dark strokes
    if rng.random() < 0.4:
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality=int(rng.integers(30, 90)))
        buf.seek(0)
        img = Image.open(buf).convert('RGB')
    if rng.random() < 0.3:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 1.4))
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.7, 1.3))
    return img


def load_model(peak_threshold: float = 0.5):
    model, _ = load_artifact(str(ROOT / 'production_v2' / 'accept_artifact'),
                             DEVICE)
    v3 = torch.load(ROOT / 'm2_perception_train_v3' / 'train' /
                    'final_head.pth', map_location='cpu', weights_only=False)
    model.backbone.load_state_dict(v3['backbone'])
    import dataclasses
    model.head.config = dataclasses.replace(
        model.head.config, peak_threshold=peak_threshold)
    for p in model.parameters():
        p.requires_grad_(False)
    for name in ['center', 'offset']:
        for p in getattr(model.head, name).parameters():
            p.requires_grad_(True)
    model.eval()
    return model


def page_tensors(model, rec, rng=None):
    img = Image.open(io.BytesIO(rec['page_image_bytes'])).convert('RGB')
    pts = np.asarray(rec['coords_px'], dtype=np.float32)
    if rng is not None:
        img = augment_img(img, rng)
    image, coords, _ = native_input(img, pts, 768, augment=False)
    return image.unsqueeze(0).to(DEVICE), torch.as_tensor(
        coords, dtype=torch.float32, device=DEVICE)


def load_real_calibration():
    """8 real IP5-M calibration pages (images only; no labels enter training)."""
    import pyarrow.parquet as pq
    from evaluate_two_stage import SNAP
    t = pq.read_table(SNAP / 'ip5-markush' / 'test-00000-of-00001.parquet')
    rows = t.to_pylist()[:8]
    return [{'png': Image.open(io.BytesIO(r['page_image']['bytes']))
             .convert('RGB')} for r in rows]


def main():
    torch.manual_seed(SEED)
    records = []
    for corpus in DET_CORPORA:
        part = json.load(open(corpus / 'generation_report.json'))['records']
        print(f'corpus {corpus.name}: {len(part)} pages', flush=True)
        records.extend(part)
    for rec in records:
        rec['page_image_bytes'] = Path(rec['file_path']).read_bytes()
    print(f'train pages: {len(records)}', flush=True)
    real_cal = load_real_calibration()
    model = load_model()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print('trainable params:', sum(p.numel() for p in trainable), flush=True)
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=1e-4)
    rng = np.random.default_rng(SEED)
    out_dir = ROOT / 'm5_detection_ft3'
    (out_dir / 'train').mkdir(parents=True, exist_ok=True)
    log = (out_dir / 'train' / 'updates.jsonl').open('w')
    began = time.monotonic()

    for update in range(1, UPDATES + 1):
        losses = []
        for _ in range(BATCH):
            rec = records[int(rng.integers(0, len(records)))]
            image, coords = page_tensors(model, rec, rng)
            encoded = model.head.encode(
                image, model.backbone.get_image_features(image))
            h, w = encoded['heatmap'].shape[-2:]
            try:
                target, indices, offsets = center_targets(coords, h, w)
            except ValueError:
                continue
            terms_c = center_loss_sharp(encoded['heatmap'][0, 0], target)
            predicted = encoded['offset'][0, :, indices[:, 1],
                                          indices[:, 0]].transpose(0, 1)
            terms_o = F.l1_loss(predicted.float(), offsets.float())
            losses.append(terms_c + terms_o)
        if not losses:
            continue
        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 5.0)
        opt.step()
        if update % 200 == 0:
            model.eval()
            peaks, real_peaks = [], []
            with torch.no_grad():
                for rec in records[:8]:
                    image, _ = page_tensors(model, rec)
                    encoded = model.head.encode(
                        image, model.backbone.get_image_features(image))
                    peaks.append(round(float(
                        encoded['heatmap'].sigmoid().max()), 3))
                for rc in real_cal:
                    image, _, _ = native_input(rc['png'], np.empty((0, 2)),
                                               768, augment=False)
                    encoded = model.head.encode(
                        image.unsqueeze(0).to(DEVICE),
                        model.backbone.get_image_features(
                            image.unsqueeze(0).to(DEVICE)))
                    real_peaks.append(round(float(
                        encoded['heatmap'].sigmoid().max()), 3))
            row = {'update': update, 'loss': round(float(loss), 4),
                   'peak_max_8pages': peaks,
                   'real_peak_max_8pages': real_peaks,
                   'seconds': round(time.monotonic() - began, 1)}
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)
        if update % 5000 == 0:
            torch.save({'head': model.head.state_dict(), 'updates': update},
                       out_dir / 'train' / f'det_{update:06d}.pth')
    torch.save({'head': model.head.state_dict(), 'updates': UPDATES},
               out_dir / 'train' / 'det_final.pth')
    print('detection ft3 done', flush=True)


if __name__ == '__main__':
    main()
