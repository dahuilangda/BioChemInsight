"""Tier A 合成回归门：oracle 骨架几何 + 预测符号转写的 strict_canon。

链路：held-out 合成渲染 → v3 感知（GT 点位/框约定——合成自标注）→
预测符号 → 契约 emit（oracle 骨架 mol + 预测标签）→ strict_canon vs
注记金标 emit。

门范围（如实披露）：检测域差（生产检测器在自渲染/真实页上盲，R1 轨道）
使点位采用合成自标注 oracle；本门覆盖 rnode 分类 + 字形转写 + 编号发射
+ strict_canon 机械——flow/AR 语义更换时不得回退（DESIGN §6）。
与 Tier B（ip5m_gate.py 真实页全真实推理）分开披露。
"""
import json
import sys
import time
from collections import Counter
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

import contract
from eval_perception import GLYPH_HALF_H, GLYPH_HALF_W_PER_CHAR, greedy_decode
from markush_head import MarkushHead
from training.molsight_dense.artifact import load_artifact
from training.molsight_dense.model import DenseConfig, sample_points

ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
INPUT_SIZE = 768
DEVICE = 'cuda:0'
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0   # 0 = 全部 255


def load_perception():
    ckpt = torch.load(ROOT / 'm2_perception_train_v3' / 'train' /
                      'final_head.pth', map_location='cpu', weights_only=False)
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


def transcribe(mh, vocab, rec):
    """感知转写：返回每 rnode 的预测符号（GT 点位/框，eval 同口径）。"""
    im = np.asarray(Image.open(rec['file_path']).convert('RGB'))
    t = torch.tensor(im.transpose(2, 0, 1), dtype=torch.float32,
                     device=DEVICE) / 255
    with torch.no_grad():
        semantic = mh.backbone.get_image_features(t.unsqueeze(0))
        encoded = mh.encode(t.unsqueeze(0), semantic)
        pts = torch.tensor([[x / INPUT_SIZE, y / INPUT_SIZE]
                            for x, y in rec['coords_px']],
                           device=DEVICE).unsqueeze(0)
        nodes = mh.atom_transformer(mh.node(sample_points(encoded['visual'],
                                                          pts)))
        pred = mh.states['rnode'](nodes).argmax(-1).squeeze(0).tolist()
        gold = [1 if i in rec['rnode_atoms'] else 0
                for i in range(rec['num_atoms'])]
        boxes = [[x / INPUT_SIZE, y / INPUT_SIZE,
                  GLYPH_HALF_W_PER_CHAR * len(sym), GLYPH_HALF_H]
                 for (x, y), sym in zip(rec['rnode_coords_px'],
                                        rec['glyph_symbols'])]
        logits = mh.ctc(encoded['visual'],
                        torch.as_tensor([boxes], device=DEVICE))
        texts = [greedy_decode(logits[0, ni], vocab)
                 for ni in range(logits.shape[1])]
    return pred, gold, texts


def main():
    mh, vocab = load_perception()
    recs = json.load(open(ROOT / 'markush_render_heldout' /
                          'generation_report.json'))['records']
    if LIMIT:
        recs = recs[:LIMIT]
    counts = Counter()
    strict = 0
    began = time.monotonic()
    detail = []
    for ri, rec in enumerate(recs):
        try:
            pred, gold, texts = transcribe(mh, vocab, rec)
        except Exception as error:
            counts[f'percept_error'] += 1
            detail.append({'i': ri, 'status': f'percept_error:{error}'})
            continue
        if sum(pred) != len(rec['rnode_atoms']) or \
                any(p != g for p, g in zip(pred, gold)):
            counts['rnode_mismatch'] += 1
            detail.append({'i': ri, 'status': 'rnode_mismatch'})
            continue
        # 金标 mol（core_smiles 含编号 dummy）+ 预测标签 emit
        gm = Chem.MolFromSmiles(rec['core_smiles'])
        if gm is None:
            counts['gold_unparsable'] += 1
            continue
        dummies = [a.GetIdx() for a in gm.GetAtoms() if a.GetAtomicNum() == 0]
        labels = tuple(texts[dummies.index(i)] if i in dummies else ''
                       for i in range(gm.GetNumAtoms()))
        try:
            pred_emit = contract.emit(gm, labels)
            gold_emit = contract.emit(gm, tuple(
                rec['glyph_symbols'][dummies.index(i)] if i in dummies else ''
                for i in range(gm.GetNumAtoms())))
        except Exception as error:
            counts['emit_error'] += 1
            detail.append({'i': ri, 'status': f'emit_error:{error}'})
            continue
        hit = contract.strict_canon(pred_emit, gold_emit)
        strict += int(hit)
        counts['label_exact'] += int(texts == rec['glyph_symbols'])
        counts['strict_pass'] += int(hit)
        detail.append({'i': ri, 'status': 'scored', 'strict': hit,
                       'pred_labels': texts,
                       'gold_labels': rec['glyph_symbols']})
        if (ri + 1) % 50 == 0:
            print(f'  {ri+1}/{len(recs)} strict {strict}/{ri+1} '
                  f'{time.monotonic()-began:.0f}s', flush=True)
    report = {
        'denominator': len(recs),
        'strict_canon': strict,
        'strict_rate': round(strict / max(1, len(recs)), 4),
        'label_exact_pages': counts['label_exact'],
        'buckets': {k: v for k, v in counts.items()},
        'seconds': round(time.monotonic() - began, 1),
        'gate_meaning': ('Tier A 合成回归门（DESIGN §6）：oracle 骨架几何 + '
                         '预测符号转写的 strict_canon；flow/AR 更换不得使其回退'),
    }
    out = ROOT / 'm2_perception_train_v3' / 'synthetic_gate_baseline.json'
    out.write_text(json.dumps({'report': report, 'pages': detail},
                              indent=1) + '\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
