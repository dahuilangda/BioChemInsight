"""Held-out evaluation: greedy CTC decode + R-node detection.

评测集 = markush_render_heldout：88 个与训练 pool 三级不相交
（exact+canonical+Murcko）的 test-shard scaffold × 3 渲染风格。
骨干解冻后随训练漂移——优先从 checkpoint 成对加载 backbone+head。
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, '/data/BioChemInsight')
sys.path.insert(0, '/data/BioChemInsight/training/molsight_runtime')

import numpy as np
from PIL import Image
from markush_head import MarkushHead
from training.molsight_dense.artifact import load_artifact
from training.molsight_dense.model import DenseConfig, sample_points

ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
RUN = ROOT / 'm2_perception_train_v3'
CORPUS = ROOT / 'markush_render_heldout'
INPUT_SIZE = 768
GLYPH_HALF_W_PER_CHAR = 0.012   # 与 train_perception 同一测量约定
GLYPH_HALF_H = 0.018


def greedy_decode(logits, vocab):
    inv = {v: k for k, v in vocab.items()}
    ids = logits.argmax(-1).tolist()
    out, prev = [], 0
    for i in ids:
        if i != prev and i != 0:
            out.append(inv.get(i, '?'))
        prev = i
    return ''.join(out)


def edit_distance(a, b):
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(dp[j] + 1, cur[-1] + 1, dp[j - 1] + (ca != cb)))
        dp = cur
    return dp[-1]


def main():
    n_eval = int(sys.argv[1]) if len(sys.argv) > 1 else 0   # 0 = 全部
    ckpt_path = (Path(sys.argv[2]) if len(sys.argv) > 2
                 else RUN / 'train' / 'final_head.pth')
    device = 'cuda:0'
    report = json.load(open(CORPUS / 'generation_report.json'))['records']
    eval_recs = report if n_eval == 0 else report[:n_eval]
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    vocab = ckpt['vocab']
    mid_cfg = DenseConfig(peak_threshold=.5, channels=96, node_dim=256,
                          line_channels=16)
    model, _ = load_artifact(str(RUN.parent / 'production_v2' /
                                 'accept_artifact'), device)
    mh = MarkushHead(mid_cfg)
    mh.load_state_dict(ckpt['head'])
    mh = mh.to(device)
    if 'backbone' in ckpt:
        # 骨干解冻随训练漂移：head 必须配训练终态骨干
        model.backbone.load_state_dict(ckpt['backbone'])
        paired = 'trained-backbone (paired load)'
    else:
        paired = 'production-backbone (UNPAIRED — head trained on drift)'
    mh.backbone = model.backbone
    mh.eval()
    print(f'eval {len(eval_recs)} records | {ckpt_path.name} | {paired}',
          flush=True)
    rnode_tp = rnode_pred = rnode_gold = 0
    cer_num = cer_den = exact = glyphs = 0
    with torch.no_grad():
        for rec in eval_recs:
            im = np.asarray(Image.open(rec['file_path']).convert('RGB'))
            t = torch.tensor(im.transpose(2, 0, 1), dtype=torch.float32,
                             device=device) / 255
            with torch.no_grad():
                semantic = mh.backbone.get_image_features(t.unsqueeze(0))
            encoded = mh.encode(t.unsqueeze(0), semantic)
            pts = torch.tensor([[x / INPUT_SIZE, y / INPUT_SIZE]
                                for x, y in rec['coords_px']],
                               device=device).unsqueeze(0)
            nodes = mh.atom_transformer(
                mh.node(sample_points(encoded['visual'], pts)))
            # squeeze batch 维：argmax 保留 (1,N)，外层 zip 会拿 batch 元组
            # 与 int 比较——恒假（此前评估的 0.0 是此形状 bug 的假阴性）
            pred = mh.states['rnode'](nodes).argmax(-1).squeeze(0).tolist()
            gold = [1 if i in rec['rnode_atoms'] else 0
                    for i in range(rec['num_atoms'])]
            for p_, g_ in zip(pred, gold):
                if p_ == 1 and g_ == 1:
                    rnode_tp += 1
                if p_ == 1:
                    rnode_pred += 1
                if g_ == 1:
                    rnode_gold += 1
            # CTC 与训练同调用（mh.ctc.forward）：手工 ROI 展开此前有两处
            # 错线——box 约定 (x0,y0,w,h) ≠ roi_grid 的 (cx,cy,half_w,half_h)，
            # 且 permute 后 height-major 展平 ≠ forward 的 channels-major，
            # ctc.out 权重排布被打乱 → CER≈1 假象
            boxes = [[x / INPUT_SIZE, y / INPUT_SIZE,
                      GLYPH_HALF_W_PER_CHAR * len(sym), GLYPH_HALF_H]
                     for (x, y), sym in zip(rec['rnode_coords_px'],
                                            rec['glyph_symbols'])]
            logits = mh.ctc(encoded['visual'],
                            torch.as_tensor([boxes], device=device))
            for ni, sym in enumerate(rec['glyph_symbols']):
                text = greedy_decode(logits[0, ni], vocab)
                cer_num += edit_distance(text, sym)
                cer_den += max(1, len(sym))
                exact += int(text == sym)
                glyphs += 1
    P = rnode_tp / max(1, rnode_pred)
    R = rnode_tp / max(1, rnode_gold)
    print(json.dumps({
        'held_out_scaffolds': len({r['scaffold_key'] for r in eval_recs}),
        'held_out_records': len(eval_recs),
        'rnode_P': round(P, 4), 'rnode_R': round(R, 4),
        'glyph_exact': f'{exact}/{glyphs}',
        'glyph_CER': round(cer_num / max(1, cer_den), 4)}), flush=True)


if __name__ == '__main__':
    main()
