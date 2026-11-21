"""IP5-M strict_canon 回归门（DESIGN §6：感知+组装回归门）。

全真实推理口径（零 oracle 输入）：IP5-M 575 页主分母（classify_dataset
固定先验）→ 生产 v2 检测（native_input 768 + peaks）→ markush 头
（rnode 分类 + glyph_box ROI + CTC 转写）→ dummy 化 + 契约 emit →
strict_canon vs 金标。首个数字 = 基线；此后 flow/AR 更换不得回退
（DESIGN §6：门槛 = 切换前已达标值，不参与判胜比较）。

失败桶（固定分母纪律：全部 575 页计入，失败不剔除）：
  no_atoms   检测无点
  parse      图谱解析/清洗失败
  emit       契约发射失败
  mismatch   strict_canon 不等
"""
import io
import json
import sys
import time
from collections import Counter
from dataclasses import replace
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
from markush_head import MarkushHead
from training.molsight_dense.artifact import load_artifact
from training.molsight_dense.model import (DenseConfig, decode_graph,
                                           sample_points)
from training.molsight_dense.inputs import native_input
from eval_perception import greedy_decode, GLYPH_HALF_H

ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
SNAP = Path('/home/dahuilangda/.cache/huggingface/hub/datasets--'
            'docling-project--MarkushGrapher-2-Datasets/snapshots/'
            'e90868cdd3b62f1fe175d9ede9e0c65485c4a96c')
DEVICE = 'cuda:0'
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0   # 0 = 全部分母
DET_CKPT = Path(sys.argv[2]) if len(sys.argv) > 2 else None  # 微调检测头
THR = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5       # 检测工作点
BOND_CONF = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0  # bond 边置信过滤（0=关）


def load_models(peak_threshold: float = 0.5):
    ckpt = torch.load(ROOT / 'm2_perception_train_v3' / 'train' /
                      'final_head.pth', map_location='cpu', weights_only=False)
    mid_cfg = DenseConfig(peak_threshold=peak_threshold, channels=96,
                          node_dim=256, line_channels=16)
    model, _ = load_artifact(str(ROOT / 'production_v2' / 'accept_artifact'),
                             DEVICE)
    # DenseConfig 是 frozen dataclass：用 replace 换检测工作点
    model.head.config = replace(model.head.config,
                                peak_threshold=peak_threshold)
    mh = MarkushHead(mid_cfg)
    mh.load_state_dict(ckpt['head'])
    mh = mh.to(DEVICE)
    model.backbone.load_state_dict(ckpt['backbone'])
    mh.backbone = model.backbone
    if DET_CKPT is not None:
        # R1 微调检测头（center/offset 在同骨干上适配 markush 页）
        det = torch.load(DET_CKPT, map_location='cpu', weights_only=False)
        model.head.load_state_dict(det['head'])
        print(f"loaded det-ft head: updates={det.get('updates')}", flush=True)
    model.eval()
    mh.eval()
    return model, mh, ckpt['vocab']


def page_rows():
    t = None
    import pyarrow.parquet as pq
    t = pq.read_table(SNAP / 'ip5-markush/test-00000-of-00001.parquet')
    rows = t.to_pylist()
    out = contract.classify_dataset(rows)
    print(f"分母: {len(out['denominator'])} "
          f"(Sg 排除 {out['excluded_sg']}, 多组分排除 {out['excluded_multi']})",
          flush=True)
    return out['denominator']


def run_page(model, mh, vocab, row):
    """单页全真实推理：返回 (status, predicted_emit|原因)。"""
    img = Image.open(io.BytesIO(row['page_image']['bytes']))
    image, _, _ = native_input(img, np.empty((0, 2)), 768, augment=False)
    image = image.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        semantic = model.backbone.get_image_features(image)
        encoded = model.head.encode(image, semantic)
        try:
            points, _scores = model.head.peaks(encoded)
        except Exception as error:
            return f'peak_error:{str(error)[:40]}', None
        if not points.shape[1]:
            return 'no_atoms', None
        try:
            states = model.head.read(encoded, points, image.shape[-1])
        except Exception as error:
            return f'read_error:{str(error)[:40]}', None
        if BOND_CONF > 0:
            # R1 第三轮：bond 边置信过滤——低置信的非 none 类压回 none，
            # 攻击低阈值点上的过连接价爆炸（parse 桶）
            jb = states['joint_bonds']
            probs_jb = jb.softmax(-1)
            conf_j, cls_j = probs_jb.max(-1)
            # 几何先验：bond 键长有物理范围（归一化坐标 < 0.12），
            # 远距对无论置信多高一律抑制（置信过滤实证无效——头是
            # 自信地错，不是弱置信）
            n_pts = points.shape[1]
            pd = torch.cdist(points[0], points[0])          # (N,N)
            far = pd > 0.12
            far_both = far | far.transpose(0, 1)
            diag = torch.eye(n_pts, dtype=torch.bool, device=cls_j.device)
            weak = (((cls_j != 0) & (conf_j < BOND_CONF)) | far_both | diag
                    ).unsqueeze(-1)
            suppress = torch.full_like(jb, -1e4)
            suppress[..., 0] = jb[..., 0]   # none 类 logit 保留
            states['joint_bonds'] = torch.where(weak, suppress, jb)
        # decode_graph 组装（与 predict_image 同路径）
        try:
            result = decode_graph(points, states)
        except Exception as error:
            return f'decode_error:{str(error)[:40]}', None
        if not result.get('parse_success'):
            return 'parse', None
        raw = result['raw_graph']
        chosen = raw['selected_query_indices']
        # markush：检出点上的 rnode 分类
        nodes = mh.atom_transformer(mh.node(sample_points(encoded['visual'],
                                                          points)))
        pred = mh.states['rnode'](nodes).argmax(-1).squeeze(0).tolist()
        flagged = [ci for ci in chosen if pred[ci] == 1]
        if not flagged:
            return 'no_rnode', None
        # glyph ROI（glyph_box 预测半宽，异常回退默认）
        Hf, Wf = encoded['visual'].shape[2], encoded['visual'].shape[3]
        labels = {}
        inv = {v: k for k, v in vocab.items()}
        gbox = mh.glyph_boxes(encoded)
        for ci in flagged:
            px, py = float(points[0, ci, 0]), float(points[0, ci, 1])
            gx = min(Wf - 1, max(0, int(px * Wf)))
            gy = min(Hf - 1, max(0, int(py * Hf)))
            hw, hh = gbox[0, :2, gy, gx].tolist()
            hw = min(0.12, max(0.012, hw))
            hh = min(0.06, max(0.012, hh))
            box = torch.tensor([[(px, py, hw, hh)]], device=DEVICE)
            logits = mh.ctc(encoded['visual'],
                            torch.as_tensor([box], device=DEVICE))
            labels[ci] = greedy_decode(logits[0, 0], vocab)
        # 构图：raw_graph atoms/edges（序 = chosen 序）→ dummy 化 → emit
        mol = Chem.RWMol()
        atom_map = {}
        for ai, atom in enumerate(raw['atoms']):
            try:
                a = Chem.Atom(atom['symbol'])
            except Exception:
                return 'parse', None
            idx = mol.AddAtom(a)
            atom_map[ai] = idx
        for edge in raw['edges']:
            bt = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
                  3: Chem.BondType.TRIPLE}.get(int(edge['kind']))
            if bt is None:
                return 'parse', None
            try:
                mol.AddBond(atom_map[edge['first']], atom_map[edge['second']],
                            bt)
            except Exception:
                return 'parse', None
        m = mol.GetMol()
        for ci in flagged:
            ai = chosen.index(ci)
            if ai in atom_map:
                m.GetAtomWithIdx(atom_map[ai]).SetAtomicNum(0)
        labels_by_idx = {}
        for ci, sym in labels.items():
            ai = chosen.index(ci)
            if ai in atom_map:
                labels_by_idx[atom_map[ai]] = sym
        try:
            m.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(m, catchErrors=True)
            pred_emit = contract.emit(m, tuple(labels_by_idx.get(i, '')
                                               for i in range(m.GetNumAtoms())))
        except Exception:
            return 'emit', None
        return 'ok', pred_emit


def main():
    model, mh, vocab = load_models(peak_threshold=THR)
    denom = page_rows()
    print(f'工作点 peak_threshold={THR}', flush=True)

    def guarded(row):
        try:
            return run_page(model, mh, vocab, row)
        except Exception as error:
            return f'page_error:{str(error)[:60]}', None
    if LIMIT:
        denom = denom[:LIMIT]
    counts = Counter()
    strict = scaffold_ok = 0
    began = time.monotonic()
    per_page = []
    for ri, row in enumerate(denom):
        status, pred = guarded(row)
        counts[status] += 1
        if status == 'ok':
            gold = row.get('cxsmiles_dataset') or ''
            hit = contract.strict_canon(pred, gold)
            strict += int(hit)
            if hit:
                scaffold_ok += 1
            per_page.append({'i': ri, 'status': status, 'strict': hit,
                             'pred': pred})
        else:
            per_page.append({'i': ri, 'status': status})
        if (ri + 1) % 25 == 0:
            el = time.monotonic() - began
            print(f"  {ri+1}/{len(denom)}  strict {strict}/{ri+1}  "
                  f"buckets {dict(counts)}  {el:.0f}s", flush=True)
    report = {
        'denominator': len(denom),
        'strict_canon': strict,
        'strict_rate': round(strict / max(1, len(denom)), 4),
        'buckets': dict(counts),
        'peak_threshold': THR,
        'bond_conf': BOND_CONF,
        'det_ckpt': str(DET_CKPT) if DET_CKPT else 'production',
        'seconds': round(time.monotonic() - began, 1),
        'gate_meaning': ('感知+组装回归门基线（DESIGN §6）：首个数字为基线，'
                         'flow/AR 更换不得使其回退'),
    }
    out = ROOT / 'm2_perception_train_v3' / 'ip5m_gate_baseline.json'
    out.write_text(json.dumps({'report': report,
                               'pages': per_page}, indent=1) + '\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
