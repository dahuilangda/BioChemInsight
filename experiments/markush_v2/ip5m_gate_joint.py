"""Tier B 门——联合域适配 checkpoint 版：backbone+head+mh 三件套加载。
用法：python ip5m_gate_joint.py <ckpt.pth> <thr> [out_json]
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, '/data/BioChemInsight')
sys.path.insert(0, '/data/BioChemInsight/training/molsight_runtime')

import io

from PIL import Image
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')

from rdkit import Chem
import contract   # ip5m_gate 的模块级 argv 解析会炸——直接从源导入
from training.molsight_dense.artifact import load_artifact
from training.molsight_dense.inputs import native_input
from training.molsight_dense.model import (DenseConfig, decode_graph,
                                           sample_points)
from markush_head import MarkushHead
from eval_perception import greedy_decode
import pyarrow.parquet as pq

SNAP = Path('/home/dahuilangda/.cache/huggingface/hub/datasets--'
            'docling-project--MarkushGrapher-2-Datasets/snapshots/'
            'e90868cdd3b62f1fe175d9ede9e0c65485c4a96c')


def page_rows():
    t = pq.read_table(SNAP / 'ip5-markush' / 'test-00000-of-00001.parquet')
    rows = t.to_pylist()
    out = contract.classify_dataset(rows)
    print(f"分母: {len(out['denominator'])} "
          f"(Sg 排除 {out['excluded_sg']}, 多组分排除 {out['excluded_multi']})",
          flush=True)
    return out['denominator']

ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
DEVICE = 'cuda:0'


def load_joint(ckpt_path: str, peak_threshold: float = 0.3,
               head_override: str | None = None):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model, _ = load_artifact(str(ROOT / 'production_v2' / 'accept_artifact'),
                             DEVICE)
    model.backbone.load_state_dict(ckpt['backbone'])
    if any(k.startswith('det_trunk.') for k in ckpt['dense_head']):
        # V2 工程化头（CenterNet 干 + Fourier 读出）
        from heads_v2 import DenseHeadV2
        model.head = DenseHeadV2(model.head.config)
    model.head.load_state_dict(ckpt['dense_head'])
    ov = None
    if head_override:
        ov = torch.load(head_override, map_location='cpu',
                        weights_only=False)
        model.head.load_state_dict(ov.get('head') or ov['dense_head'])
        print(f'head override: updates={ov.get("updates")}', flush=True)
    model.head.config = replace(model.head.config,
                                peak_threshold=peak_threshold)
    mid_cfg = DenseConfig(peak_threshold=peak_threshold, channels=96,
                          node_dim=256, line_channels=16)
    mh = MarkushHead(mid_cfg)
    # 训练脚本保存时 mh.backbone = model.backbone 把骨干注册成了 mh 子模块
    # ——过滤 backbone.* 键（骨干从 ckpt['backbone'] 独立加载）
    mh_src = ckpt.get('mh') or torch.load(
        str(ROOT / 'm5_domain_joint5' / 'train' / 'joint5_final.pth'),
        map_location='cpu', weights_only=False)['mh']
    mh_state = {k: v for k, v in mh_src.items()
                if not k.startswith('backbone.')}
    mh.load_state_dict(mh_state)
    if head_override and 'mh' in ov:
        # 读出噪声训练的 mh（rnode/ctc 头）覆盖——同样过滤 backbone.*
        ov_mh = {k: v for k, v in ov['mh'].items()
                 if not k.startswith('backbone.')}
        mh.load_state_dict(ov_mh, strict=False)
    mh = mh.to(DEVICE)
    mh.backbone = model.backbone
    model = model.to(DEVICE)
    model.eval()
    mh.eval()
    return model, mh


def chem_prune_decode(model, mh, vocab, row, tau=0.3, max_remove=24,
                      remove_per_iter=2):
    """化学校验回删解码（AtomLenz 模式，外部调研最高杠杆项）：
    峰值全部保留 → decode → 化学校验失败则按置信删最低点重读重解码。
    无需重训的装配后处理，直攻 2-7× 过检与文本假阳。"""
    img = Image.open(io.BytesIO(row['page_image']['bytes']))
    image, _, _ = native_input(img, np.empty((0, 2)), 768, augment=False)
    t = image.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        semantic = model.backbone.get_image_features(t)
        encoded = model.head.encode(t, semantic)
        points, scores = model.head.peaks(encoded)
        if not points.shape[1]:
            return 'no_atoms', None
        n0 = points.shape[1]
        pts, sc = points, scores
        n_removed = 0
        while True:
            try:
                states = model.head.read(encoded, pts, t.shape[-1])
                result = decode_graph(pts, states)
            except Exception as e:
                result = {'parse_success': False,
                          'error_code': f'decode:{str(e)[:24]}'}
            if result.get('parse_success'):
                return chem_emit(model, mh, vocab, encoded, pts, states,
                                 result, sc)
            if n_removed >= max_remove or pts.shape[1] <= 6:
                return f'parse:{result.get("error_code", "?")[:24]}', None
            # 删最低置信 remove_per_iter 点
            order = torch.argsort(sc, descending=True)
            keep = order[:max(6, pts.shape[1] - remove_per_iter)]
            keep, _ = keep.sort()
            pts = pts[:, keep]
            sc = sc[keep]
            n_removed += remove_per_iter


def chem_emit(model, mh, vocab, encoded, pts, states, result, scores):
    """parse 成功后的 rnode/CTC/装配段（与 run_page 同逻辑）。"""
    raw = result['raw_graph']
    chosen = raw['selected_query_indices']
    nodes = mh.atom_transformer(mh.node(sample_points(encoded['visual'],
                                                      pts)))
    pred = mh.states['rnode'](nodes).argmax(-1).squeeze(0).tolist()
    flagged = [ci for ci in chosen if pred[ci] == 1]
    if not flagged:
        return 'no_rnode', None
    Hf, Wf = encoded['visual'].shape[2], encoded['visual'].shape[3]
    labels = {}
    gbox = mh.glyph_boxes(encoded)
    for ci in flagged:
        px, py = float(pts[0, ci, 0]), float(pts[0, ci, 1])
        gx = min(Wf - 1, max(0, int(px * Wf)))
        gy = min(Hf - 1, max(0, int(py * Hf)))
        hw, hh = gbox[0, :2, gy, gx].tolist()
        hw = min(0.12, max(0.012, hw))
        hh = min(0.06, max(0.012, hh))
        box = torch.tensor([[(px, py, hw, hh)]], device=DEVICE)
        logits = mh.ctc(encoded['visual'], torch.as_tensor([box],
                        device=DEVICE))
        labels[ci] = greedy_decode(logits[0, 0], vocab)
    mol = Chem.RWMol()
    atom_map = {}
    for ai, atom in enumerate(raw['atoms']):
        try:
            atom_map[ai] = mol.AddAtom(Chem.Atom(atom['symbol']))
        except Exception:
            return 'parse', None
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


def run_page(model, mh, vocab, row):
    img = Image.open(io.BytesIO(row['page_image']['bytes']))
    image, _, _ = native_input(img, np.empty((0, 2)), 768, augment=False)
    image = image.unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        semantic = model.backbone.get_image_features(image)
        encoded = model.head.encode(image, semantic)
        try:
            points, _ = model.head.peaks(encoded)
        except Exception as e:
            return f'peak_error:{str(e)[:40]}', None
        if not points.shape[1]:
            return 'no_atoms', None
        try:
            states = model.head.read(encoded, points, image.shape[-1])
        except Exception as e:
            return f'read_error:{str(e)[:40]}', None
        try:
            result = decode_graph(points, states)
        except Exception as e:
            return f'decode_error:{str(e)[:40]}', None
        if not result.get('parse_success'):
            return 'parse', None
        raw = result['raw_graph']
        chosen = raw['selected_query_indices']
        nodes = mh.atom_transformer(mh.node(sample_points(encoded['visual'],
                                                          points)))
        pred = mh.states['rnode'](nodes).argmax(-1).squeeze(0).tolist()
        flagged = [ci for ci in chosen if pred[ci] == 1]
        if not flagged:
            return 'no_rnode', None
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
        mol = Chem.RWMol()
        atom_map = {}
        for ai, atom in enumerate(raw['atoms']):
            try:
                a = Chem.Atom(atom['symbol'])
            except Exception:
                return 'parse', None
            atom_map[ai] = mol.AddAtom(a)
        for edge in raw['edges']:
            bt = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
                  3: Chem.BondType.TRIPLE}.get(int(edge['kind']))
            if bt is None:
                return 'parse', None
            try:
                mol.AddBond(atom_map[edge['first']],
                            atom_map[edge['second']], bt)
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
    ckpt_path = sys.argv[1]
    thr = float(sys.argv[2])
    out_json = sys.argv[3] if len(sys.argv) > 3 else '/tmp/joint_gate.json'
    head_ov = sys.argv[4] if len(sys.argv) > 4 else None
    model, mh = load_joint(ckpt_path, thr, head_override=head_ov)
    vocab = torch.load(ROOT / 'm26_perception_ft' / 'train' /
                       'final_head.pth', map_location='cpu',
                       weights_only=False)['vocab']
    denom = page_rows()
    counts = Counter()
    strict = 0
    began = time.monotonic()
    for ri, row in enumerate(denom):
        try:
            status, pred = run_page(model, mh, vocab, row)
        except Exception as error:
            status, pred = f'page_error:{str(error)[:50]}', None
        counts[status] += 1
        if status == 'ok':
            gold = row.get('cxsmiles_dataset') or ''
            hit = contract.strict_canon(pred, gold)
            strict += int(hit)
        if (ri + 1) % 100 == 0:
            print(f'  {ri+1}/{len(denom)} strict {strict} '
                  f'{dict(counts)} {time.monotonic()-began:.0f}s',
                  flush=True)
    report = {'ckpt': ckpt_path, 'thr': thr, 'denominator': len(denom),
              'strict_canon': strict,
              'strict_rate': round(strict / max(1, len(denom)), 4),
              'buckets': dict(counts),
              'seconds': round(time.monotonic() - began, 1)}
    Path(out_json).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
