"""M5 语义头训练：条件缓存（§49 一次性生成）→ DFM masked-core 训练 →
合成 held-out 符号级替代集 strict 评测（§3.5 双评测之合成侧）。

监督 = markush_render_v5 / semheldout 渲染自标注 (symbol → alternatives)
（100% 渲染器提供，无需人工）。条件 = v3 冻结感知（GT 点位约定）的
节点 token / 附着向量 / 字形 ROI / CTC conv / 定义表文本（detach）。

用法：
  python train_semantic.py cache    # 感知条件缓存（GPU）
  python train_semantic.py train    # DFM 训练 20k updates（缓存后 CPU/GPU 均可）
  python train_semantic.py eval     # semheldout 符号级替代集 strict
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
LR = 1e-4          # trunk/embed/head 基础 lr（5e-5 下有效 Adam
                   # 步 <1%，系统性欠训练）
LR_COND = 3e-4     # 条件通路（cond_enc/cross）分组 lr——死连接修复后
                   # 该通路需要更多有效步
UPDATES = int(os.environ.get('MARKUSH_SEM_UPDATES', 40000))
BATCH = 8
DEFN_VOCAB_CAP = 96   # ConditionEncoder defn_vocab 硬上限


def load_perception():
    from markush_head import MarkushHead
    from training.molsight_dense.artifact import load_artifact
    from training.molsight_dense.model import DenseConfig
    # 语义条件缓存与感知 checkpoint 配对（env 可覆盖；默认 M2.6 最佳）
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
    """替代串目标词表 + 定义文本词表（闭集，语料内统计）。"""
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
    """替代串列表 → (targets (K,L), slot_exists (K,))。"""
    targets = torch.full((MAX_SLOTS, MAX_LEN), PAD_ID, dtype=torch.long)
    slot_exists = torch.zeros(MAX_SLOTS)
    for ki, alt in enumerate(sorted(alts)[:MAX_SLOTS]):
        slot_exists[ki] = 1
        for li, ch in enumerate(alt[:MAX_LEN]):
            targets[ki, li] = tgt_stoi[ch]
    return targets, slot_exists


def build_defn(symbol: str, alts: list[str], defn_stoi):
    """「SYM = a, b, c」→ 固定长 token（超出截断，不足 PAD）。"""
    text = f'{symbol} = ' + ', '.join(sorted(alts))
    ids = [defn_stoi[ch] for ch in text[:MAX_DEFN]]
    ids += [PAD_ID] * (MAX_DEFN - len(ids))
    return torch.tensor(ids, dtype=torch.long)


def extract_conditioning(mh, vocab, rec, tgt_stoi, defn_stoi):
    """感知条件 + 监督目标（GT 点位约定，eval 同口径）。
    审计高-2：语义语料页为 1024px 而 mh 在「整页 resize 768」帧下训练
    ——旧代码 1024 图直接 /255 + x/768 坐标 = 视觉条件采样位置偏移
    127px（cosine -0.054），视觉通道功能性死亡。修复：整页 resize
    768 + 坐标 ×(768/max(w,h))/768（与 train_perception 帧一致）。"""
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
            # 同帧修复（审计高-2）：坐标 ×factor 后再 /INPUT_SIZE；
            # hw/GLYPH_HALF_H 已是归一化单位（0.012/字符），不缩放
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
    """载入缓存；canon=(tgt_stoi, defn_stoi) 时把 per-corpus id 重映射到
    全局词表（各语料词表独立排序编码，40/41 公共字符 id 互异
    ——跨语料训练混用两套 id 空间、跨语料评测直接喂缓存 id = 模型读到
    乱码定义文本，DFM 真实 held-out 能力被完全掩盖）。"""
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
    """跨语料统一 defn/tgt 词表（H2 修复的另一半：训练侧多语料共享同一
    id 空间；checkpoint 内保存全局词表供评测重映射）。"""
    tgt_chars, defn_chars = set(), set()
    for name in corpus_names:
        v = json.load(open(str(ROOT / name / 'cache' / 'vocabs.json')))
        tgt_chars |= set(v['tgt_stoi'])
        defn_chars |= set(v['defn_stoi'])
    assert len(defn_chars) + VOCAB_OFFSET <= DEFN_VOCAB_CAP, \
        f'defn 词表超上限：{len(defn_chars)} 字符（cap {DEFN_VOCAB_CAP}）'
    tgt_stoi = {c: VOCAB_OFFSET + i for i, c in enumerate(sorted(tgt_chars))}
    defn_stoi = {c: VOCAB_OFFSET + i for i, c in enumerate(sorted(defn_chars))}
    return tgt_stoi, defn_stoi


def remap_ids(t: torch.Tensor, from_stoi: dict, to_stoi: dict) -> torch.Tensor:
    """per-corpus id → 全局 id。控制 id（< VOCAB_OFFSET）恒定；目标词表
    没有的字符 → PAD(1)（defn 侧信息损失，targets 侧训练集不应出现）。"""
    lut = torch.arange(VOCAB_OFFSET, dtype=torch.long)
    mx = max(from_stoi.values()) + 1 if from_stoi else VOCAB_OFFSET
    lut = torch.cat([lut, torch.full((mx - VOCAB_OFFSET,), PAD_ID,
                                     dtype=torch.long)])
    for old, ch in ((v, k) for k, v in from_stoi.items()):
        lut[old] = to_stoi.get(ch, PAD_ID)
    return lut[t]


def param_groups(model, cond_prefixes=('cond_enc.',)):
    """条件通路（cond_enc / cross）单独 lr 组——死连接修复与
    欠训练修复都集中在该通路，需要高于 trunk 的有效步数。
    审计中-2：'.cross.' 前导点匹配对 AR 顶层 cross.* 失效（0/14 入组，
    DFM/AR 条件通路有效步差 3 倍、竞技不公平）——补 startswith。"""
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
        # 每样本符号数不同（ragged R）→ 逐样本 (1,R,…) 前向后聚合
        losses = []
        for i in picks:
            d = items[int(i)][1]
            # 感知特征 dropout（p=0.5 整样本置零）：砍掉「记忆 scaffold→
            # 替代集」的捷径，强制语义头读取 defn 文本（反事实探针证明
            # 通道有效但被记忆路线压制——held-out 上的失败模式）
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
    # held-out 缓存 defn id 是该语料自己的词表空间——按
    # checkpoint 全局词表重映射后再喂模型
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


def _ar_make_model(ckpt):
    from ar_semantic import ArcSemantic
    n_char = max(int(v) for v in ckpt['ar_stoi'].values()) + 1
    model = ArcSemantic(n_char + 4).to(DEVICE)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model


def mode_train_ar():
    """AR 语义头：同缓存监督、同更新数（DESIGN §4 同预算竞技）。
    MARKUSH_SEM_CORPORA 可选多语料（如 v5+v5b：同 scaffold 双分配使
    查表失效，强制读 defn）。全局词表（H2）+ checkpoint 内保存 defn_stoi
    供评测重映射。"""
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
            # 感知特征 dropout（与 DFM 同一捷径移除纪律）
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
            kp = model.cond_enc.defn_pad_mask(defn)   # 审计 M3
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
    # held-out defn id → checkpoint 全局词表重映射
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
            kp = model.cond_enc.defn_pad_mask(defn)   # 审计 M3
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
    """§6 主判据：DFM vs AR 符号级替代集 strict + paired bootstrap CI。"""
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
        verdict = f'DFM 胜（AR−DFM {diff_pt}pt，95%CI {ci}，CI 不含 0）'
    elif ci[0] > 0 or (diff_pt >= 1.5 and ci[1] > 0):
        verdict = f'AR 胜（AR−DFM {diff_pt}pt，95%CI {ci}，CI 不含 0）'
    else:
        verdict = f'平（AR−DFM {diff_pt}pt，95%CI {ci} 含 0）'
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
    """pointer/copy AR：同缓存监督（v5+v5b+c+d 多分配）。
    copy_map: defn id → AR 目标 id（可拷字符）；不可拷 = AR_PAD。"""
    torch.manual_seed(SEED)
    from ar_pointer import ArcPointer
    from ar_semantic import (ar_build_sequence, ar_build_vocab,
                             AR_FIRST_CHAR, AR_PAD)
    corpora = [ROOT / n.strip() for n in os.environ.get(
        'MARKUSH_SEM_CORPORA',
        'markush_render_v5,markush_render_v5b,markush_render_v5c,'
        'markush_render_v5d').split(',') if n.strip()]
    # 审计中-3：多语料必须走全局词表 + remap（旧代码混用 per-corpus
    # id 空间，v5b 字符在 v5 词表外直接 KeyError）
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
    # defn 词表取训练时全量（checkpoint 内），保证 embed 形状一致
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
    # 审计 H2/中-3：held-out defn id → checkpoint 全局词表重映射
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
            # 停止由模型自决（不读金标符号数）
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
