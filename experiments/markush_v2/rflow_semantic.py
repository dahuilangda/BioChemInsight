"""R-flow 语义阶段：masked-core 离散流匹配头（DESIGN §3 / §3.5 / §3.6）。

任务：每个 R-node 符号 → 替代值集合（集合值、无序，2–5 条短串为主）。
条件 = 冻结感知的 detach 特征（节点 token、附着向量、字形 ROI 特征、
CTC 转写嵌入）。trunk = d_model 192 × 3 层 + 1 层 cross-attention 条件器
+ 嵌入/输出（DESIGN §3 重算账目 ≈2.1–2.2M @512 维缓存条件；实际参数
账目随条件维度实例化而变，param_budget_report() 固化输出）。

masked-core（MDLM/DFM-masked 参数化，吸收态 [MASK]）：
- 训练目标 = 普通 CE（仅 mask 位）；线性掩码率；槽位基数 = 槽位存在头
  的一维预测（§3「槽位 mask 使集合基数成为一维预测」）
- 解码 = 8 步并行 remask + carry-over unmasking

梯度纪律（§3.6.a）：条件特征一律 detach 进流；流参数梯度必须且仅来自
DFM 损失——test_rflow_semantic.py 逐条落实 §3.6.e 三条件冒烟。

组装（确定性，非模型）：替代集 → dummy 替换枚举具体分子 → canonical
SMILES，供 smoke 与回归门消费。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

_repo = Path(__file__).resolve().parents[2]
if str(_repo) not in sys.path:
    sys.path.insert(0, str(_repo))

MASK_ID = 0          # 吸收态（词表 0 位；真实字符 token 从 3 起）
PAD_ID = 1           # 槽内 padding（不计损失）
DEFN_PAD = 2         # 定义文本 padding
VOCAB_OFFSET = 3     # id < 3 为控制符
MAX_SLOTS = 8        # 替代集基数上限（2–5 为主，8 冗余）
MAX_LEN = 24         # 单条替代串 token 长度上限
MAX_DEFN = 64        # 定义文本「SYM = a, b, c」token 上限
D_MODEL = 192
N_TRUNK = 3


def param_budget_report(module: nn.Module) -> dict:
    """DESIGN §3 重算账目的固化输出（禁止转抄手工数字）。分组键取
    参数名前两段（dfm.trunk / dfm.cross / cond_enc / …）。"""
    groups = {}
    for name, p in module.named_parameters():
        parts = name.split('.')[:2]
        key = '.'.join(parts)
        groups[key] = groups.get(key, 0) + p.numel()
    total = sum(groups.values())
    return {'total': total, 'total_M': round(total / 1e6, 3),
            'groups': {k: round(v / 1e6, 3) for k, v in groups.items()}}


class ConditionEncoder(nn.Module):
    """每 R-node 的条件令牌化：五路特征（节点 token / 附着向量 / 字形
    ROI / CTC 转写嵌入 / 定义表文本嵌入）各投影到 d_model，各占一个
    条件 token。定义文本是替代集信息的唯一载体（DESIGN §3「表 cell
    框及 ROI 特征」的文本通道——真实页由表格解析给出，合成页由
    渲染自标注给出）。§3.6.a：输入必须 detach。"""

    def __init__(self, node_dim: int, attach_dim: int, roi_dim: int,
                 ctc_dim: int, defn_vocab: int = 96, defn_dim: int = 32,
                 d_model: int = D_MODEL):
        super().__init__()
        self.node_proj = nn.Linear(node_dim, d_model)
        self.attach_proj = nn.Linear(attach_dim, d_model)
        self.roi_proj = nn.Linear(roi_dim, d_model)
        self.ctc_proj = nn.Linear(ctc_dim, d_model)
        self.defn_embed = nn.Embedding(defn_vocab + VOCAB_OFFSET, defn_dim)
        # 字符级 defn token + 位置嵌入（4 字符分组线性混叠丢字符
        # ——iPr→iP/Br→B 类组边界读出错误；审计探针 6 证实这是 strict 上限
        # 的主限制。位置嵌入解重复片段的跨组寻址歧义）
        self.defn_proj = nn.Linear(defn_dim, d_model)
        self.defn_pos = nn.Parameter(torch.zeros(MAX_DEFN, d_model))
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, node, attach, roi, ctc, defn_ids=None):
        """前四路 (B, N, D)；defn_ids (B, N, MAX_DEFN) 整型 token。
        返回 (B, N, 4 + MAX_DEFN, d_model) 条件 token。"""
        base = torch.stack([
            self.node_proj(node), self.attach_proj(attach),
            self.roi_proj(roi), self.ctc_proj(ctc)], dim=2)
        if defn_ids is None:
            defn_seq = torch.zeros(node.shape[0], node.shape[1], MAX_DEFN,
                                   self.d_model, device=node.device,
                                   dtype=node.dtype)
        else:
            emb = self.defn_embed(defn_ids.detach())      # (B,N,MAX_DEFN,32)
            defn_seq = self.defn_proj(emb) + self.defn_pos
        return self.norm(torch.cat([base, defn_seq], dim=2))

    def defn_pad_mask(self, defn_ids):
        """defn PAD 位（含前 4 个基础 token 恒有效）的
        key_padding 掩码，形状 (B*N, 4+MAX_DEFN)，True=忽略。"""
        b, n = defn_ids.shape[:2]
        valid_defn = defn_ids != PAD_ID                   # (B,N,MAX_DEFN)
        base_valid = torch.ones(b, n, 4, dtype=torch.bool,
                                device=defn_ids.device)
        return ~(torch.cat([base_valid, valid_defn], dim=2)
                 .reshape(b * n, -1))


class CrossConditioner(nn.Module):
    """cross-attention 条件器（DESIGN §3 预算 ≈0.44M/层）：query = 槽位
    token 流，key/value = 条件 token。注意 nn.TransformerEncoderLayer 的
    第二位置参数是 attn_mask 而非 memory——必须显式 MultiheadAttention。"""

    def __init__(self, d_model: int, n_heads: int, ffn: int = 768):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn), nn.GELU(),
                                 nn.Linear(ffn, d_model))
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, c, key_padding=None):
        h = self.norm_q(x)
        attn_out, _ = self.attn(h, self.norm_kv(c), self.norm_kv(c),
                                key_padding_mask=key_padding,
                                need_weights=False)
        x = x + attn_out
        return x + self.ffn(self.norm2(x))


class MaskedCoreDFM(nn.Module):
    """masked-core 离散流：cross-attention 条件器 + 3 层 trunk + 输出头
    + 槽位存在头。"""

    def __init__(self, vocab_size: int, d_model: int = D_MODEL,
                 n_trunk: int = N_TRUNK, n_heads: int = 4,
                 cond_tokens: int = 4 + MAX_DEFN):
        super().__init__()
        self.vocab_size = vocab_size
        self.cond_tokens = cond_tokens
        self.embed = nn.Embedding(vocab_size + VOCAB_OFFSET, d_model)
        self.pos = nn.Parameter(torch.zeros(1, MAX_LEN, d_model))
        # 槽位索引嵌入：目标槽按 sorted(alternatives) 规范序填充——没有槽
        # 身份，模型无法学会「slot k = 定义表第 k 个串」（全 MASK 起点
        # 必须能定位内容），实测 PAD 先验会淹没一切
        self.slot_embed = nn.Embedding(MAX_SLOTS, d_model)
        self.cross = CrossConditioner(d_model, n_heads)
        self.trunk = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=768,
                batch_first=True, norm_first=True) for _ in range(n_trunk)])
        # norm_first 栈无最终归一化：残差流范数逐层自由增长，
        # head 读到未归一化特征——栈末尾显式 LayerNorm
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size + VOCAB_OFFSET)
        self.slot_head = nn.Linear(d_model, 1)   # 集合基数 = 一维预测

    def forward_tokens(self, tokens: torch.Tensor,
                       cond_tokens: torch.Tensor,
                       key_padding: torch.Tensor | None = None):
        """tokens (B,N,K,L)；cond (B,N,4,d_model)。返回
        logits (B,N,K,L,V+3) 与槽位 logit (B,N,K)。"""
        b, n, k, l = tokens.shape
        slot_ids = torch.arange(k, device=tokens.device)
        x = (self.embed(tokens)
             + self.pos[:, :l].reshape(1, 1, 1, l, -1)
             + self.slot_embed(slot_ids).reshape(1, 1, k, 1, -1))
        x = x.reshape(b * n, k * l, -1)
        c = cond_tokens.reshape(b * n, cond_tokens.shape[-2],
                                cond_tokens.shape[-1])
        x = self.cross(x, c, key_padding=key_padding)
        for layer in self.trunk:
            x = layer(x)
        x = self.out_norm(x)
        x = x.reshape(b, n, k, l, -1)
        # 槽位存在 = 槽内 token 特征池化后的一维预测（非 per-token）
        slot_logit = self.slot_head(x.mean(dim=3)).squeeze(-1)   # (b,n,k)
        return self.head(x), slot_logit

    def loss(self, targets: torch.Tensor, slot_exists: torch.Tensor,
             cond_tokens: torch.Tensor, rng: torch.Generator | None = None,
             min_masked: int = 1,
             key_padding: torch.Tensor | None = None) -> dict:
        """masked-core 训练步。targets (B,N,K,L)：真实字符 id（≥3）或
        PAD(1)。线性掩码率：t~U(0,1] 每 (B,N,K)，字符位以概率 t 掩码。
        §3.6.c 完备性：无 mask 位但有真实字符的样本强制掩其首个字符位；
        全样本权重和 ≤ 0 → RuntimeError（零损失=零梯度=静默死亡）。"""
        b, n, k, l = targets.shape
        dev = targets.device
        # 可掩码位 = 一切真实 token（字符 + PAD）：PAD 也必须是预测目标，
        # 否则模型学不会「串终止」，解码会填满整个槽
        is_char = targets >= PAD_ID
        t = torch.rand(b, n, k, 1, generator=rng, device=dev).clamp_min(1e-4)
        mask = is_char & (torch.rand(b, n, k, l, generator=rng,
                                     device=dev) < t)
        flat_mask = mask.reshape(b, n, -1)
        flat_char = is_char.reshape(b, n, -1)
        no_mask = ~flat_mask.any(-1)
        if no_mask.any():
            first_char = flat_char.float().argmax(-1, keepdim=True)
            force = torch.zeros_like(flat_mask, dtype=torch.bool)
            force.scatter_(2, first_char, True)
            new_mask = flat_mask | (force & flat_char)
            mask = torch.where(
                no_mask.reshape(b, n, 1, 1), new_mask.reshape(b, n, k, l),
                mask)
        # t=1 课程：以概率 0.15 整槽完全掩码（解码起点分布，欠拟合会导致
        # 全 PAD 先验淹没内容预测——实测教训）
        # 审计高-1：weights 必须在 full_mask 并集之后计算——旧序下全槽
        # 新增掩码位 77% 样本输入 MASK 但 CE 权重为 0（课程成死代码，
        # single-shot 解码起点从未被直接监督）
        full = torch.rand(b, n, k, generator=rng, device=dev) < 0.15
        full_mask = is_char & full.unsqueeze(-1)
        mask = mask | full_mask
        weights = mask.float()
        if float(weights.sum()) <= 0:
            raise RuntimeError('mask 完备性失败：损失权重和为 0（§3.6.c）')
        noisy = torch.where(mask, torch.full_like(targets, MASK_ID), targets)
        logits, slot_logit = self.forward_tokens(noisy, cond_tokens,
                                                 key_padding=key_padding)
        ce = F.cross_entropy(
            logits.reshape(-1, self.vocab_size + VOCAB_OFFSET).float(),
            targets.reshape(-1), reduction='none').reshape(b, n, k, l)
        loss_core = (ce * weights).sum() / weights.sum()
        loss_slot = F.binary_cross_entropy_with_logits(
            slot_logit.float(), slot_exists.float())
        return {'loss': loss_core + 0.1 * loss_slot,
                'loss_core': loss_core.detach(),
                'loss_slot': loss_slot.detach(),
                'n_masked': int(weights.sum())}

    @torch.no_grad()
    def decode(self, cond_tokens: torch.Tensor,
               steps: int = 1, key_padding: torch.Tensor | None = None):
        """全掩码单发解码。实证对照（训练集 107 符号，2026-11-20）：
        single-shot 83.2% > 8 步 remask 76.6% > 16 步 61.7% > 24 步
        57.0%——模型在 t=1 全掩码条件最强（对应 15% 全槽掩码课程），
        迭代 remask 调度实际劣化预测。slot 头过滤空槽（压 PAD 先验）。"""
        b, n = cond_tokens.shape[:2]
        dev = cond_tokens.device
        tokens = torch.full((b, n, MAX_SLOTS, MAX_LEN), MASK_ID,
                            device=dev, dtype=torch.long)
        logits, slot_logit = self.forward_tokens(tokens, cond_tokens,
                                                 key_padding=key_padding)
        slot_p = torch.sigmoid(slot_logit) > 0.5
        _, ids = logits.max(-1)
        return ids, slot_p


class RFlowSemantic(nn.Module):
    """完整语义头。条件维度按实例化传入；参数账目用
    param_budget_report 输出（DESIGN 2.1–2.2M 为 512 维缓存条件的账目）。"""

    def __init__(self, vocab_size: int, node_dim: int = 256, attach_dim: int = 3,
                 roi_dim: int = 96, ctc_dim: int = 64, d_model: int = D_MODEL):
        super().__init__()
        self.cond_enc = ConditionEncoder(node_dim, attach_dim, roi_dim,
                                         ctc_dim, d_model=d_model)
        self.dfm = MaskedCoreDFM(vocab_size, d_model=d_model)

    def forward(self, node, attach, roi, ctc, targets, slot_exists,
                rng: torch.Generator | None = None, defn_ids=None):
        """node/attach/roi/ctc 必须 detach（§3.6.a——测试强制验证）。"""
        cond = self.cond_enc(node.detach(), attach.detach(), roi.detach(),
                             ctc.detach(), defn_ids)
        key_padding = (self.cond_enc.defn_pad_mask(defn_ids.detach())
                       if defn_ids is not None else None)
        return self.dfm.loss(targets, slot_exists, cond, rng=rng,
                             key_padding=key_padding)

    @torch.no_grad()
    def decode_sets(self, node, attach, roi, ctc, id2char,
                    defn_ids=None):
        """解码每符号替代集：槽位过滤 + PAD/MASK 剥离 + token→字符。"""
        cond = self.cond_enc(node.detach(), attach.detach(), roi.detach(),
                             ctc.detach(), defn_ids)
        key_padding = (self.cond_enc.defn_pad_mask(defn_ids.detach())
                       if defn_ids is not None else None)
        tokens, slot_p = self.dfm.decode(cond, key_padding=key_padding)
        b, n = tokens.shape[:2]
        out = []
        for bi in range(b):
            per_node = []
            for ni in range(n):
                alts: set[str] = set()
                for ki in range(MAX_SLOTS):
                    if not bool(slot_p[bi, ni, ki]):
                        continue
                    ids = tokens[bi, ni, ki].tolist()
                    chars = [id2char.get(i, '') for i in ids if i >= VOCAB_OFFSET]
                    if chars:
                        alts.add(''.join(chars))
                per_node.append(alts)
            out.append(per_node)
        return out


# ---------- 组装：替代集 → 具体分子枚举（确定性，非模型） ----------

def substitute_dummy(scaffold, dummy_idx: int, frag, attach_atom: int = 0):
    """RWMol 替换：dummy 位换入 frag（attachment 原子 = frag 索引
    attach_atom），继承 dummy 的键与另一端连接。"""
    from rdkit import Chem
    rw = Chem.RWMol(scaffold)
    dummy = rw.GetAtomWithIdx(dummy_idx)
    neighbors = [n.GetIdx() for n in dummy.GetNeighbors()]
    bt = (dummy.GetBonds()[0].GetBondType()
          if dummy.GetDegree() else Chem.BondType.SINGLE)
    rw.RemoveAtom(dummy_idx)
    n_off = rw.GetNumAtoms()   # 移除后取：frag 首原子索引 = n_off
    for a in frag.GetAtoms():
        rw.AddAtom(Chem.Atom(a))
    for b in frag.GetBonds():
        rw.AddBond(b.GetBeginAtomIdx() + n_off, b.GetEndAtomIdx() + n_off,
                   b.GetBondType())
    root = attach_atom + n_off
    for other in neighbors:
        if other > dummy_idx:
            other -= 1
        rw.AddBond(other, root, bt)
    return rw


def enumerate_molecules(scaffold, symbol: str, alternatives, label_map,
                        frag_lib: dict[str, tuple]):
    """确定性枚举：symbol 的每个替代串，把该 symbol 的全部 dummy 位同步
    替换为对应基团（多位点同符号同替换），返回 [(canonical_smiles, alt)]。
    frag_lib: alt → (frag_mol, attach_idx)；不在库中的替代跳过。"""
    from rdkit import Chem
    results = []
    dummies = [a.GetIdx() for a in scaffold.GetAtoms()
               if a.GetAtomicNum() == 0
               and label_map.get(a.GetIdx()) == symbol]
    if not dummies:
        return results
    for alt in sorted(alternatives):
        if alt not in frag_lib:
            continue
        frag, attach = frag_lib[alt]
        rw = Chem.RWMol(scaffold)
        for di in sorted(dummies, reverse=True):   # 高索引先换避免位移
            rw = substitute_dummy(rw, di, frag, attach)
        mol = rw.GetMol()
        try:
            Chem.SanitizeMol(mol)
            results.append((Chem.MolToSmiles(mol), alt))
        except Exception:
            continue
    return results
