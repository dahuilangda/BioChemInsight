"""AR 语义头（DESIGN §4/§6）：d_model=192 × 3 层 causal self-attention +
与 DFM 完全共享的条件器/冻结特征缓存/词表/长度上限，预算逐组对齐
（≈2.1–2.2M）。输入序 = dummy k 升序各符号替代集拼接（表格阅读顺序），
贪心解码。

序列格式（AR 词表：0=PAD, 1=BOS, 2=COMMA, 3=END, 4+=字符）：
  BOS [alt alt COMMA alt …] END [alt COMMA …] END …
每符号的替代集以 END 结尾；解码产出按 END 切分 → 每符号替代集合
（与 DFM 同口径评测）。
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

from rflow_semantic import (D_MODEL, MAX_DEFN, MAX_SLOTS, ConditionEncoder,
                            CrossConditioner, param_budget_report)

AR_PAD = 0
AR_BOS = 1
AR_COMMA = 2
AR_END = 3
AR_FIRST_CHAR = 4     # 4+i = 目标词表第 i 个字符
MAX_AR = 512


def ar_build_vocab(tgt_stoi: dict[str, int]) -> (dict[str, int], dict[int, str]):
    """目标字符词表 → AR 词表（4+i 对齐；0..3 为控制符）。"""
    chars = sorted(tgt_stoi)
    stoi = {c: AR_FIRST_CHAR + i for i, c in enumerate(chars)}
    itos = {AR_FIRST_CHAR + i: c for i, c in enumerate(chars)}
    return stoi, itos


def ar_build_sequence(alternatives_per_symbol: list[list[str]],
                      stoi: dict[str, int], max_len: int = MAX_AR):
    """每符号替代串列表（已 sorted）→ (seq (1,L), ) 教师强制序列。
    末尾显式 AR_PAD 终止符。"""
    ids = [AR_BOS]
    for alts in alternatives_per_symbol:
        first = True
        for alt in alts:
            if not first:
                ids.append(AR_COMMA)
            first = False
            for ch in alt:
                ids.append(stoi[ch])
        ids.append(AR_END)
    ids = ids[:max_len - 2]
    ids.append(AR_PAD)
    return torch.tensor([ids], dtype=torch.long)


def ar_parse(ids: list[int], itos: dict[int, str]) -> list[set[str]]:
    """END 切分符号；COMMA 切分替代串。空段跳过。"""
    parsed: list[set[str]] = []
    buf = ''
    for i in ids:
        if i == AR_END:
            alts = [s for s in buf.split(',') if s]
            if alts:
                parsed.append(set(alts))
            buf = ''
        elif i == AR_COMMA:
            buf += ','
        elif i >= AR_FIRST_CHAR:
            buf += itos.get(i, '')
    if buf:
        alts = [s for s in buf.split(',') if s]
        if alts:
            parsed.append(set(alts))
    return parsed


class ArcSemantic(nn.Module):
    """同预算 AR 语义头（DESIGN §4：3 层 causal，预算与 flow 逐组对齐）。
    审计 H1 修复：条件通路此前是死连接（forward_tokens 接受 cond_tokens
    却不使用，cond_enc 训练位移精确为 0，模型退化为无条件 LM）——现以
    CrossConditioner 在 trunk 前把条件注入 token 流（与健康的 DFM 同构）。"""

    def __init__(self, ar_vocab: int, node_dim: int = 256, attach_dim: int = 3,
                 roi_dim: int = 96, ctc_dim: int = 64, defn_vocab: int = 96,
                 defn_dim: int = 32,
                 d_model: int = D_MODEL, n_layers: int = 3, n_heads: int = 4):
        super().__init__()
        self.cond_enc = ConditionEncoder(node_dim, attach_dim, roi_dim,
                                         ctc_dim, defn_vocab=defn_vocab,
                                         defn_dim=defn_dim, d_model=d_model)
        self.n_cond = 4 + MAX_DEFN
        self.cross = CrossConditioner(d_model, n_heads)
        self.embed = nn.Embedding(ar_vocab, d_model)
        self.pos = nn.Parameter(torch.zeros(1, MAX_AR, d_model))
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=768,
                batch_first=True, norm_first=True) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)   # 审计 M4
        self.head = nn.Linear(d_model, ar_vocab)

    def forward_tokens(self, tokens: torch.Tensor, cond_tokens: torch.Tensor,
                       key_padding=None):
        if cond_tokens.dim() == 4:
            # ConditionEncoder 输出 (B, N, 4+MAX_DEFN, d)：AR 单流覆盖记录
            # 内全部符号 → 节点维摊平进条件序列（defn 顺序 = 符号顺序）
            n_nodes = cond_tokens.shape[1]
            cond_tokens = cond_tokens.reshape(
                tokens.shape[0], -1, cond_tokens.shape[-1])
        else:
            n_nodes = None
        cond_pad = None
        if key_padding is not None and n_nodes is not None:
            cond_pad = key_padding.reshape(tokens.shape[0], -1)
        x = self.embed(tokens) + self.pos[:, :tokens.shape[1]]
        x = self.cross(x, cond_tokens, key_padding=cond_pad)  # H1 修复
        # 注意：causal 层的 src_key_padding_mask 语义不同（目标序列填充），
        # 不得复用条件掩码变量——遮蔽 bug 已修正（审计后自查）
        causal = torch.triu(torch.ones(tokens.shape[1], tokens.shape[1],
                                       dtype=torch.bool,
                                       device=tokens.device), diagonal=1)
        for layer in self.layers:
            # 密集序列（BOS..PAD 终止符均在监督内）无目标填充——恒 None
            x = layer(x, src_mask=causal, src_key_padding_mask=None)
        return self.head(self.out_norm(x))

    def loss(self, seq: torch.Tensor, cond_tokens: torch.Tensor,
             key_padding=None):
        """教师强制 CE。seq (B, L) 含 BOS 前缀与显式 AR_PAD 终止符（审计
        H3 修复：此前解码停止条件直接读金标符号数——训练末尾无终止符，
        模型学不会停；现 PAD 终止符本身是训练目标，稠密序列无填充位，
        不做 PAD 掩码）。"""
        logits = self.forward_tokens(seq[:, :-1], cond_tokens,
                                     key_padding=key_padding)
        tgt = seq[:, 1:]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                             tgt.reshape(-1), reduction='none')
        ce = ce.reshape(tgt.shape)
        return ce.sum() / tgt.numel()

    @torch.no_grad()
    def greedy(self, cond_tokens: torch.Tensor, itos: dict[int, str],
               max_symbols: int = MAX_SLOTS,
               max_len: int = MAX_AR, key_padding=None) -> list[set[str]]:
        """单样本贪心解码：PAD 终止 / MAX_SLOTS 段上限 / 长度上限。
        不读金标符号数。"""
        tokens = torch.full((1, 1), AR_BOS, dtype=torch.long,
                            device=cond_tokens.device)
        ids_out: list[int] = []
        ends = 0
        for _ in range(max_len - 1):
            logits = self.forward_tokens(tokens, cond_tokens,
                                         key_padding=key_padding)
            nxt = int(logits[:, -1].argmax(-1))
            if nxt == AR_PAD:
                break
            ids_out.append(nxt)
            tokens = torch.cat(
                [tokens, torch.tensor([[nxt]], device=tokens.device)], dim=1)
            if nxt == AR_END:
                ends += 1
                if ends >= max_symbols:
                    break
        return ar_parse(ids_out, itos)


def param_report(module: nn.Module) -> dict:
    return param_budget_report(module)
