"""AR pointer/copy 语义头：对 defn token 直接指向拷贝（架构级下一步）。

机制（pointer-generator）：解码每步分布 = λ·P_vocab + (1−λ)·P_copy。
P_copy = 加性注意力（解码位 query，全部符号的 defn 字符位 key）散射到
「defn 字符 id → AR 目标 id」映射的目标词表上——定义表里写了什么就
直接抄什么，自由生成由混合权重 λ 控制。defn 条件为字符级可寻址
（分组池化会塌缩顺序，无法寻址）。

词表约定与 AR 序列一致（0=PAD 1=BOS 2=COMMA 3=END 4+=字符）。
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

from ar_semantic import (AR_BOS, AR_END, AR_FIRST_CHAR, AR_PAD, MAX_AR,
                         ar_parse)
from rflow_semantic import D_MODEL, MAX_DEFN


class ArCharConditioner(nn.Module):
    """AR 专用条件编码：4 路基础 token + MAX_DEFN 个字符级 defn token
    （保序、可寻址——copy 注意力的键值对）。"""

    def __init__(self, node_dim: int, attach_dim: int, roi_dim: int,
                 ctc_dim: int, defn_vocab: int, defn_dim: int = 32,
                 d_model: int = D_MODEL):
        super().__init__()
        self.node_proj = nn.Linear(node_dim, d_model)
        self.attach_proj = nn.Linear(attach_dim, d_model)
        self.roi_proj = nn.Linear(roi_dim, d_model)
        self.ctc_proj = nn.Linear(ctc_dim, d_model)
        self.defn_embed = nn.Embedding(defn_vocab + 3, defn_dim)
        self.defn_proj = nn.Linear(defn_dim, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, node, attach, roi, ctc, defn_ids):
        """defn_ids (B, N, MAX_DEFN)。返回 (B, N, 4+MAX_DEFN, d_model)。"""
        base = torch.stack([
            self.node_proj(node), self.attach_proj(attach),
            self.roi_proj(roi), self.ctc_proj(ctc)], dim=2)
        defn_seq = self.defn_proj(self.defn_embed(defn_ids.detach()))
        return self.norm(torch.cat([base, defn_seq], dim=2))


class ArcPointer(nn.Module):
    """pointer/copy AR 语义头。copy_map: (defn_vocab+3,) LongTensor——
    defn id → AR 目标 id（不可拷字符 = AR_PAD）。"""

    def __init__(self, ar_vocab: int, defn_vocab: int, copy_map: torch.Tensor,
                 node_dim: int = 256, attach_dim: int = 3, roi_dim: int = 96,
                 ctc_dim: int = 64, defn_dim: int = 32,
                 d_model: int = D_MODEL, n_layers: int = 3, n_heads: int = 4):
        super().__init__()
        self.ar_vocab = ar_vocab
        self.cond_enc = ArCharConditioner(node_dim, attach_dim, roi_dim,
                                          ctc_dim, defn_vocab, defn_dim,
                                          d_model)
        self.n_cond = 4 + MAX_DEFN
        self.embed = nn.Embedding(ar_vocab, d_model)
        self.pos = nn.Parameter(torch.zeros(1, MAX_AR, d_model))
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=768,
                batch_first=True, norm_first=True) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, ar_vocab)
        # copy 加性注意力
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.v = nn.Parameter(torch.randn(d_model) * 0.1)
        self.gate = nn.Linear(d_model, 1)
        self.register_buffer('copy_map', copy_map, persistent=False)
        self.register_buffer('copyable', (copy_map >= AR_FIRST_CHAR),
                             persistent=False)

    def _cond_flat(self, cond_tokens, defn_ids):
        """(B,N,n_cond,d) + (B,N,MAX_DEFN) → (扁平 token, defn 字符段,
        defn id 平铺)。defn 字符段 = 每符号条件 token 的后 MAX_DEFN 位。"""
        b, n = cond_tokens.shape[:2]
        flat = cond_tokens.reshape(b, -1, cond_tokens.shape[-1])
        defn = cond_tokens[:, :, 4:, :].reshape(b, -1,
                                                cond_tokens.shape[-1])
        defn_ids_flat = defn_ids.reshape(b, -1)
        return flat, defn, defn_ids_flat

    def _states(self, tokens, cond_flat):
        x = self.embed(tokens) + self.pos[:, :tokens.shape[1]]
        causal = torch.triu(torch.ones(tokens.shape[1], tokens.shape[1],
                                       dtype=torch.bool,
                                       device=tokens.device), diagonal=1)
        for layer in self.layers:
            x = layer(x, src_mask=causal)
        return x

    def _mix_probs(self, h, defn_flat, defn_ids_flat):
        """h (B,L,d)；defn_flat (B,ND,d)；defn_ids_flat (B,ND)。
        返回 (B,L,V) 混合概率。"""
        q = self.W_q(h)                                   # (B,L,d)
        k = self.W_k(torch.tanh(defn_flat))               # (B,ND,d)
        e = torch.tanh(q.unsqueeze(2) + k.unsqueeze(1)) @ self.v
        alpha = F.softmax(e, dim=-1)                      # (B,L,ND)：对 defn 位 softmax
        mapped = self.copy_map[defn_ids_flat]             # (B,ND)
        # 可拷掩码沿 defn 维取、L 维广播（copyable 索引 defn id 本身）
        alpha = alpha * self.copyable[defn_ids_flat].float().unsqueeze(1)
        alpha = alpha / alpha.sum(-1, keepdim=True).clamp_min(1e-8)
        copy_p = torch.zeros(h.shape[0], h.shape[1], self.ar_vocab,
                             device=h.device, dtype=h.dtype)
        copy_p.scatter_add_(2, mapped.unsqueeze(1).expand(-1, h.shape[1], -1),
                            alpha)
        lam = torch.sigmoid(self.gate(h))                 # (B,L,1)
        gen = F.softmax(self.head(h), dim=-1)
        return lam * gen + (1 - lam) * copy_p

    def loss(self, seq, cond_tokens, defn_ids):
        """混合分布 NLL（教师强制）。seq (B,L) 含 BOS；
        cond_tokens (B,N,n_cond,d)；defn_ids (B,N,D)。"""
        cond_flat, defn_flat, defn_ids_flat = self._cond_flat(cond_tokens,
                                                              defn_ids)
        h = self._states(seq[:, :-1], cond_flat)
        probs = self._mix_probs(h, defn_flat, defn_ids_flat)
        tgt = seq[:, 1:]
        nll = -torch.log(probs.gather(2, tgt.unsqueeze(-1))
                         .squeeze(-1).clamp_min(1e-10))
        pad = tgt == AR_PAD
        return nll.masked_fill(pad, 0.).sum() / (~pad).sum().clamp_min(1)

    @torch.no_grad()
    def greedy(self, cond_tokens, defn_ids, itos: dict[int, str],
               n_symbols: int, max_len: int = MAX_AR):
        cond_flat, defn_flat, defn_ids_flat = self._cond_flat(cond_tokens,
                                                              defn_ids)
        tokens = torch.full((1, 1), AR_BOS, dtype=torch.long,
                            device=cond_tokens.device)
        ids_out: list[int] = []
        ends = 0
        for _ in range(max_len - 1):
            h = self._states(tokens, cond_flat)
            probs = self._mix_probs(h, defn_flat, defn_ids_flat)
            nxt = int(probs[0, -1].argmax())
            ids_out.append(nxt)
            tokens = torch.cat(
                [tokens, torch.tensor([[nxt]], device=tokens.device)], dim=1)
            if nxt == AR_END:
                ends += 1
                if ends >= n_symbols:
                    break
            if nxt == AR_PAD:
                break
        return ar_parse(ids_out, itos)
