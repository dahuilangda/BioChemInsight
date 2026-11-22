"""AR semantic head: d_model=192 x 3-layer causal self-attention +
conditioner / frozen-feature cache / vocabulary / length caps fully
shared with the DFM, budget aligned group by group (~2.1-2.2M). Input
sequence = per-symbol alternative sets concatenated in ascending dummy k
order (table reading order); greedy decoding.

Sequence format (AR vocabulary: 0=PAD, 1=BOS, 2=COMMA, 3=END, 4+=chars):
  BOS [alt alt COMMA alt ...] END [alt COMMA ...] END ...
Each symbol's alternative set ends with END; decoded output is split on
END -> per-symbol alternative sets (evaluated on the same terms as the
DFM).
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
                            CrossConditioner)

AR_PAD = 0
AR_BOS = 1
AR_COMMA = 2
AR_END = 3
AR_FIRST_CHAR = 4     # 4+i = the i-th char of the target vocabulary
MAX_AR = 512


def ar_build_vocab(tgt_stoi: dict[str, int]) -> (dict[str, int], dict[int, str]):
    """Target char vocabulary -> AR vocabulary (aligned at 4+i; 0..3 are
    control tokens)."""
    chars = sorted(tgt_stoi)
    stoi = {c: AR_FIRST_CHAR + i for i, c in enumerate(chars)}
    itos = {AR_FIRST_CHAR + i: c for i, c in enumerate(chars)}
    return stoi, itos


def ar_build_sequence(alternatives_per_symbol: list[list[str]],
                      stoi: dict[str, int], max_len: int = MAX_AR):
    """Per-symbol sorted alternative lists -> teacher-forced sequence
    (seq (1,L)). Explicit AR_PAD terminator at the end."""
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
    """Split symbols on END; split alternatives on COMMA. Empty segments
    are skipped."""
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
    """Same-budget AR semantic head (3 causal layers, budget aligned with
    the DFM group by group). Conditions are injected into the token
    stream before the trunk via CrossConditioner (same structure as the
    DFM)."""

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
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, ar_vocab)

    def forward_tokens(self, tokens: torch.Tensor, cond_tokens: torch.Tensor,
                       key_padding=None):
        if cond_tokens.dim() == 4:
            # ConditionEncoder output (B, N, 4+MAX_DEFN, d): the single
            # AR stream covers all symbols in a record -> flatten the
            # node dimension into the condition sequence (defn order =
            # symbol order)
            n_nodes = cond_tokens.shape[1]
            cond_tokens = cond_tokens.reshape(
                tokens.shape[0], -1, cond_tokens.shape[-1])
        else:
            n_nodes = None
        cond_pad = None
        if key_padding is not None and n_nodes is not None:
            cond_pad = key_padding.reshape(tokens.shape[0], -1)
        x = self.embed(tokens) + self.pos[:, :tokens.shape[1]]
        x = self.cross(x, cond_tokens, key_padding=cond_pad)
        # For causal layers, src_key_padding_mask refers to
        # target-sequence padding, which differs from the condition mask
        # and must not be reused
        causal = torch.triu(torch.ones(tokens.shape[1], tokens.shape[1],
                                       dtype=torch.bool,
                                       device=tokens.device), diagonal=1)
        for layer in self.layers:
            # Dense sequence (BOS..PAD terminator all supervised) has no
            # target padding -- always None
            x = layer(x, src_mask=causal, src_key_padding_mask=None)
        return self.head(self.out_norm(x))

    def loss(self, seq: torch.Tensor, cond_tokens: torch.Tensor,
             key_padding=None):
        """Teacher-forced CE. seq (B, L) contains the BOS prefix and an
        explicit AR_PAD terminator; the terminator itself is a training
        target: the dense sequence has no padding positions, so no PAD
        masking is applied."""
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
        """Single-sample greedy decoding: PAD termination / MAX_SLOTS
        segment cap / length cap. Does not read the gold symbol count."""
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
