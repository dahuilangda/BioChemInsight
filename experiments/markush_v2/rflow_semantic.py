"""Semantic head (masked-core discrete flow matching).

Task: each R-node symbol -> a set of alternative values (set-valued,
unordered, mostly 2-5 short strings).
Condition = frozen-perception detached features (node token, attachment
vector, glyph ROI features, CTC transcription embedding).
trunk = d_model 192 x 3 layers + 1 cross-attention conditioner layer
+ embedding/output heads (the parameter budget varies with the condition
dimensions at instantiation; param_budget_report() emits the
authoritative accounting).

masked-core (MDLM/DFM-masked parameterization, absorbing state [MASK]):
- training objective = plain CE (masked positions only); linear mask
  rate; slot cardinality = 1-D prediction from the slot-existence head
- decoding = 8-step parallel remask + carry-over unmasking

Gradient discipline: condition features always enter the flow detached;
flow parameters must receive gradients from the DFM loss and nothing else
-- test_rflow_semantic.py covers all three conditions as smoke tests.

Assembly (deterministic, non-model): alternatives -> dummy substitution
enumerates concrete molecules -> canonical SMILES, consumed by smoke
tests and regression evaluation.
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

MASK_ID = 0          # absorbing state (vocabulary slot 0; real char tokens start at 3)
PAD_ID = 1           # in-slot padding (excluded from loss)
DEFN_PAD = 2         # definition-text padding
VOCAB_OFFSET = 3     # ids < 3 are control tokens
MAX_SLOTS = 8        # alternatives cardinality cap (mostly 2-5; 8 is headroom)
MAX_LEN = 24         # token length cap per alternative string
MAX_DEFN = 64        # token cap for definition text "SYM = a, b, c"
D_MODEL = 192
N_TRUNK = 3


def param_budget_report(module: nn.Module) -> dict:
    """Authoritative parameter accounting (never copy manual numbers).
    Group keys are the first two segments of each parameter name
    (dfm.trunk / dfm.cross / cond_enc / ...)."""
    groups = {}
    for name, p in module.named_parameters():
        parts = name.split('.')[:2]
        key = '.'.join(parts)
        groups[key] = groups.get(key, 0) + p.numel()
    total = sum(groups.values())
    return {'total': total, 'total_M': round(total / 1e6, 3),
            'groups': {k: round(v / 1e6, 3) for k, v in groups.items()}}


class ConditionEncoder(nn.Module):
    """Per-R-node condition tokenization: five feature streams (node
    token / attachment vector / glyph ROI / CTC transcription embedding /
    definition-text embedding) are each projected to d_model, each
    occupying one condition token. The definition text is the sole
    carrier of alternatives information (real pages provide it via table
    parsing; synthetic pages via renderer self-annotation). Inputs must
    be detached."""

    def __init__(self, node_dim: int, attach_dim: int, roi_dim: int,
                 ctc_dim: int, defn_vocab: int = 96, defn_dim: int = 32,
                 d_model: int = D_MODEL):
        super().__init__()
        self.node_proj = nn.Linear(node_dim, d_model)
        self.attach_proj = nn.Linear(attach_dim, d_model)
        self.roi_proj = nn.Linear(roi_dim, d_model)
        self.ctc_proj = nn.Linear(ctc_dim, d_model)
        self.defn_embed = nn.Embedding(defn_vocab + VOCAB_OFFSET, defn_dim)
        # Char-level defn tokens + positional embedding: grouped linear
        # mixing of characters drops chars (group-boundary readout errors
        # such as iPr->iP / Br->B); positional embeddings resolve the
        # cross-group addressing ambiguity of repeated segments
        self.defn_proj = nn.Linear(defn_dim, d_model)
        self.defn_pos = nn.Parameter(torch.zeros(MAX_DEFN, d_model))
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

    def forward(self, node, attach, roi, ctc, defn_ids=None):
        """First four streams are (B, N, D); defn_ids are
        (B, N, MAX_DEFN) integer tokens. Returns (B, N, 4 + MAX_DEFN,
        d_model) condition tokens."""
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
        """key_padding mask for defn PAD positions (the first 4 base
        tokens are always valid), shape (B*N, 4+MAX_DEFN);
        True = ignore."""
        b, n = defn_ids.shape[:2]
        valid_defn = defn_ids != PAD_ID                   # (B,N,MAX_DEFN)
        base_valid = torch.ones(b, n, 4, dtype=torch.bool,
                                device=defn_ids.device)
        return ~(torch.cat([base_valid, valid_defn], dim=2)
                 .reshape(b * n, -1))


class CrossConditioner(nn.Module):
    """cross-attention conditioner (budget ~0.44M/layer): query = slot
    token stream, key/value = condition tokens. Note that the second
    positional argument of nn.TransformerEncoderLayer is attn_mask, not
    memory -- an explicit MultiheadAttention is required."""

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
    """masked-core discrete flow: cross-attention conditioner + 3-layer
    trunk + output head + slot-existence head."""

    def __init__(self, vocab_size: int, d_model: int = D_MODEL,
                 n_trunk: int = N_TRUNK, n_heads: int = 4,
                 cond_tokens: int = 4 + MAX_DEFN):
        super().__init__()
        self.vocab_size = vocab_size
        self.cond_tokens = cond_tokens
        self.embed = nn.Embedding(vocab_size + VOCAB_OFFSET, d_model)
        self.pos = nn.Parameter(torch.zeros(1, MAX_LEN, d_model))
        # Slot-index embedding: target slots are filled in the canonical
        # sorted(alternatives) order -- without slot identity the model
        # cannot learn "slot k = the k-th string of the definition" (the
        # all-MASK start must be able to locate content); empirically the
        # PAD prior floods everything otherwise
        self.slot_embed = nn.Embedding(MAX_SLOTS, d_model)
        self.cross = CrossConditioner(d_model, n_heads)
        self.trunk = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=768,
                batch_first=True, norm_first=True) for _ in range(n_trunk)])
        # A norm_first stack has no final normalization: the residual
        # stream norm grows freely layer by layer and the head sees
        # unnormalized features -- add an explicit LayerNorm at the end
        # of the stack
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size + VOCAB_OFFSET)
        self.slot_head = nn.Linear(d_model, 1)   # set cardinality = 1-D prediction

    def forward_tokens(self, tokens: torch.Tensor,
                       cond_tokens: torch.Tensor,
                       key_padding: torch.Tensor | None = None):
        """tokens (B,N,K,L); cond (B,N,4,d_model). Returns logits
        (B,N,K,L,V+3) and slot logits (B,N,K)."""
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
        # slot existence = 1-D prediction over pooled in-slot token
        # features (not per-token)
        slot_logit = self.slot_head(x.mean(dim=3)).squeeze(-1)   # (b,n,k)
        return self.head(x), slot_logit

    def loss(self, targets: torch.Tensor, slot_exists: torch.Tensor,
             cond_tokens: torch.Tensor, rng: torch.Generator | None = None,
             min_masked: int = 1,
             key_padding: torch.Tensor | None = None) -> dict:
        """masked-core training step. targets (B,N,K,L): real char ids
        (>=3) or PAD(1). Linear mask rate: t ~ U(0,1] per (B,N,K); char
        positions are masked with probability t. Completeness: samples
        with no masked position but at least one real char get their
        first char position force-masked; if the total weight over all
        samples is <= 0 -> RuntimeError (zero loss = zero gradient)."""
        b, n, k, l = targets.shape
        dev = targets.device
        # Maskable positions = all real tokens (chars + PAD): PAD must
        # also be a prediction target, otherwise the model never learns
        # string termination and decoding fills entire slots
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
        # t=1 curriculum: fully mask entire slots with probability 0.15
        # (aligns with the single-shot decoding start distribution)
        # weights computed after the full_mask union: newly masked
        # positions are supervision targets too
        full = torch.rand(b, n, k, generator=rng, device=dev) < 0.15
        full_mask = is_char & full.unsqueeze(-1)
        mask = mask | full_mask
        weights = mask.float()
        if float(weights.sum()) <= 0:
            raise RuntimeError('mask completeness failure: loss weight sum is 0')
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
        """Fully-masked single-shot decoding. On 107 training-set symbols:
        single-shot 83.2% > 8-step remask 76.6% > 16-step 61.7% > 24-step
        57.0% -- the model is strongest under the t=1 all-mask condition
        (matching the 15% full-slot-mask curriculum); iterative remask
        schedules degrade predictions. The slot head filters empty slots
        (suppressing the PAD prior)."""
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
    """Full semantic head. Condition dimensions are passed at
    instantiation; parameter accounting via param_budget_report
    (2.1-2.2M corresponds to the 512-d cached-condition accounting)."""

    def __init__(self, vocab_size: int, node_dim: int = 256, attach_dim: int = 3,
                 roi_dim: int = 96, ctc_dim: int = 64, d_model: int = D_MODEL):
        super().__init__()
        self.cond_enc = ConditionEncoder(node_dim, attach_dim, roi_dim,
                                         ctc_dim, d_model=d_model)
        self.dfm = MaskedCoreDFM(vocab_size, d_model=d_model)

    def forward(self, node, attach, roi, ctc, targets, slot_exists,
                rng: torch.Generator | None = None, defn_ids=None):
        """node/attach/roi/ctc must be detached (enforced by tests)."""
        cond = self.cond_enc(node.detach(), attach.detach(), roi.detach(),
                             ctc.detach(), defn_ids)
        key_padding = (self.cond_enc.defn_pad_mask(defn_ids.detach())
                       if defn_ids is not None else None)
        return self.dfm.loss(targets, slot_exists, cond, rng=rng,
                             key_padding=key_padding)

    @torch.no_grad()
    def decode_sets(self, node, attach, roi, ctc, id2char,
                    defn_ids=None):
        """Decode per-symbol alternative sets: slot filtering + PAD/MASK
        stripping + token-to-char mapping."""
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


# ---------- Assembly: alternatives -> concrete molecule enumeration (deterministic, non-model) ----------

def substitute_dummy(scaffold, dummy_idx: int, frag, attach_atom: int = 0):
    """RWMol substitution: replace the dummy position with frag
    (attachment atom = frag index attach_atom), inheriting the dummy's
    bond type and its connection to the other end."""
    from rdkit import Chem
    rw = Chem.RWMol(scaffold)
    dummy = rw.GetAtomWithIdx(dummy_idx)
    neighbors = [n.GetIdx() for n in dummy.GetNeighbors()]
    bt = (dummy.GetBonds()[0].GetBondType()
          if dummy.GetDegree() else Chem.BondType.SINGLE)
    rw.RemoveAtom(dummy_idx)
    n_off = rw.GetNumAtoms()   # taken after removal: first frag atom index = n_off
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
    """Deterministic enumeration: for each alternative string of symbol,
    replace all dummy positions of that symbol simultaneously with the
    corresponding group (same replacement at every site of the same
    symbol); returns [(canonical_smiles, alt)].
    frag_lib: alt -> (frag_mol, attach_idx); alternatives not in the
    library are skipped."""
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
        for di in sorted(dummies, reverse=True):   # replace high indices first to avoid shifting
            rw = substitute_dummy(rw, di, frag, attach)
        mol = rw.GetMol()
        try:
            Chem.SanitizeMol(mol)
            results.append((Chem.MolToSmiles(mol), alt))
        except Exception:
            continue
    return results
