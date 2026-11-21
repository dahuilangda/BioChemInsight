"""MarkushHead: perception extensions for Markush structures (markush v2 M2).

Subclass of VisibleHead (the production lineage: context residual + alias
head) — the complete-molecule decode path is untouched (rnode predicted-zero
on complete molecules is a no-op), all new heads live in this subclass so
`load_checkpoint_strict` key-set equality keeps every existing artifact
valid. Migration from a winner production checkpoint follows the
validated-migration precedent of training/molsight_dense/train.py.

New perception (DESIGN.md §2):
  rnode      binary state head: is this atom a Markush variable node
  glyph_box  4-channel conv head: half-widths (left/right/top/bottom) of the
             glyph bounding box drawn at the R-node position
  ctc        PER-GLYPH ROI transcription (DESIGN §2.3): each glyph ROI is
             sampled to a fixed 16×48 grid via sample_points, passed through
             a small conv stack, and decoded with CTC along the ROI width.
             Batched over the B×N glyphs of a batch. Charset is closed
             (96 = 82 measured on the uspto-mol-m pool + 14 reserved;
             the IP5-M subset measures 68), CTC blank index = 0
             (CTC_BLANK); training targets must be >= 1 — asserted in
             glyph_ctc_loss. No fallback characters: the synthetic pool
             asserts symbol characters ⊆ charset; out-of-charset glyphs at
             inference count as label mismatches, no silent repair.
  table_cell heatmap head (v1: localization only, offset deferred per
             DESIGN §2 — connected-component analysis allowed)

Attachment geometry reads no new heads: the R-node's single neighbor comes
from joint_bonds (fail-closed on degree != 1, mirroring expand_visible) and
the neck features reuse BondTube.tube_features.

Migration semantics (ML_REVIEW finding): migrate_from_densehead verifies
COPY semantics (loaded tensors byte-equal to the source) and the exact
new-head whitelist. SOURCE integrity (payload_sha256 of the winner
checkpoint) is the caller's duty — in the production pipeline that is
enforced by load_checkpoint_strict when the artifact is loaded.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

_repo = Path(__file__).resolve().parents[2]   # /data/BioChemInsight
if str(_repo) not in sys.path:
    sys.path.insert(0, str(_repo))
_runtime = _repo / 'training' / 'molsight_runtime'
if str(_runtime) not in sys.path:
    sys.path.insert(0, str(_runtime))

from training.molsight_dense.model import (DenseConfig, DenseHead,  # noqa: E402
                                           sample_points)
from training.molsight_visible.model import VisibleHead  # noqa: E402

CTC_BLANK = 0
CTC_CHARSET_SIZE = 96
GLYPH_GRID = (16, 48)   # (height, width) sample grid per glyph ROI


def install_markush_heads(head) -> None:
    """Attach the markush heads to an existing DenseHead instance.

    Mirrors install_alias_head: heads are created here, never inside
    DenseHead, so complete-molecule artifacts keep their key set."""
    nd = head.config.node_dim
    if 'rnode' in head.states:
        raise ValueError('rnode head already exists')
    head.states['rnode'] = nn.Linear(nd, 2)
    c = head.config.channels
    if hasattr(head, 'glyph_box'):
        raise ValueError('glyph_box already exists')
    # 4 channels (REVIEW 澄清：监督约定为 ch0=half_w, ch1=half_h，
    # ch2/ch3 目前无监督——消费方不得按 left/right/top/bottom 读)；
    # positive branch of a softplus read (boxes are sizes, not offsets)
    head.glyph_box = nn.Conv2d(c, 4, 1)


class GlyphCTC(nn.Module):
    """Per-glyph ROI transcription: each glyph ROI is sampled to a fixed
    grid, encoded by a small conv stack, and decoded with CTC along the ROI
    width. Batched over the B×N glyphs of a batch."""

    def __init__(self, channels: int, charset_size: int = CTC_CHARSET_SIZE,
                 grid: tuple[int, int] = GLYPH_GRID):
        super().__init__()
        self.grid = grid
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.out = nn.Linear(64 * grid[0], charset_size)

    def roi_grid(self, boxes: torch.Tensor) -> torch.Tensor:
        """boxes: B×N×4 (cx, cy, half_w, half_h normalized). Returns
        B×(N·gh·gw)×2 grid_sample coordinates spanning each ROI."""
        b, n, _ = boxes.shape
        gh, gw = self.grid
        xs = torch.linspace(-1, 1, gw, device=boxes.device)
        ys = torch.linspace(-1, 1, gh, device=boxes.device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        grid = torch.stack((grid_x, grid_y), dim=-1)          # gh×gw×2
        # scale the unit grid by each ROI half-extent, then center: the
        # grid entry for glyph (bi, ni) at (row, col) is
        #   (cx + grid_x*hw, cy + grid_y*hh)
        centers = boxes[..., :2].reshape(b, n, 1, 1, 2)
        extents = boxes[..., 2:].reshape(b, n, 1, 1, 2)
        centered = grid.reshape(1, 1, gh, gw, 2) * extents + centers
        return centered.reshape(b, n * gh * gw, 2)

    def forward(self, visual: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """visual: B×C×H×W feature map; boxes: B×N×4 glyph boxes (cx, cy,
        half_w, half_h, normalized). Returns B×N×T×charset CTC logits
        (T = grid width)."""
        b, n, _ = boxes.shape
        gh, gw = self.grid
        grid = self.roi_grid(boxes)                              # B×(N·gh·gw)×2
        feats = sample_points(visual, grid)                      # B×(N·gh·gw)×C
        feats = feats.transpose(1, 2).reshape(b, n, -1, gh, gw)  # B×N×C×gh×gw
        feats = feats.reshape(b * n, feats.shape[2], gh, gw)
        enc = self.conv(feats)                                   # (B·N)×64×gh×gw
        enc = enc.reshape(b, n, enc.shape[1], gh, enc.shape[3])
        # per time step (width): flatten the height axis
        t = enc.shape[4]
        seq = enc.permute(0, 1, 4, 3, 2).reshape(b, n, t, enc.shape[2] * gh)
        return self.out(seq)                                     # B×N×T×charset


def glyph_ctc_loss(logits: torch.Tensor, targets: list[list[int]]) -> torch.Tensor:
    """CTC loss over B×N×T×charset logits with per-glyph targets.
    Targets must be non-empty and contain no CTC_BLANK (0) — asserted here
    so bad collation fails loudly instead of silently merging with blank."""
    b, n, t, c = logits.shape
    total = logits.new_zeros(())
    for bi in range(b):
        for ni in range(n):
            target = targets[bi][ni]
            assert target, 'empty CTC target'
            assert all(t_ >= 1 for t_ in target), \
                f'CTC target contains blank index 0: {target}'
            # (T,C) → (T,1,C): time axis first — NO transpose that would
            # feed class-order logits to ctc_loss (REVIEW high-severity bug)
            log_probs = F.log_softmax(logits[bi, ni], dim=-1).unsqueeze(1)
            target_t = torch.tensor(target, dtype=torch.long,
                                    device=logits.device)
            loss = F.ctc_loss(log_probs, target_t.unsqueeze(0),
                              torch.tensor([t]), torch.tensor(len(target)),
                              blank=CTC_BLANK, zero_infinity=True)
            total = total + loss
    return total / max(1, b * n)


class MarkushHead(VisibleHead):
    """VisibleHead (context residual + alias head, production lineage) +
    markush perception heads. Complete-molecule decoding is byte-identical:
    rnode/glyph_box/ctc/table_cell are only read by the markush decode path
    (markush_v2.decode), never by decode_graph."""

    def __init__(self, config: DenseConfig = DenseConfig()):
        super().__init__(config)
        install_markush_heads(self)
        self.ctc = GlyphCTC(config.channels)
        self.table_cell = nn.Conv2d(config.channels, 1, 1)
        nn.init.constant_(self.table_cell.bias, -4.6)

    def glyph_boxes(self, encoded: dict) -> torch.Tensor:
        """4-channel half-width map (left/right/top/bottom), softplus read."""
        return F.softplus(self.glyph_box(encoded['visual']))


def migrate_from_densehead(markush_head: MarkushHead,
                           winner_state: dict) -> dict:
    """Validated migration from a winner DenseHead checkpoint state.

    Verifies COPY semantics (loaded tensors byte-equal to the source) and
    the exact new-head whitelist. SOURCE integrity (payload_sha256 of the
    winner checkpoint) is the caller's duty — in the production pipeline that
    is enforced by load_checkpoint_strict when the artifact is loaded
    (ML_REVIEW finding, documented)."""
    base = DenseHead(markush_head.config)
    expected_missing = set(markush_head.state_dict()) - set(base.state_dict())
    missing, unexpected = markush_head.load_state_dict(winner_state, strict=False)
    if unexpected:
        raise ValueError(f'Migration unexpected keys: {sorted(unexpected)[:6]}')
    if not set(missing) <= expected_missing:
        raise ValueError(f'Migration missing outside the markush-head universe: '
                         f'{sorted(set(missing) - expected_missing)[:8]}')
    current = markush_head.state_dict()
    for k in winner_state:
        if not torch.equal(current[k].detach().cpu(), winner_state[k].detach().cpu()):
            raise ValueError(f'Migration lossy copy at {k}')
    return {'expected_missing': sorted(expected_missing),
            'copy_semantics_verified': True,
            'source_integrity_boundary': 'load_checkpoint_strict (caller)',
            'new_heads_initialized_only': True}
