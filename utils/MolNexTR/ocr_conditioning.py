from __future__ import annotations

import zlib

import torch
import torch.nn as nn

OCR_CELL_SLOTS = 16
OCR_TEXT_CHARS = 16
OCR_BBOX_COLS = 4
OCR_CELL_FEATURES = OCR_BBOX_COLS + OCR_TEXT_CHARS


def ocr_char_id(char: str, vocab_size: int) -> int:
    return zlib.crc32(char.encode("utf-8")) % max(1, int(vocab_size))


def encode_ocr_cells(cells: list[dict] | None,
                     slots: int = OCR_CELL_SLOTS,
                     text_chars: int = OCR_TEXT_CHARS,
                     vocab_size: int = 512) -> torch.Tensor:
    out = torch.full((slots, OCR_CELL_FEATURES), -1.0)
    for slot, cell in enumerate((cells or [])[:slots]):
        text = str(cell.get("text") or "").strip()
        bbox = cell.get("bbox")
        if not text or not bbox or len(bbox) < 4:
            continue
        x0, y0, x1, y1 = (float(v) for v in bbox[:4])
        if not all(0.0 <= v <= 1.0 for v in (x0, y0, x1, y1)):
            continue
        out[slot, 0:4] = torch.tensor([x0, y0, x1, y1])
        ids = [ocr_char_id(ch, vocab_size) for ch in text[:text_chars]]
        if ids:
            out[slot, OCR_BBOX_COLS:OCR_BBOX_COLS + len(ids)] = torch.tensor(
                ids, dtype=torch.float32)
    return out


class OcrConditioningEncoder(nn.Module):
    def __init__(self, out_dim: int, d_model: int = 256, vocab_size: int = 512,
                 bbox_bins: int = 64,
                 cell_slots: int = OCR_CELL_SLOTS,
                 text_chars: int = OCR_TEXT_CHARS):
        super().__init__()
        self.out_dim = int(out_dim)
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.bbox_bins = int(bbox_bins)
        self.cell_slots = int(cell_slots)
        self.text_chars = int(text_chars)
        self.word_embedding = nn.Embedding(vocab_size, d_model)
        self.bbox_x0 = nn.Embedding(bbox_bins, d_model)
        self.bbox_y0 = nn.Embedding(bbox_bins, d_model)
        self.bbox_x1 = nn.Embedding(bbox_bins, d_model)
        self.bbox_y1 = nn.Embedding(bbox_bins, d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, self.out_dim)
        self.null_token = nn.Parameter(torch.zeros(self.out_dim))
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, cells: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if cells.dim() != 3 or cells.size(-1) < OCR_CELL_FEATURES:
            raise ValueError(
                f"ocr cells tensor must be (B, S, {OCR_CELL_FEATURES}); got "
                f"{tuple(cells.shape)}")
        cells = cells.float()
        batch, slots = cells.shape[0], cells.shape[1]
        bbox = cells[:, :, :OCR_BBOX_COLS].clamp(0.0, 1.0)
        valid = cells[:, :, 0] >= 0.0
        bins = (bbox * self.bbox_bins).long().clamp(0, self.bbox_bins - 1)
        bbox_emb = (
            self.bbox_x0(bins[:, :, 0]) + self.bbox_y0(bins[:, :, 1])
            + self.bbox_x1(bins[:, :, 2]) + self.bbox_y1(bins[:, :, 3])
        )
        char_raw = cells[:, :, OCR_BBOX_COLS:]
        char_mask = char_raw >= 0.0
        char_ids = char_raw.long().clamp(0, self.vocab_size - 1)
        word = self.word_embedding(char_ids) * char_mask.unsqueeze(-1)
        text_emb = word.sum(dim=2) / char_mask.sum(
            dim=2, keepdim=True).clamp(min=1).to(word.dtype)
        token = self.out_proj(self.norm(self.proj(text_emb + bbox_emb)))
        token = token * torch.tanh(self.gate)

        has_any = valid.any(dim=1)
        pad_mask = ~valid
        if not bool(has_any.all()):
            empty = ~has_any
            token = token.clone()
            token[empty, 0] = self.null_token.to(token.dtype)
            pad_mask = pad_mask.clone()
            pad_mask[empty, 0] = False
        return token, pad_mask.unsqueeze(1)


def build_ocr_memory(ocr_encoder: nn.Module | None,
                     cells: torch.Tensor | None,
                     device: torch.device,
                     dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor] | None:
    if ocr_encoder is None or cells is None:
        return None
    memory, pad_mask = ocr_encoder(cells.to(device))
    return memory.to(dtype), pad_mask.to(device)
