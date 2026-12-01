from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def sparse_causal_loss(
    model: nn.Module,
    inputs: Mapping[str, Any],
    *,
    num_items_in_batch: int | Tensor | None = None,
) -> Tensor:
    labels = inputs["labels"]
    targets = labels[:, 1:]
    positions = torch.where(targets.ne(-100).any(dim=0))[0]
    model_inputs = {key: value for key, value in inputs.items() if key != "labels"}
    output = model(**model_inputs, logits_to_keep=positions)
    logits = output.logits.float().flatten(0, 1)
    if positions.numel() == 0:
        return logits.sum()
    targets = targets.index_select(1, positions).reshape(-1).to(logits.device)
    if num_items_in_batch is None:
        return F.cross_entropy(logits, targets)
    normalizer = torch.as_tensor(num_items_in_batch, device=logits.device)
    return F.cross_entropy(logits, targets, reduction="sum") / normalizer
