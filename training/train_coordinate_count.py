import argparse
from pathlib import Path
import runpy
import sys

import torch
from torch.nn import functional as F

from molscribe.loss import Criterion
from molscribe.tokenizer import EOS_ID, MASK_ID, PAD_ID


def coordinate_count_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    y_start: int,
    y_stop: int,
    min_tokens: int,
) -> torch.Tensor:
    positions = torch.arange(targets.size(1), device=targets.device)
    eos = targets.eq(EOS_ID)
    supervised = eos.sum(dim=1).eq(1) & (eos & (positions + 2 >= min_tokens)).any(dim=1)
    valid = positions < (eos * positions).sum(dim=1, keepdim=True)
    supervised &= ~(valid & targets.eq(MASK_ID)).any(dim=1)
    valid &= targets.ne(PAD_ID)
    logits = logits.float()
    probability = (logits[..., y_start:y_stop].logsumexp(dim=-1) - logits.logsumexp(dim=-1)).exp()
    predicted = (probability * valid).sum(dim=1)
    expected = (valid & targets.ge(y_start) & targets.lt(y_stop)).sum(dim=1)
    residual = (predicted - expected) / expected.clamp_min(1).sqrt()
    loss = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction='none')
    return (loss * supervised).sum() / supervised.sum().clamp_min(1)


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--training-entry', type=Path, required=True)
    parser.add_argument('--count-min-tokens', type=int, default=768)
    parser.add_argument('--count-weight', type=float, default=0.1)
    options, training = parser.parse_known_args()
    if options.count_min_tokens < 3 or not 0 < options.count_weight < float('inf'):
        parser.error('Expected a minimum length of at least 3 and a finite positive weight')
    initialise = Criterion.__init__
    forward = Criterion.forward

    def initialise_with_count(criterion, args, tokenizers):
        initialise(criterion, args, tokenizers)
        tokenizer = tokenizers['chartok_coords']
        if tokenizer.continuous_coords or not tokenizer.sep_xy:
            raise ValueError('Coordinate count requires disjoint discrete x and y tokens')
        criterion.coordinate_count_ids = (tokenizer.offset + tokenizer.maxx, len(tokenizer))

    def forward_with_count(criterion, results, refs):
        losses = forward(criterion, results, refs)
        logits, targets, *_ = results['chartok_coords']
        losses['coordinate_count'] = options.count_weight * coordinate_count_loss(
            logits, targets, *criterion.coordinate_count_ids, options.count_min_tokens
        )
        return losses

    Criterion.__init__ = initialise_with_count
    Criterion.forward = forward_with_count
    sys.argv = [str(options.training_entry), *training]
    runpy.run_path(str(options.training_entry), run_name='__main__')


if __name__ == '__main__':
    main()
