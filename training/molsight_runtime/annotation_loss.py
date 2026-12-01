import torch
from molsight.loss import Criterion, SequenceLoss


class AnnotationSequenceLoss(SequenceLoss):
    def __init__(self, tokenizer, label_smoothing, weight, ignore_indices):
        super().__init__(
            label_smoothing,
            len(tokenizer),
            ignore_indices=ignore_indices,
            reduction="sum",
        )
        self.separators = tuple(
            tokenizer.stoi[token] for token in (" ", "<sep>") if token in tokenizer.stoi
        )
        self.extra_weight = weight - 1.0

    def annotation_mask(self, targets):
        starts = targets.new_zeros(targets.shape, dtype=torch.bool)
        for separator in self.separators:
            starts |= targets.eq(separator)
        mask = starts.cumsum(dim=1).gt(0)
        for index in self.criterion.ignore_indices:
            mask &= targets.ne(index)
        return mask

    def forward(self, output, target):
        mask = self.annotation_mask(target[:, 1:])
        annotation_loss = self.criterion(output[:, :-1][mask], target[:, 1:][mask])
        return super().forward(output, target) + self.extra_weight * annotation_loss


class AnnotationCriterion(Criterion):
    def __init__(self, args, tokenizer, weight):
        super().__init__(args, tokenizer)
        self.criterion["sequence"] = AnnotationSequenceLoss(
            tokenizer,
            args.label_smoothing,
            weight,
            self.criterion["sequence"].criterion.ignore_indices,
        )

    def normalizers(self, batch):
        normalizers = super().normalizers(batch)
        sequence = self.criterion["sequence"]
        annotation_count = sequence.annotation_mask(batch["label"][:, 1:]).sum()
        normalizers["sequence"] += sequence.extra_weight * annotation_count
        return normalizers
