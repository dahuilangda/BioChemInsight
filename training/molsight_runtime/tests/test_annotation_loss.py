from types import SimpleNamespace

import pytest
import torch
from annotation_loss import AnnotationCriterion
from molsight.tokenizer import PAD_ID


class Vocabulary(dict):
    @property
    def stoi(self):
        return self


@pytest.mark.parametrize("separator", [" ", "<sep>"])
def test_annotation_loss_weights_suffix_and_preserves_plain_targets(separator):
    vocab = Vocabulary({"pad": PAD_ID, "start": 1, "end": 2, "C": 3, separator: 4})
    config = SimpleNamespace(formats=["char"], label_smoothing=0)
    criterion = AnnotationCriterion(config, vocab, 3)
    labels = torch.tensor([[1, 3, 4, 3, 2], [1, 3, 2, PAD_ID, PAD_ID]])
    logits = torch.zeros(2, 5, len(vocab), requires_grad=True)
    assert criterion.normalizers({"label": labels})["sequence"].item() == 12
    loss = criterion(logits, None, None, labels)["sequence"]
    loss.backward()
    assert logits.grad[0, 1, 4] == pytest.approx(3 * logits.grad[0, 0, 3].item())
    assert logits.grad[0, 3, 2] == pytest.approx(3 * logits.grad[1, 1, 2].item())
    assert torch.count_nonzero(logits.grad[1, 2:]) == 0
