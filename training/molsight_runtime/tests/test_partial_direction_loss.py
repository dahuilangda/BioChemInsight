import torch

from molsight.bond_targets import SINGLE_DIRECTION_UNKNOWN
from molsight.loss import EdgeLoss


def test_unknown_single_direction_supervises_all_single_bond_classes():
    logits = torch.tensor([[0.0, 4.0, -1.0, -2.0, -3.0, 2.0, 1.0]], requires_grad=True)
    target = torch.tensor([SINGLE_DIRECTION_UNKNOWN])
    loss = EdgeLoss()(logits, target)

    probability = logits.softmax(-1)[0, [1, 5, 6]].sum()
    torch.testing.assert_close(loss, -probability.log())
    loss.backward()
    assert (logits.grad[0, [1, 5, 6]] < 0).all()
    assert (logits.grad[0, [0, 2, 3, 4]] > 0).all()


def test_known_edges_and_missing_targets_keep_the_existing_weights():
    logits = torch.randn(4, 7, requires_grad=True)
    targets = torch.tensor([0, 5, -100, SINGLE_DIRECTION_UNKNOWN])
    criterion = EdgeLoss()
    exact_sum = torch.nn.functional.cross_entropy(
        logits[:2], targets[:2], weight=criterion.weight, reduction="sum"
    )
    uncertain = -logits[-1].log_softmax(-1)[[1, 5, 6]].logsumexp(-1)
    loss = criterion(logits, targets)

    torch.testing.assert_close(loss, (exact_sum + uncertain) / 2.1)
    loss.backward()
    assert not logits.grad[2].any()



def test_existing_direction_coverage_preserves_reviewed_wedges():
    from types import SimpleNamespace

    import pandas as pd
    from molsight.dataset import PubchemDataset
    from molsight.tokenizer import CharTokenizer

    tokenizer = CharTokenizer("training/molsight_runtime/vocab/vocab_chars.json")
    data = pd.DataFrame({
        "edges": ["[(0, 1, 1), (1, 2, 5)]"] * 3,
        "bond_direction_known": ["False", True, None],
        "edge_stereo_known": [0, None, None],
    })
    dataset = SimpleNamespace(args=SimpleNamespace(max_len=32), tokenizer=tokenizer, df=data)
    rows = [{} for _ in range(len(data))]
    for index, row in enumerate(rows):
        PubchemDataset._process_chartok_coords(dataset, index, row, "NCC")
    unknown, known, legacy = [row["edges"] for row in rows]
    assert unknown[0, 1] == unknown[1, 0] == SINGLE_DIRECTION_UNKNOWN
    assert unknown[1, 2] == 5 and unknown[2, 1] == 6
    assert unknown[0, 2] == 0
    assert known[0, 1] == 1
    assert torch.equal(known, legacy)
