import pytest
import torch

from molsight_multitask.edges import apply_reviewed_directions, chemical_edge_sums


def test_reviewed_direction_loss_adds_conditional_supervision():
    topology = torch.tensor([[[-100, 1], [1, -100]]])
    reviewed = topology.clone()
    apply_reviewed_directions(reviewed[0], [(0, 1, 5)])
    assert reviewed[0].tolist() == [[-100, 5], [6, -100]]

    logits = torch.randn(1, 2, 2, 7, requires_grad=True)
    plain = chemical_edge_sums(logits, topology)["loss_sum"]
    exact = chemical_edge_sums(logits, reviewed)["loss_sum"]
    conditional = torch.stack([logits[0, 0, 1, [1, 5, 6]], logits[0, 1, 0, [1, 5, 6]]])
    expected = torch.nn.functional.cross_entropy(conditional, torch.tensor([1, 2]))
    torch.testing.assert_close(exact - plain, expected)
    (exact - plain).backward()
    assert logits.grad[0, 0, 1, 5] < 0 and logits.grad[0, 1, 0, 6] < 0


def test_review_requires_existing_single_bond_and_unique_annotation():
    targets = torch.tensor([[-100, 1, 2], [1, -100, 0], [2, 0, -100]])
    with pytest.raises(ValueError, match="distinct single bond"):
        apply_reviewed_directions(targets.clone(), [(0, 2, 5)])
    with pytest.raises(ValueError, match="distinct single bond"):
        apply_reviewed_directions(targets.clone(), [(0, 1, 5), (1, 0, 6)])


def test_direction_replay_keeps_rank_separation_and_resume_order():
    from molsight.sampling import DomainBatchSampler
    from molsight_multitask.direction_replay import DirectionReplay

    metadata = [dict(category="complete", input_size=512, peptide_stratum=None)] * 32
    options = dict(updates=6, accumulation=3, batch_size=2, weights={"complete": 1}, world_size=2)
    first = DomainBatchSampler(metadata, rank=0, **options)
    second = DomainBatchSampler(metadata, rank=1, **options)
    resumed = DomainBatchSampler(metadata, rank=0, start_update=2, **options)

    rank_zero, rank_one, after_resume = (
        list(DirectionReplay(sampler, range(10))) for sampler in (first, second, resumed)
    )
    assert rank_zero[6:] == after_resume
    assert all(not set(left).intersection(right) for left, right in zip(rank_zero[::3], rank_one[::3]))
    original = list(first)
    assert rank_zero[1::3] == original[1::3]
    assert rank_zero[2::3] == original[2::3]
