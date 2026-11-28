import torch

from utils.MolNexTR.components import GraphPredictor


def test_edge_projection_matches_pairwise_head_and_gradients():
    generator = torch.Generator().manual_seed(42)
    head = GraphPredictor(16).double()
    hidden = torch.randn(2, 129, 16, generator=generator, dtype=torch.float64, requires_grad=True)
    targets = (hidden, *head.parameters())
    pairs = torch.cat((
        hidden.unsqueeze(2).expand(-1, -1, 129, -1),
        hidden.unsqueeze(1).expand(-1, 129, -1, -1),
    ), dim=-1)
    reference = head.mlp(pairs)
    indices = torch.arange(128, -1, -1).repeat(2, 1)
    result = head(hidden.flip(1), indices=indices)['edges'].permute(0, 2, 3, 1)
    torch.testing.assert_close(result, reference)
    cotangent = torch.randn(reference.shape, generator=generator, dtype=reference.dtype)
    expected = torch.autograd.grad(reference, targets, cotangent)
    actual = torch.autograd.grad(result, targets, cotangent)
    for computed, wanted in zip(actual, expected, strict=True):
        torch.testing.assert_close(computed, wanted)
    with torch.inference_mode():
        torch.testing.assert_close(head.edge_logits(hidden), reference)
        assert head.edge_logits(hidden[:, :0]).shape == (2, 0, 0, 7)
