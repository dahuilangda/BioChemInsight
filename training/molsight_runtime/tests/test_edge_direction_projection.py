import torch

from molsight.model import get_edge_prediction


def test_reciprocal_directions_keep_diagonal_and_each_trimmed_length():
    probabilities = torch.zeros(2, 3, 3, 7)
    probabilities[:, 0, 1, 5] = 0.75
    probabilities[:, 1, 0, 6] = 0.5
    probabilities[:, 1, 2, 2] = 0.25
    probabilities[:, 2, 1, 2] = 0.75
    probabilities[:, 1, 1, 4] = 1

    edges, scores = get_edge_prediction(probabilities, [3, 2])

    assert edges == [[[0, 5, 0], [6, 4, 2], [0, 2, 0]], [[0, 5], [6, 4]]]
    assert scores == [
        [[0.0, 0.625, 0.0], [0.625, 1.0, 0.5], [0.0, 0.5, 0.0]],
        [[0.0, 0.625], [0.625, 1.0]],
    ]
    assert probabilities[0, 1, 1, 4] == 1
    assert probabilities[0, 1, 0, 6] == 0.625


def test_single_atom_does_not_force_edge_symmetry_on_diagonal():
    probabilities = torch.zeros(1, 1, 7)
    probabilities[0, 0, 5] = 0.75

    assert get_edge_prediction(probabilities, [1]) == ([[[5]]], [[[0.75]]])


def test_factorized_inference_matches_dense_projection():
    from molsight.model import EdgePredictor

    torch.manual_seed(42)
    head = EdgePredictor(32).eval()
    hidden = torch.randn(2, 28, 32)
    indices = torch.arange(1, 26).repeat(2, 1)
    with torch.inference_mode():
        dense = head(hidden, indices)
        factored = head(hidden, indices, inference=True)
    torch.testing.assert_close(factored, dense)
    assert torch.equal(dense.argmax(-1), factored.argmax(-1))
