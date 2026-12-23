import torch

from training.long_graphs.graph_metrics import branch_order
from training.long_graphs.transitions import audit, predict_y, transition
from utils.MolNexTR.tokenization import CharTokenizer


def test_prefix_errors_follow_the_bonded_parent():
    tokenizer = CharTokenizer(input_size=16, sep_xy=True)
    tokenizer.fit_atom_symbols('C()[]@H')
    labels, indices = tokenizer.smiles_to_sequence('C(C)[C@H]', [[0, 0], [.2, .2], [.8, .8]])
    edges = torch.tensor([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    refs = torch.tensor(labels), torch.tensor(indices), edges
    predicted = labels[1:]
    stats = audit(tokenizer, refs, predicted)
    assert stats['all']['disrupted'] == 0
    assert stats['fork']['atoms'] == stats['single']['atoms'] == 1
    predicted[indices[1] - 2] += 2
    predicted[predicted.index(tokenizer.stoi['@'])] = tokenizer.stoi['H']
    stats = audit(tokenizer, refs, predicted)
    assert stats['all']['disrupted'] == 2
    assert stats['next']['distant'] == 1
    assert stats['return_2_4']['stereo'] == 1
    assert stats['outside']['symbol'] == 1
    assert stats['all']['syntax'] == 0
    assert transition([0, 15], 16) == 'next'
    assert transition([4], 14) == 'return_5_10'
    assert transition([4], 15) == 'return_11_plus'


def test_predicted_x_only_changes_its_own_y_input():
    class Head:
        tokenizer = CharTokenizer(input_size=16, sep_xy=True)

        def __call__(self, memory, labels, lengths, local_features):
            values = labels.clone()
            values[:, 2] = labels[:, 2] + 16
            values[:, 5] = labels[:, 5] + labels[:, 2] + 1
            return torch.nn.functional.one_hot(values, 60), None, None

    head = Head()
    head.tokenizer.fit_atom_symbols('C')
    labels = torch.tensor([[1, 5, 9, 25, 5, 10, 26, 2]])
    predictions = torch.tensor([[5, 8, 25, 5, 11, 26, 2]])
    features = torch.zeros(1, 1)
    result = predict_y(head, features, features, labels, predictions)
    assert result.tolist() == [[5, 8, 24, 5, 11, 21, 2]]
    assert predictions[0, 2] == 25
    assert labels[0, 2] == 9


def test_swapped_branches_require_both_edges():
    edges = torch.tensor([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    bonds = [(1, 0, 1), (0, 2, 1)]
    match = {0: 0, 1: 2, 2: 1}
    assert branch_order(bonds, match, edges)['swapped_connected'] == 1
    edges[0, 2] = 0
    assert branch_order(bonds, match, edges)['swapped_connected'] == 0
    assert branch_order(bonds, {0: 0, 1: 1}, edges)['aligned_branches'] == 0
    assert branch_order(bonds, {0: 1, 1: 2, 2: 0}, edges)['swapped_branches'] == 0


def test_another_valid_neighbor_is_not_an_invalid_token():
    tokenizer = CharTokenizer(input_size=16, sep_xy=True)
    tokenizer.fit_atom_symbols('C()@')
    labels, indices = tokenizer.smiles_to_sequence('C(C)C', [[0, 0], [.2, .2], [.8, .8]])
    refs = torch.tensor(labels), torch.tensor(indices), torch.tensor([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    pred = labels[1:]
    i, j = indices[1:]
    pred[i - 2:i] = pred[j - 2:j]
    stats = audit(tokenizer, refs, pred)
    assert stats['fork']['distant'] == stats['fork']['same_symbol_sibling'] == 1
    assert stats['fork']['invalid'] == 0
    pred[i - 2] = tokenizer.stoi['C']
    stats = audit(tokenizer, refs, pred)
    assert stats['fork']['invalid'] == 1
    assert stats['fork']['distant'] == 0
