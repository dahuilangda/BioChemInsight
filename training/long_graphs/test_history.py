import unittest
from types import SimpleNamespace

import torch

from utils.MolNexTR.atom_history import AtomHistory
from utils.MolNexTR.components import TransformerDecoderAR


class Tokenizer:
    offset = 10
    maxx = 16
    maxy = 16
    sep_xy = True
    continuous_coords = False
    output_constraint = False

    def __len__(self):
        return self.offset + self.maxx + self.maxy


class HistoryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(36)
        self.prefix = torch.tensor([
            [1, 5, 17, 33, 6, 6, 18, 32, 5, 17, 33, 2],
            [1, 5, 12, 29, 6, 14, 31, 2, 0, 0, 0, 0],
        ])
        self.embedding = torch.randn(2, self.prefix.size(1), 16)
        self.feature = torch.randn(2, 64, 8)
        self.history = AtomHistory(Tokenizer(), 16, 8)
        self.grid = self.history.project(self.feature)

    def test_starts_as_identity(self):
        actual = self.history(self.embedding, self.prefix, self.grid)
        torch.testing.assert_close(actual, self.embedding, rtol=0, atol=0)
        actual.square().mean().backward()
        self.assertGreater(self.history.update[-1].weight.grad.abs().sum(), 0)

    def test_only_completed_atoms_receive_context(self):
        torch.nn.init.normal_(self.history.update[-1].weight)
        result = self.history(self.embedding, self.prefix, self.grid)
        updated = (result != self.embedding).any(-1)
        self.assertTrue(torch.equal(updated, self.prefix >= 26))
        result.square().mean().backward()
        for layer in [self.history.image[1], self.history.visits[0]]:
            self.assertGreater(layer.weight.grad.abs().sum(), 0)

    def test_no_access_to_future_coordinates(self):
        torch.nn.init.normal_(self.history.update[-1].weight)
        whole = self.history(self.embedding, self.prefix, self.grid)
        for step in range(self.prefix.size(1)):
            current = self.history(self.embedding[:, step:step + 1], self.prefix[:, :step + 1], self.grid)
            torch.testing.assert_close(current, whole[:, step:step + 1])
        individual = self.history(self.embedding[1:], self.prefix[1:], self.grid[1:])
        torch.testing.assert_close(individual, whole[1:])

    def test_visits_by_distance_in_atom_order(self):
        x = torch.tensor([[4] * 12])
        valid = torch.ones_like(x, dtype=torch.bool)
        counts = self.history.occupancy(x, x, valid, torch.tensor([[0, 2, 11]]))
        totals = counts.reshape(3, 3, -1).sum(-1)
        self.assertEqual(totals.tolist(), [[0, 0, 0], [1, 1, 0], [1, 7, 3]])

    def test_incremental_hidden_matches_teacher_forcing_after_batch_shrinks(self):
        args = SimpleNamespace(encoder_dim=32, dec_hidden_size=16, enc_pos_emb=False,
                               dec_num_layers=2, dec_attn_heads=2, hidden_dropout=0.,
                               attn_dropout=0., max_relative_positions=0,
                               batch_invariant_embedding=True, atom_history=True)
        head = TransformerDecoderAR(args, Tokenizer()).eval()
        torch.nn.init.normal_(head.history.update[-1].weight)
        features = torch.randn(2, 9, 32)
        labels = self.prefix.flip(0)
        _, _, expected = head(features, labels, None, local_features=self.feature)
        decoded = head.decode(features, beam_size=1, n_best=1, labels=labels,
                              max_length=labels.size(1) - 1, local_features=self.feature)
        for row, count in enumerate([7, 11]):
            torch.testing.assert_close(decoded[3][row][0], expected[row, :count], atol=1e-5, rtol=1e-5)
