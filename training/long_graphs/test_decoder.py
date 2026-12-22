import unittest

import torch

from utils.MolNexTR.models.decoder import LongContext


class LongContextTest(unittest.TestCase):
    def test_initial_identity(self):
        layer = LongContext(16, 3)
        hidden = torch.randn(2, 7, 16)
        self.assertTrue(torch.equal(layer(hidden), hidden))

    def test_incremental_matches_full_sequence(self):
        layer = LongContext(16, 3)
        torch.nn.init.normal_(layer.update[-1].weight)
        hidden = torch.randn(2, 7, 16)
        output = layer(hidden)
        steps = [layer(hidden[:, i:i + 1], i) for i in range(7)]
        self.assertTrue(torch.equal(output[:, :3], hidden[:, :3]))
        self.assertFalse(torch.equal(output[:, 3:], hidden[:, 3:]))
        torch.testing.assert_close(torch.cat(steps, dim=1), output)

    def test_prefix_does_not_contribute_to_update(self):
        layer = LongContext(16, 3)
        hidden = torch.randn(2, 7, 16)
        layer(hidden)[:, :3].sum().backward()
        for parameter in layer.parameters():
            self.assertEqual(torch.count_nonzero(parameter.grad).item(), 0)


class GraphMetricsTest(unittest.TestCase):
    def test_alignment_is_one_to_one(self):
        from training.long_graphs.graph_metrics import score

        target = dict(coords=[[0.1, 0.3], [0.4, 0.6]], symbols=['C', 'N'])
        found = dict(coords=[[0.4, 0.6], [0.1, 0.3], [0.1, 0.3]], symbols=['N', 'C', 'C'])
        pred = dict(chartok_coords=found, edges=[[0, 6, 0], [5, 0, 0], [0, 0, 0]])
        result = score(target, [[0, 1, 5]], pred, 64)
        self.assertEqual(result['aligned'], 2)
        self.assertEqual(result['detected'], 3)
        self.assertEqual(result['correct_bonds'], 1)
        self.assertEqual(score(target, [[0, 1, 6]], pred, 64)['correct_bonds'], 0)

    def test_missing_graph_counts_as_missed(self):
        from training.long_graphs.graph_metrics import score

        target = dict(coords=[[0.2, 0.3], [0.4, 0.6]], symbols=['C', 'O'])
        pred = dict(chartok_coords=dict(coords=[], symbols=[]), edges=[])
        result = score(target, [[0, 1, 2]], pred, 64)
        self.assertEqual(result['atoms'], 2)
        self.assertEqual(result['bonds'], 1)
        self.assertEqual(result['aligned'], 0)
