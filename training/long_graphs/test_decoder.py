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


class SpatialProbeTest(unittest.TestCase):
    def test_targets_roundtrip_across_encoder_scales(self):
        from training.long_graphs.spatial_probe import design, patches, reconstruct

        targets = torch.arange(2 * 96 * 96, dtype=torch.float32).view(2, 96, 96)
        for side in (12, 24, 48, 96):
            vectors, scale = patches(torch.randn(2, side ** 2, 8))
            labels = design(targets, scale)
            self.assertEqual(vectors.shape, (len(labels), 9))
            torch.testing.assert_close(reconstruct(labels, scale), targets)
        with self.assertRaises(ValueError):
            patches(torch.empty(1, 15, 8))


class CoordinateSamplingTest(unittest.TestCase):
    def test_only_adjacent_predictions_replace_inputs(self):
        from types import SimpleNamespace
        from training.long_graphs.train import coordinate_inputs

        class Head:
            tokenizer = SimpleNamespace(offset=5, maxx=3, maxy=3, sep_xy=True)

            def __call__(self, features, labels, lengths):
                predicted = torch.tensor([[5, 8, 6, 10, 5, 3, 1]])
                return torch.nn.functional.one_hot(predicted, 11), labels[:, 1:], None

        labels = torch.tensor([[1, 4, 7, 5, 9, 7, 2, 0]])
        original = labels.clone()
        inputs = coordinate_inputs(Head(), torch.empty(0), labels, 1.)
        self.assertEqual(inputs.tolist(), [[1, 4, 7, 6, 10, 7, 2, 0]])
        torch.testing.assert_close(labels, original)


class CompactLabelsTest(unittest.TestCase):
    def test_compaction_preserves_atoms_and_coordinates(self):
        from utils.MolNexTR.tokenization import CharTokenizer

        tokenizer = CharTokenizer(input_size=64, sep_xy=True)
        smiles = 'C1NC(=O)[C@@H](Cl)C1'
        tokenizer.fit_atom_symbols(smiles)
        coords = [[i / 8, 0.5] for i in range(7)]
        full, positions = tokenizer.smiles_to_sequence(smiles, coords)
        self.assertEqual(tokenizer.smiles_to_sequence(smiles, coords, syntax_atoms=8), (full, positions))
        compact, indices = tokenizer.smiles_to_sequence(smiles, coords, syntax_atoms=3)
        self.assertLess(len(compact), len(full))
        self.assertEqual(compact[:indices[2] + 1], full[:positions[2] + 1])
        expected = tokenizer.sequence_to_smiles(full[1:])
        decoded = tokenizer.sequence_to_smiles(compact[1:])
        self.assertEqual(decoded['indices'], indices)
        self.assertEqual(decoded['symbols'], expected['symbols'])
        self.assertEqual(decoded['coords'], expected['coords'])


class StereoTest(unittest.TestCase):
    def test_wedge_belongs_to_declared_endpoint_in_both_atom_orders(self):
        from rdkit import Chem
        from utils.MolNexTR.chemical import _convert_graph_to_smiles

        coords = [(1, 1), (2, 1), (0.5, 2), (0.5, 0), (2.5, 2), (2.5, 0)]
        symbols = ['[C@H]', 'C', 'F', 'Cl', 'O', 'C']
        edges = torch.zeros(6, 6, dtype=torch.long)
        for i, j in [(0, 2), (0, 3), (1, 4), (1, 5)]:
            edges[i, j] = edges[j, i] = 1
        outputs = set()
        for direction in (5, 6):
            permutations = set()
            edges[0, 1], edges[1, 0] = direction, 11 - direction
            for order in ([0, 1, 2, 3, 4, 5], [1, 0, 2, 3, 4, 5]):
                smiles, block, valid, error = _convert_graph_to_smiles(
                    [coords[i] for i in order], [symbols[i] for i in order],
                    edges[order][:, order].tolist())
                self.assertTrue(valid, error)
                mol = Chem.MolFromSmiles(smiles)
                self.assertEqual(len(Chem.FindMolChiralCenters(mol)), 1)
                self.assertEqual(Chem.MolToSmiles(Chem.MolFromMolBlock(block)), smiles)
                permutations.add(smiles)
            self.assertEqual(len(permutations), 1)
            outputs.update(permutations)
        self.assertEqual(len(outputs), 2)


class GraphMetricsTest(unittest.TestCase):
    def test_adjacent_coordinates_exclude_axis_boundaries_and_padding(self):
        from types import SimpleNamespace
        from training.long_graphs.graph_metrics import token_errors

        tokenizer = SimpleNamespace(offset=5, maxx=3, maxy=3, sep_xy=True)
        predictions = torch.tensor([[5, 8, 6, 10, 2, 3]])
        targets = torch.tensor([[4, 7, 5, 9, 2, 0]])
        logits = torch.nn.functional.one_hot(predictions, 11)
        counts = token_errors(logits, targets, tokenizer)
        self.assertEqual(counts['tokens'], 5)
        self.assertEqual(counts['token_errors'], 4)
        self.assertEqual(counts['coordinates'], 3)
        self.assertEqual(counts['coordinate_errors'], 3)
        self.assertEqual(counts['adjacent_errors'], 2)

    def test_alignment_is_one_to_one(self):
        from training.long_graphs.graph_metrics import score

        target = dict(coords=[[0.1, 0.3], [0.4, 0.6]], symbols=['C', 'N'])
        found = dict(coords=[[0.4, 0.6], [0.1, 0.3], [0.1, 0.3]], symbols=['N', 'C', 'C'])
        pred = dict(chartok_coords=found, edges=[[0, 6, 0], [5, 0, 0], [0, 0, 0]])
        result = score(target, [[0, 1, 5]], pred, 64)
        self.assertEqual(result['aligned'], 2)
        self.assertEqual(result['detected'], 3)
        self.assertEqual(result['competing_detections'], 1)
        self.assertEqual(result['overcount'], 1)
        self.assertEqual(result['aligned_prefix'], 2)
        self.assertEqual(result['first_competing_atom'], 1)
        self.assertEqual(result['first_unlocated_atom'], 0)
        self.assertEqual(result['fully_aligned'], 0)
        self.assertEqual(result['correct_bonds'], 1)
        self.assertEqual(score(target, [[0, 1, 6]], pred, 64)['correct_bonds'], 0)

    def test_prefix_can_reassign_an_ambiguous_atom(self):
        import numpy as np
        from training.long_graphs.graph_metrics import aligned_prefix

        valid = np.array([[1, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=bool)
        self.assertEqual(aligned_prefix(valid), 2)
        self.assertEqual(aligned_prefix(valid[:, [0, 1, 3]]), 3)
        self.assertEqual(aligned_prefix(valid[:, :0]), 0)
        self.assertEqual(aligned_prefix(valid[:0, :]), 0)
        self.assertEqual(aligned_prefix(valid[:2, [3, 0, 1]]), 0)

    def test_prefix_distinguishes_missing_atoms_and_wrong_elements(self):
        from training.long_graphs.graph_metrics import score

        target = dict(coords=[[0, 0], [1, 1]], symbols=['C', 'N'])
        found = dict(coords=[[1, 1]], symbols=['N'])
        result = score(target, [[0, 1, 1]], dict(chartok_coords=found, edges=[[0]]), 64)
        self.assertEqual(result['aligned_prefix'], 1)
        self.assertEqual(result['first_unlocated_atom'], 0)
        self.assertEqual(result['first_competing_atom'], 0)
        found['symbols'] = ['O']
        result = score(target, [[0, 1, 1]], dict(chartok_coords=found, edges=[[0]]), 64)
        self.assertEqual(result['aligned_prefix'], 0)
        self.assertEqual(result['first_unlocated_atom'], 1)
        self.assertEqual(result['first_competing_atom'], 0)

    def test_joint_alignment_preserves_bonds_between_nearby_atoms(self):
        from training.long_graphs.graph_metrics import score

        points = [[0.1, 0.3], [0.11, 0.3], [0.7, 0.9]]
        target = dict(coords=points, symbols=['C', 'C', 'N'])
        pred = dict(chartok_coords=target, edges=[[0, 1, 5], [1, 0, 0], [6, 0, 0]])
        bonds = [[0, 1, 1], [1, 2, 5]]
        result = score(target, bonds, pred, 64)
        self.assertEqual(result['correct_bonds'], 1)
        self.assertEqual(result['joint_graph_exact'], 1)
        for kind in (1, 6):
            result = score(target, [[0, 1, 1], [1, 2, kind]], pred, 64)
            self.assertEqual(result['joint_graph_exact'], 0)
        points[1] = [0.2, 0.3]
        self.assertEqual(score(target, bonds, pred, 64)['joint_graph_exact'], 0)

    def test_joint_alignment_requires_the_same_atom_identities(self):
        from training.long_graphs.graph_metrics import score

        target = dict(coords=[[0, 0], [1, 1]], symbols=['C', 'N'])
        for symbol in ('[15N]', '[NH3+]', 'O'):
            found = dict(coords=target['coords'], symbols=['C', symbol])
            pred = dict(chartok_coords=found, edges=[[0, 1], [1, 0]])
            self.assertEqual(score(target, [[0, 1, 1]], pred, 64)['joint_graph_exact'], 0)

    def test_missing_bonds_with_competing_endpoints(self):
        from training.long_graphs.graph_metrics import score

        points = [[0.1, 0.3], [0.4, 0.6], [0.7, 0.9]]
        target = dict(coords=points, symbols=['C', 'N', 'C'])
        found = dict(coords=points + [[0.11, 0.3], [0.71, 0.9]], symbols=['C', 'N', 'C', 'C', 'O'])
        pred = dict(chartok_coords=found, edges=[[0] * 5 for _ in range(5)])
        pred['edges'][1][3] = pred['edges'][3][1] = 1
        result = score(target, [[0, 1, 1], [1, 2, 1]], pred, 64)
        self.assertEqual(result['competing_detections'], 1)
        self.assertEqual(result['missing_bond'], 2)
        self.assertEqual(result['missing_bond_with_competing_endpoint'], 1)
        self.assertEqual(result['correct_bonds'], 0)

    def test_bonds_to_copies_remain_errors(self):
        from training.long_graphs.graph_metrics import score

        target = dict(coords=[[0, 0], [.5, .5], [1, 1]], symbols=['C', 'O', 'N'])
        found = dict(coords=target['coords'] + [[.01, 0], [.49, .5], [.8, .1]],
                     symbols=['C', 'O', 'N', 'C', 'O', 'N'])
        edges = [[0] * 6 for _ in range(6)]
        for i, j in [(0, 2), (1, 2), (3, 1), (3, 4), (4, 2), (3, 2), (5, 3)]:
            edges[i][j] = edges[j][i] = 1
        result = score(target, [[0, 1, 1], [1, 2, 1]], dict(chartok_coords=found, edges=edges), 64)
        self.assertEqual(result['missing_bond'], 1)
        self.assertEqual(result['missing_bond_on_copy'], 1)
        self.assertEqual(result['extra_bonds'], 6)
        self.assertEqual(result['extra_aligned_bonds'], 1)
        self.assertEqual(result['extra_split_bonds'], 2)
        self.assertEqual(result['extra_duplicate_bonds'], 1)
        self.assertEqual(result['extra_unrelated_bonds'], 1)
        self.assertEqual(result['extra_unlocated_bonds'], 1)
        self.assertEqual(result['correct_bonds'], 1)
        self.assertFalse(result['joint_graph_exact'])

    def test_ambiguous_copy_does_not_explain_a_missing_bond(self):
        from training.long_graphs.graph_metrics import score

        target = dict(coords=[[0, 0], [.04, 0]], symbols=['C', 'C'])
        found = dict(coords=target['coords'] + [[.02, 0]], symbols=['C'] * 3)
        pred = dict(chartok_coords=found, edges=[[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        result = score(target, [[0, 1, 1]], pred, 64)
        self.assertEqual(result['extra_ambiguous_bonds'], 1)
        self.assertEqual(result['missing_bond_on_copy'], 0)
        self.assertEqual(result['missing_bond'], 1)

    def test_missing_graph_counts_as_missed(self):
        from training.long_graphs.graph_metrics import score

        target = dict(coords=[[0.2, 0.3], [0.4, 0.6]], symbols=['C', 'O'])
        pred = dict(chartok_coords=dict(coords=[], symbols=[]), edges=[])
        result = score(target, [[0, 1, 2]], pred, 64)
        self.assertEqual(result['atoms'], 2)
        self.assertEqual(result['bonds'], 1)
        self.assertEqual(result['aligned'], 0)
        self.assertEqual(result['unaligned_endpoint'], 1)

    def test_bond_errors_are_disjoint(self):
        from training.long_graphs.graph_metrics import score

        target = dict(coords=[[0, 0], [1, 1]], symbols=['C', 'N'])
        for expected, found, error in [
            (5, 6, 'reversed_wedge'), (6, 1, 'missing_wedge'), (1, 5, 'extra_wedge'),
            (2, 1, 'wrong_order'), (1, 0, 'missing_bond'),
        ]:
            reverse = 11 - found if found in (5, 6) else found
            pred = dict(chartok_coords=target, edges=[[0, found], [reverse, 0]])
            result = score(target, [[0, 1, expected]], pred, 64)
            self.assertEqual(result[error], 1)
            self.assertEqual(result['connected_pairs'], int(bool(found)))
            self.assertEqual(result['extra_bonds'], 0)
            self.assertEqual(result['correct_bonds'], 0)

    def test_invalid_elements_do_not_match(self):
        from training.long_graphs.graph_metrics import score

        target = dict(coords=[[0, 0], [1, 1]], symbols=['C', '???'])
        pred = dict(chartok_coords=target, edges=[[0, 1], [1, 0]])
        result = score(target, [[0, 1, 1]], pred, 64)
        self.assertEqual(result['aligned'], 1)
        self.assertEqual(result['extra_bonds'], 1)
        self.assertEqual(result['extra_aligned_bonds'], 0)
        self.assertEqual(result['same_count'], 1)
        self.assertEqual(result['same_composition'], 0)
        pred['edges'] = []
        with self.assertRaises(ValueError):
            score(target, [], pred, 64)


class EmbeddingTest(unittest.TestCase):
    def test_batch_matches_individual_decoding(self):
        from types import SimpleNamespace
        from utils.MolNexTR.components import TransformerDecoderAR

        args = SimpleNamespace(encoder_dim=16, dec_hidden_size=16, enc_pos_emb=False,
                               dec_num_layers=1, dec_attn_heads=2, hidden_dropout=0.,
                               attn_dropout=0., max_relative_positions=0)
        decoder = TransformerDecoderAR(args, range(16)).eval()
        tokens = torch.tensor([[[1], [2]], [[3], [4]], [[5], [6]]])
        individual = torch.cat([decoder.dec_embedding(row[None])[0] for row in tokens])
        args.batch_invariant_embedding = True
        full, mask = decoder.dec_embedding(tokens)
        self.assertEqual(mask.shape, (3, 1, 2))
        torch.testing.assert_close(full, individual)
        torch.testing.assert_close(decoder.dec_embedding(tokens.flip(0))[0], full.flip(0))
        torch.testing.assert_close(decoder.dec_embedding(tokens[:, 1:])[0], full[:, 1:])


class PatchTest(unittest.TestCase):
    def test_expansion_preserves_native_grid(self):
        from utils.MolNexTR.models.transformers import PatchEmbed

        patch = PatchEmbed(img_size=32, patch_size=4, embed_dim=16)
        image = torch.randn(2, 3, 96, 96)
        native, h, w = patch(image[:, :, 1::3, 1::3])
        patch.expand_resolution(3)
        actual, rows, columns = patch(image)
        self.assertEqual((h, w), (rows, columns))
        torch.testing.assert_close(native, actual)
        actual.square().mean().backward()
        self.assertGreater(patch.proj.weight.grad[:, :, ::3, ::3].abs().sum(), 0)

    def test_even_scale_is_rejected(self):
        from utils.MolNexTR.models.transformers import PatchEmbed

        with self.assertRaises(ValueError):
            PatchEmbed().expand_resolution(2)


class ReplayTest(unittest.TestCase):
    def test_markush_rejects_misaligned_edges(self):
        from rdkit import Chem
        from training.long_graphs.markush import aligned

        mol = Chem.MolFromSmiles('[1*]CO')
        row = dict(node_coords='[[0.1,0.2],[0.3,0.4],[0.5,0.6]]', edges='[[0,1,1],[1,2,1]]')
        self.assertTrue(aligned(row, mol))
        self.assertFalse(aligned(dict(row, edges='[[0,2,1],[1,2,1]]'), mol))
        self.assertFalse(aligned(dict(row, edges='[[0,1,1],[0,1,1]]'), mol))
        self.assertFalse(aligned(dict(row, node_coords='[[0.1,0.2]]'), mol))
        self.assertFalse(aligned(dict(row, edges='[[0,1,1],[1,2,2]]'), mol))

    def test_aromatic_labels_keep_atom_order_and_substituents(self):
        import json
        from rdkit import Chem
        from training.long_graphs.markush import aromatic_bonds

        smiles = '[3*]C1=CC=CC=C1C(=O)N'
        mol = Chem.MolFromSmiles(smiles)
        edges = [[0, 1, 1], [1, 2, 2], [2, 3, 1], [6, 1, 1], [6, 7, 1], [7, 8, 2]]
        row = dict(SMILES=smiles, edges=json.dumps(edges))
        result = aromatic_bonds(row, mol)
        self.assertEqual(json.loads(result['edges']), [[0, 1, 1], [1, 2, 4], [2, 3, 4],
                                                     [6, 1, 4], [6, 7, 1], [7, 8, 2]])
        self.assertEqual(result['SMILES'], smiles)
        self.assertEqual(aromatic_bonds(result, mol), result)
        self.assertEqual(json.loads(row['edges']), edges)

    def test_stereo_requires_a_directed_bond_from_the_center(self):
        from rdkit import Chem
        from training.long_graphs.markush import aligned

        mol = Chem.MolFromSmiles('[1*][C@H](O)C')
        row = dict(node_coords='[[0.1,0.2],[0.3,0.4],[0.5,0.6],[0.6,0.2]]',
                   edges='[[0,1,1],[1,2,1],[1,3,1]]')
        self.assertFalse(aligned(row, mol))
        self.assertFalse(aligned(dict(row, edges='[[0,1,5],[1,2,1],[1,3,1]]'), mol))
        self.assertTrue(aligned(dict(row, edges='[[1,0,5],[1,2,1],[1,3,1]]'), mol))


class BondReplayTest(unittest.TestCase):
    def test_excludes_padding_and_self_edges(self):
        from utils.MolNexTR.components import GraphPredictor
        from training.long_graphs.finetune import bond_logits

        head = GraphPredictor(8).eval()
        hidden = torch.randn(2, 11, 8)
        indices = [torch.tensor([3, 6, 10]), torch.tensor([3, 8])]
        combined = bond_logits(head, hidden, indices)
        single = [bond_logits(head, item[None], [index]) for item, index in zip(hidden, indices)]
        self.assertEqual(combined.shape, (8, 7))
        torch.testing.assert_close(combined, torch.cat(single))

    def test_wrong_wedge_direction_increases_loss(self):
        from training.long_graphs.finetune import bond_loss

        logits = torch.zeros(2, 7)
        logits[0, 5] = logits[1, 6] = 10
        reference = (logits / 2).softmax(-1)
        self.assertLess(abs(bond_loss(logits, reference).item()), 1e-5)
        self.assertGreater(bond_loss(logits.flip(0), reference), 1)
        self.assertEqual(bond_loss(logits[:0], reference[:0]), 0)


class GraphOracleTest(unittest.TestCase):
    def test_permutation_preserves_pairs_and_syntax(self):
        from training.long_graphs.oracle import permute_points

        labels = torch.tensor([[1, 7, 10, 20, 8, 9, 11, 21, 2, 0]])
        refs = [(labels[0], torch.tensor([3, 7]), None)]
        result = permute_points(labels, refs, torch.Generator().manual_seed(1))
        self.assertEqual(result.tolist(), [[1, 7, 11, 21, 8, 9, 10, 20, 2, 0]])
        self.assertEqual(labels[0, 2].item(), 10)

    def test_bonds_count_once_by_sequence_distance(self):
        from training.long_graphs.oracle import compare

        edges = torch.zeros(12, 12, dtype=torch.long)
        edges[0, 1], edges[1, 0] = 5, 6
        edges[0, 11] = edges[11, 0] = 1
        predicted = edges.T.clone()
        predicted[0, 10] = predicted[10, 0] = 1
        counts = compare(edges.numpy(), predicted.tolist())
        self.assertEqual(counts['next_incorrect'], 1)
        self.assertEqual(counts['branch_extra'], 1)
        self.assertEqual(counts['far'], 1)
        self.assertEqual(counts['far_incorrect'], 0)
        self.assertEqual(counts['matrix_exact'], 0)

    def test_revisits_span_quarters(self):
        from training.long_graphs.graph_metrics import revisits

        counts = revisits([[0, 0], [0, 1], [1, 0], [0.001, 0.001]], 64)
        self.assertEqual(counts['revisits'], 1)
        self.assertEqual(counts['revisits_q4'], 1)
        self.assertEqual(revisits([], 64)['revisits'], 0)

    def test_repeated_span_requires_matching_symbols_and_disjoint_ranges(self):
        from training.long_graphs.consistency import repeated_span

        sequence = dict(coords=[[0, 0]] * 5, symbols=list('CCCCC'))
        self.assertEqual(repeated_span(sequence, 64), dict(first=0, second=2, length=2))
        sequence['symbols'] = list('CNOCN')
        self.assertEqual(repeated_span(sequence, 64), dict(first=0, second=3, length=2))
        sequence['symbols'] = list('CNOFS')
        self.assertIsNone(repeated_span(sequence, 64))

    def test_rotation_preserves_directed_edges(self):
        from training.long_graphs.consistency import compare

        original = dict(chartok_coords=dict(coords=[[0, 0], [1, 0]], symbols=['N', 'C']),
                        edges=[[0, 5], [6, 0]])
        rotated = dict(chartok_coords=dict(coords=[[0, 0], [0, 1]], symbols=['C', 'N']),
                       edges=[[0, 6], [5, 0]])
        counts = compare(original, rotated, 1, 64)
        self.assertEqual(counts['correct_bonds'], 1)
        self.assertEqual(counts['fully_aligned'], 1)
        self.assertEqual(original['chartok_coords']['coords'], [[0, 0], [1, 0]])
