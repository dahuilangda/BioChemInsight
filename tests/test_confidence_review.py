from types import SimpleNamespace

import numpy as np
import torch

from utils.MolNexTR.model import LONG_GRAPH_ATOMS, is_long_graph, long_graph_issue, MolnextrModel


class Head:
    view_angles = (17.0, -31.0)

    def reviews(self, score):
        return True

    def page_type(self, stats):
        return 'complete'

    def score(self, stats, page_type=None):
        return 0.5

    def rescore(self, score, views, page_type):
        return 0.9

    def replaces(self, score, readings):
        return False

    def long_score(self, score, atoms):
        return score / 2 if atoms > 128 else score


def prediction(atoms):
    return {'decode_atom_count': atoms, 'chartok_coords': {'symbols': ['C'] * atoms, 'coords': [[.5, .5]] * atoms},
            'edges': [[0] * atoms for _ in range(atoms)], 'edge_scores': {}}


def confidences(atoms):
    calls = []

    def read(images, **options):
        calls.append(options)
        return [{'predicted_smiles': 'C', 'decode_statistics': {}}]

    stub = SimpleNamespace(confidence=Head(), tokenizer={'chartok_coords': None}, predict_images=read)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    return MolnextrModel._confidences(stub, [prediction(atoms)], ['C'], [[]], [image], [image])[0], calls


def test_a_long_graph_is_not_read_again_from_rotated_copies():
    (score, statistics, replacement), calls = confidences(LONG_GRAPH_ATOMS + 1)
    assert score == 0.25 and statistics is not None and replacement is None and not calls
    (score, statistics, replacement), calls = confidences(LONG_GRAPH_ATOMS)
    assert score == 0.9 and replacement is None and len(calls) == 2
    assert all(options['return_image_pose'] and options['return_graph'] and not options['review'] for options in calls)


def test_the_long_graph_boundary_is_shared_by_the_check_and_the_review():
    assert not is_long_graph(prediction(LONG_GRAPH_ATOMS)) and is_long_graph(prediction(LONG_GRAPH_ATOMS + 1))
    assert long_graph_issue(prediction(LONG_GRAPH_ATOMS + 1), '') == 'molnextr_invalid_long_graph'
    assert long_graph_issue(prediction(LONG_GRAPH_ATOMS), '') is None


def test_a_heads_decode_that_fails_to_convert_is_read_again_by_the_base_decoder():
    calls = []

    def decode(features, hiddens, **options):
        assert torch.is_inference_mode_enabled()
        calls.append((features.tolist(), [hidden.tolist() for hidden in hiddens], options))
        return [{'decode_quality_issue': 'molnextr_decode_missing_eos'}, {'edges': [[0]]}][:len(features)] if len(features) > 1 \
            else [{'edges': [[0]]}]

    def convert(items, batch_images, return_confidence):
        assert [index for index, _ in items] == [1]
        return ['CC'], ['block'], [''], [['note']]

    stub = SimpleNamespace(decoder=SimpleNamespace(decode=decode), _graph_results=convert)
    features = np.arange(12.0).reshape(4, 3, 1)
    hiddens = (np.zeros((4, 2, 1)), np.ones((4, 2, 1)))
    recovered = MolnextrModel._decode_without_heads(stub, [(3, object()), (1, object())], features, hiddens, [], False, False)
    assert recovered == {1: ({'edges': [[0]]}, 'CC', 'block', ['note'])}
    rows, levels, options = calls[0]
    assert rows == [features[3].tolist(), features[1].tolist()] and levels[1] == [hiddens[1][3].tolist(), hiddens[1][1].tolist()]
    assert options == dict(unique_pose_cells=False, compute_confidence=False, heads=False)
    stub._graph_results = lambda *args: ([''], [''], ['molnextr_invalid_graph_smiles'], [[]])
    assert MolnextrModel._decode_without_heads(stub, [(1, object())], features, hiddens, [], False, False) == {}
    stub.decoder.decode = lambda *args, **options: [{'decode_quality_issue': 'molnextr_decode_missing_eos'}]
    assert MolnextrModel._decode_without_heads(stub, [(1, object())], features, hiddens, [], False, False) == {}
