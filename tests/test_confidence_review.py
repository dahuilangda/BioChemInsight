from types import SimpleNamespace

import numpy as np

from utils.MolNexTR.model import LONG_GRAPH_ATOMS, is_long_graph, long_graph_issue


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
    from utils.MolNexTR.model import MolnextrModel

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
