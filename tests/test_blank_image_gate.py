import numpy as np
import torch

from utils.MolNexTR.model import BLANK_IMAGE_ISSUE, MolnextrModel, has_ink


def test_ink_needs_a_contrast_against_the_page():
    rng = np.random.default_rng(0)
    scan = np.clip(236 + rng.normal(0, 10, (120, 90, 3)), 0, 255).astype(np.uint8)
    ruled = scan.copy()
    ruled[30:70, 45] = 120
    faint = np.full((40, 50, 3), 255, dtype=np.uint8)
    faint[10:30, 20] = (255, 255, 170)
    assert not has_ink(np.full((300, 300, 3), 255, dtype=np.uint8))
    assert not has_ink(np.zeros((30, 30, 3), dtype=np.uint8))
    assert not has_ink(scan)
    assert has_ink(ruled) and has_ink(faint)
    float_page = np.ones((30, 30, 3), dtype=np.float32)
    assert not has_ink(float_page)
    float_page[10:20, 10:20] = 0.0
    assert has_ink(float_page)


class Decoder:
    compute_confidence = False
    decoder = {}

    def __init__(self):
        self.calls = 0

    def decode(self, features, hiddens, **options):
        self.calls += 1
        return [{"chartok_coords": {"symbols": ["C", "C"], "coords": [[0.1, 0.1], [0.2, 0.2]],
                                    "atom_scores": [0.9, 0.9]},
                 "edges": [[0, 1], [1, 0]], "edge_scores": {(0, 1): 0.8}, "decode_atom_count": 2}
                for _ in features]


class Head:
    view_replacement = None

    def __init__(self):
        self.scored = []

    def score(self, statistics, page_type=None):
        self.scored.append(statistics)
        return 0.9

    def reviews(self, score):
        return False


def test_an_image_without_ink_decodes_to_nothing_and_is_never_scored():
    model = MolnextrModel.__new__(MolnextrModel)
    model.device = torch.device("cpu")
    model.decoder = Decoder()
    model.confidence = Head()
    model.tokenizer = {"chartok_coords": None}
    model.stereo_head = None
    model.transform = lambda image, keypoints: {"image": torch.zeros(3, 4, 4)}
    model.preprocess_long_edge = 512
    model.max_inference_batch_size = 16
    model.encoder = lambda images: (images, images)
    model._graph_results = lambda items, batch_images, return_confidence: (
        ["CC"] * len(items), ["block"] * len(items), [""] * len(items), [[] for _ in items])
    white = np.full((300, 300, 3), 255, dtype=np.uint8)
    ruled = white.copy()
    ruled[100:200, 150] = 0
    outputs = model.predict_images([white, ruled, np.zeros((30, 30, 3), dtype=np.uint8)],
                                   return_atoms_bonds=True, return_confidence=True, return_statistics=True)
    assert model.decoder.calls == 1
    assert [(item["predicted_smiles"], item["predicted_molfile"], item["confidence"], item.get("decode_atom_count"))
            for item in outputs] == [("", "", 0.0, 0), ("CC", "block", 0.9, None), ("", "", 0.0, 0)]
    assert outputs[0]["quality_issues"] == outputs[2]["quality_issues"] == [BLANK_IMAGE_ISSUE]
    assert "quality_issues" not in outputs[1] and len(outputs[1]["atom_sets"]) == 2
    assert not any({"view_replacement", "decode_statistics", "draft_molblock", "atom_sets"} & set(item)
                   for item in (outputs[0], outputs[2]))
    assert len(model.confidence.scored) == 1
