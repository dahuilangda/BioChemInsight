import json
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from utils.MolNexTR.confidence import (
    STATISTICS,
    DecodeConfidence,
    decode_statistics,
    pose_matrix,
    graph_statistics,
    is_label,
    logit,
    view_to_page,
    rotate_page,
    rotation_matrix,
    same_structure,
    sigmoid,
    to_atom_box,
    token_category,
    token_statistics,
)
from utils.MolNexTR.dataset import get_transforms
from utils.MolNexTR.image_pose import transform_with_pose
from utils.MolNexTR.tokenization import EOS_ID, UNK_ID

TOKENS = {5: "C", 6: "N", 7: "O", 20: "=", 21: "(", 22: ")", 23: "-", 24: "[", 25: "]", 26: "*"}
NETWORK_KEYS = ("center", "scale", "hidden", "weight", "bias", "view_center", "view_scale", "view_hidden",
                "view_weight", "view_bias")


def tokenizer():
    return SimpleNamespace(offset=100, maxx=64, maxy=64, itos=TOKENS)


@pytest.mark.parametrize(("token", "category"), [
    (EOS_ID, None), (5, "symbol"), (26, "symbol"), (24, "symbol"), (UNK_ID, "symbol"),
    (100, "coord"), (163, "coord"), (227, "coord"), (20, "syntax"), (21, "syntax"),
])
def test_tokens_split_into_symbols_syntax_and_coordinates(token, category):
    assert token_category(token, tokenizer()) == category


def test_token_statistics_report_each_category_and_the_token_margins():
    stats = token_statistics([5, 100, 20, 6, 227, EOS_ID], [0.9, 0.99, 0.4, 0.95, 0.8, 1.0],
                             [0.05, 0.005, 0.5, 0.02, 0.1, 0.0], [0.2, 0.02, 1.1, 0.1, 0.4, 0.0],
                             tokenizer())
    assert (stats["symbol_n"], stats["syntax_n"], stats["coord_n"]) == (2, 1, 2)
    assert stats["symbol_min"] == pytest.approx(0.9)
    assert stats["coord_min"] == pytest.approx(0.8)
    assert stats["symbol_low90"] == 0 and stats["syntax_low90"] == 1
    assert stats["margin_min"] == pytest.approx(0.4 - 0.5)
    assert stats["margin_mean"] == pytest.approx((0.85 + 0.93 - 0.1) / 3)
    assert stats["entropy_max"] == pytest.approx(1.1)


def test_statistics_report_every_feature_and_default_to_certain_when_empty():
    stats = token_statistics([100, 101], [0.9, 0.8], [0.05, 0.1], [0.1, 0.2], tokenizer())
    assert set(stats) == set(STATISTICS[:22])
    assert (stats["symbol_n"], stats["symbol_min"], stats["symbol_mean"], stats["symbol_q10"]) == (0, 1.0, 1.0, 1.0)
    assert (stats["margin_min"], stats["margin_mean"], stats["entropy_max"], stats["entropy_mean"]) == (1.0, 1.0, 0.0, 0.0)
    assert set(bare := decode_statistics({"chartok_coords": {}}, "C", [], tokenizer())) == set(STATISTICS)
    assert bare["labels"] == 0


@pytest.mark.parametrize(("symbol", "label"), [
    ("[X]", True), ("[R2]", True), ("[Me]", True), ("[CO2H]", True), ("[ClO4-]", True), ("[NHR1a]", True), ("*", True),
    ("[C@@H]", False), ("[n+]", False), ("C", False), ("c", False), ("[W]", False), ("[13C]", False), ("[NH]", False),
])
def test_printed_labels_are_symbols_that_are_not_atoms(symbol, label):
    assert is_label(symbol) is label


def test_decode_statistics_count_the_printed_labels_kept_by_the_decode():
    stats = decode_statistics({"chartok_coords": {"symbols": ["C", "[R1]", "c", "[Me]", "*", "[n+]"]}}, "", [], tokenizer())
    assert stats["labels"] == 3


def test_graph_statistics_count_validity_and_attachments():
    stats = graph_statistics("C[*]C", ["note"], [0.9, 0.5, 0.8], [0.99, 0.7])
    assert (stats["n_atoms"], stats["n_bonds"], stats["issue_n"]) == (3, 2, 1)
    assert (stats["valid"], stats["dummies"], stats["charged"]) == (1, 1, 0)
    assert stats["atom_min"] == pytest.approx(0.5) and stats["bond_mean"] == pytest.approx(0.845)
    bare = graph_statistics("C1CC", [], [], [])
    assert bare["valid"] == 0 and (bare["atom_min"], bare["atom_q25"], bare["bond_mean"]) == (1.0, 1.0, 1.0)
    assert set(bare) == set(STATISTICS[23:])


def test_rotated_page_keeps_the_drawing_and_fills_the_corners_with_white():
    image = np.full((200, 300, 3), 255, dtype=np.uint8)
    image[80:120, 140:160] = 0
    turned = rotate_page(image, 17)
    assert turned.shape == (361, 361, 3)
    assert turned[0, 0].tolist() == [255, 255, 255] and turned[-1, -1].tolist() == [255, 255, 255]
    dark = np.argwhere((turned < 64).all(axis=-1))
    assert 0 < dark[:, 0].min() < dark[:, 0].max() < 361 and 0 < dark[:, 1].min() < dark[:, 1].max() < 361
    assert 400 < len(dark) < 900


@pytest.mark.parametrize(("first", "second", "same"), [
    ("CCO", "OCC", True), ("CCO", "C(C)O", True), ("CCO", "CCN", False), ("", "CCO", False),
    ("C", "not a smiles", False), ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", False),
])
def test_structure_agreement_ignores_the_spelling(first, second, same):
    assert same_structure(first, second) is same


@pytest.mark.parametrize(("score", "value"), [(0.0, -13.815510557964274), (1.0, 13.815510557964274), (0.5, 0.0)])
def test_logit_stays_finite_at_the_ends(score, value):
    assert logit(score) == pytest.approx(value)


@pytest.mark.parametrize(("value", "expected"), [(800.0, 1.0), (-800.0, 0.0), (0.0, 0.5)])
def test_sigmoid_stays_finite_for_extreme_inputs(value, expected):
    assert sigmoid(value) == pytest.approx(expected)


def network(**overrides):
    spec = {"center": [0.5, 0.0], "scale": [0.25, 1.0], "hidden": [], "weight": [2.0, 0.0], "bias": 0.0,
            "view_center": [0.0] * 5, "view_scale": [1.0] * 5, "view_hidden": [],
            "view_weight": [1.0, 2.0, 1.0, 2.0, -3.0], "view_bias": 0.5}
    spec.update(overrides)
    return spec


def payload(checkpoint, **overrides):
    shared = {key: value for key, value in overrides.items() if key in NETWORK_KEYS}
    return {
        "base_checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "features": ["symbol_min", "labels"], "view_angles": [17.0, -31.0], "view_below": 0.9,
        "complete": network(**shared), "labelled": network(**shared),
        **{key: value for key, value in overrides.items() if key not in NETWORK_KEYS},
    }


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.pth"
    path.write_bytes(b"checkpoint-bytes")
    return path


def test_head_loads_only_for_its_own_checkpoint(tmp_path, checkpoint):
    path = tmp_path / "head.json"
    path.write_text(json.dumps(payload(checkpoint)))
    assert DecodeConfidence.load(path, checkpoint).view_below == 0.9
    path.write_text(json.dumps(payload(checkpoint, base_checkpoint_sha256="0" * 64)))
    with pytest.raises(ValueError, match="Confidence head base checkpoint does not match"):
        DecodeConfidence.load(path, checkpoint)
    path.write_text(json.dumps(payload(checkpoint, features=["symbol_min", "not_a_statistic"])))
    with pytest.raises(ValueError, match="Confidence head uses unknown statistics"):
        DecodeConfidence.load(path, checkpoint)
    path.write_text(json.dumps(payload(checkpoint, features=["dummies", "not_a_statistic"])))
    with pytest.raises(ValueError, match="Confidence head uses unknown statistics"):
        DecodeConfidence.load(path, checkpoint)
    path.write_text(json.dumps(payload(checkpoint, features=["symbol_min", "dummies"])))
    with pytest.raises(ValueError, match="Confidence head needs the labels statistic"):
        DecodeConfidence.load(path, checkpoint)
    path.write_text(json.dumps([payload(checkpoint)]) + "\n")
    with pytest.raises(ValueError, match="Confidence head is malformed"):
        DecodeConfidence.load(path, checkpoint)


@pytest.mark.parametrize("override", [
    {"weight": [1.0]}, {"center": [0.0]}, {"scale": [1.0, 1.0, 1.0]}, {"bias": None}, {"hidden": [[[1.0]]]},
    {"features": ["symbol_min"]}, {"features": [["labels"]]}, {"features": "labels"}, {"features": None},
    {"scale": [0.0, 1.0]}, {"scale": [-0.25, 1.0]}, {"weight": [1.0, float("nan")]}, {"bias": float("inf")},
    {"view_weight": [1.0, 2.0, 1.0]}, {"view_center": [0.0] * 4}, {"view_scale": [1.0, 0.0, 1.0, 1.0, 1.0]},
    {"view_weight": [1.0, float("nan"), 1.0, 1.0, 1.0]}, {"view_bias": "zero"},
    {"view_angles": [17.0, "fast"]}, {"view_angles": [float("inf")]}, {"view_below": 1.5}, {"view_below": float("nan")},
    {"long_graph": {"weight": [1.0], "bias": 0.0}}, {"long_graph": {"weight": [1.0, float("nan")], "bias": 0.0}},
    {"long_graph": {"weight": [1.0, -0.1]}}, {"long_graph": {"weight": [1.0, -0.1], "bias": "zero"}}, {"long_graph": 0.9},
])
def test_malformed_heads_are_rejected_before_scoring(checkpoint, override):
    with pytest.raises(ValueError, match="Confidence head"):
        DecodeConfidence(payload(checkpoint, **override))


def test_step_statistics_must_line_up_with_the_tokens():
    with pytest.raises(ValueError):
        token_statistics([5, 100, 20], [0.9, 0.99], [0.05, 0.005, 0.5], [0.2, 0.02, 1.1], tokenizer())


@pytest.mark.parametrize("key", ["features", "view_below", "center", "view_bias", "labelled"])
def test_missing_head_entries_name_the_entry(checkpoint, key):
    head = payload(checkpoint)
    if key == "labelled":
        del head[key]
    elif key in NETWORK_KEYS:
        for name in ("complete", "labelled"):
            del head[name][key]
    else:
        del head[key]
    with pytest.raises(ValueError, match="Confidence head is missing " + key):
        DecodeConfidence(head)


def test_head_score_matches_the_fitted_model(tmp_path, checkpoint):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 2))
    y = (x[:, 0] - 0.5 * x[:, 1] + 0.3 * rng.normal(size=400) > 0).astype(int)
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(max_iter=2000).fit(scaler.transform(x), y)
    head = DecodeConfidence(payload(checkpoint, center=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                                    weight=model.coef_[0].tolist(), bias=float(model.intercept_[0])))
    for row in x[:50]:
        stats = dict(zip(("symbol_min", "labels"), row.tolist()))
        assert head.score(stats) == pytest.approx(model.predict_proba(scaler.transform(row[None]))[0, 1])


def test_hidden_layers_are_applied_before_the_output(checkpoint):
    head = DecodeConfidence(payload(checkpoint, hidden=[[[[2.0, 0.0], [0.0, 2.0]], [0.1, -0.1]]],
                                   weight=[0.5, 0.25], bias=0.0))
    hidden = np.tanh(np.array([-0.8, 0.5]) @ np.array([[2.0, 0.0], [0.0, 2.0]]).T + [0.1, -0.1])
    expected = 1.0 / (1.0 + np.exp(-float(hidden @ [0.5, 0.25])))
    assert head.score({"symbol_min": 0.3, "labels": 0.5}) == pytest.approx(expected)


def test_each_page_type_reads_its_own_network(checkpoint):
    head = DecodeConfidence(payload(checkpoint, labelled=network(weight=[4.0, 0.0])))
    stats = {"symbol_min": 0.6, "labels": 0.0}
    assert head.page_type(stats) == "complete"
    assert head.score(stats) == pytest.approx(1.0 / (1.0 + np.exp(-0.8)))
    stats["labels"] = 2.0
    assert head.page_type(stats) == "labelled"
    assert head.score(stats) == pytest.approx(1.0 / (1.0 + np.exp(-1.6)))
    assert head.score(stats, "complete") == pytest.approx(1.0 / (1.0 + np.exp(-0.8)))


def test_long_graphs_are_rescored_by_their_length_and_the_first_estimate(checkpoint):
    plain = DecodeConfidence(payload(checkpoint))
    assert plain.long_score(0.9999, 200) == 0.9999
    head = DecodeConfidence(payload(checkpoint, long_graph={"weight": [1.2906, -0.0376], "bias": -2.2763}))
    for score, atoms in ((0.9999, 150), (0.9999, 290), (0.9917, 280), (0.6, 140)):
        expected = sigmoid(1.2906 * logit(score) - 0.0376 * atoms - 2.2763)
        assert head.long_score(score, atoms) == pytest.approx(expected)
    assert head.long_score(0.9999, 150) > 0.92 > head.long_score(0.9999, 290)


def test_head_reviews_only_below_its_threshold(checkpoint):
    head = DecodeConfidence(payload(checkpoint))
    assert head.reviews(0.5) and not head.reviews(0.95)
    assert not DecodeConfidence(payload(checkpoint, view_angles=[])).reviews(0.1)


def test_rescoring_agrees_with_the_stage_two_regression(checkpoint):
    model = LogisticRegression(max_iter=2000).fit(
        [[-1.0, 0.5, 1.0, 2.0, 0.0], [1.0, -0.5, 0.0, -2.0, 1.0], [0.2, 0.1, 1.0, 0.3, 0.0],
         [-0.4, -0.3, 0.0, 2.5, 1.0], [1.5, 1.2, 1.0, 1.1, 0.0], [-1.5, -1.2, 0.0, -1.1, 1.0]],
        [0, 0, 1, 0, 1, 0])
    values = [logit(0.4), logit(0.7), 1.0, logit(0.2), 0.0]
    head = DecodeConfidence(payload(checkpoint, view_weight=model.coef_[0].tolist(),
                                    view_bias=float(model.intercept_[0])))
    expected = model.predict_proba([values])[0, 1]
    assert head.rescore(0.4, [(0.7, True), (0.2, False)], "complete") == pytest.approx(expected)
    assert head.rescore(0.4, [(0.7, True), (0.2, False)], "labelled") == pytest.approx(expected)


def test_rescoring_needs_one_reading_per_view_angle(checkpoint):
    head = DecodeConfidence(payload(checkpoint))
    with pytest.raises(ValueError, match="one reading per view angle"):
        head.rescore(0.4, [(0.7, True)], "complete")
    with pytest.raises(ValueError, match="one reading per view angle"):
        DecodeConfidence(payload(checkpoint, view_angles=[])).rescore(0.4, [], "complete")


def test_rescoring_accepts_failed_views(checkpoint):
    head = DecodeConfidence(payload(checkpoint))
    failed = head.rescore(0.0, [(0.0, False), (0.0, False)], "complete")
    passed = head.rescore(1.0, [(1.0, True), (1.0, True)], "complete")
    assert 0.0 <= failed < 0.5 < passed <= 1.0


@pytest.mark.parametrize("angle", [17, -31, 90])
def test_rotation_matrix_carries_page_pixels_onto_the_rotated_copy(angle):
    image = np.full((200, 300, 3), 255, dtype=np.uint8)
    image[118:123, 38:43] = 0
    turned = rotate_page(image, angle)
    y, x = np.argwhere((turned < 32).all(axis=-1)).mean(axis=0)
    moved = rotation_matrix(image.shape, angle) @ np.array([40.0, 120.0, 1.0])
    assert moved.tolist() == pytest.approx([x, y], abs=0.6)


def test_view_to_page_undo_the_rotation_and_both_resizes():
    transform = get_transforms(384, 384, augment=False)
    image = np.full((200, 300, 3), 255, dtype=np.uint8)
    image[60:150, 110:250] = 0
    turned = rotate_page(image, 17)
    _, page = transform_with_pose(transform, image, image.shape[:2])
    _, view = transform_with_pose(transform, turned, turned.shape[:2])

    def normalized(pixels, pose):
        matrix = np.asarray(pose["normalized_to_pixels"], dtype=float)
        return np.linalg.solve(matrix[:, :2], (pixels - matrix[:, 2]).T).T

    markers = np.argwhere((image < 64).all(axis=-1))[::137].astype(float)[:, ::-1]
    moved = (rotation_matrix(image.shape, 17) @ np.concatenate((markers, np.ones((len(markers), 1))), axis=1).T).T
    mapped = view_to_page(normalized(moved, view), pose_matrix(page), pose_matrix(view), rotation_matrix(image.shape, 17))
    assert np.abs(mapped - normalized(markers, page)).max() < 1e-9


def test_atom_box_coordinates_span_the_unit_square_on_every_axis():
    points = np.array([[0.3, -0.2], [1.1, 0.4], [0.7, 0.9], [0.5, 0.5]])
    boxed = to_atom_box(points)
    assert boxed.min(axis=0).tolist() == [0.0, 0.0] and boxed.max(axis=0).tolist() == [1.0, 1.0]
    assert boxed[3].tolist() == pytest.approx([0.25, 7 / 11])
    assert to_atom_box([[0.4, 0.2], [0.4, 0.9]]).tolist() == [[0.0, 0.0], [0.0, 1.0]]
    assert to_atom_box([[0.4, 0.2]]).tolist() == [[0.0, 0.0]]


@pytest.mark.parametrize(("score", "readings", "replaced"), [
    (0.2, ["CCN", "OCC", "C(C)O"], True),
    (0.49, ["", "OCC", "OCC"], True),
    (0.49, ["CCO", "", "OCC"], False),
    (0.5, ["CCO", "OCC", "OCC"], False),
    (0.2, ["CCO", "C(C)O", "OCC"], False),
    (0.2, ["CCO", "CCN", "OCC"], False),
    (0.2, ["CCO", "", "CCN"], False),
])
def test_agreeing_views_replace_a_low_scoring_reading_that_differs(checkpoint, score, readings, replaced):
    head = DecodeConfidence(payload(checkpoint, view_replacement={"below": 0.5, "confidence": 0.56}))
    assert head.replaces(score, readings) is replaced
    assert DecodeConfidence(payload(checkpoint)).replaces(score, readings) is False


@pytest.mark.parametrize("replacement", [
    {}, "0.5", {"below": 0.5}, {"below": 0.5, "confidence": "half"}, {"below": -0.1, "confidence": 0.5},
    {"below": 1.5, "confidence": 0.5}, {"below": 0.5, "confidence": float("nan")}, {"below": None, "confidence": 0.5},
])
def test_a_malformed_view_replacement_is_rejected(checkpoint, replacement):
    with pytest.raises(ValueError, match="Confidence head is malformed"):
        DecodeConfidence(payload(checkpoint, view_replacement=replacement))
