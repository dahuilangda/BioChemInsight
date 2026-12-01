import json
from types import SimpleNamespace

import pytest

pytest.importorskip("glyph")

import predict_markush_pilot


@pytest.fixture
def prediction_run(tmp_path, monkeypatch):
    class Predictor:
        def __init__(self, **kwargs):
            pass

        def predict_many(self, paths, batch_size):
            return [SimpleNamespace(cxsmiles="CC") for _ in paths]

    monkeypatch.setattr(predict_markush_pilot, "MarkushPredictor", Predictor)
    panel = tmp_path / "panel.jsonl"
    image = tmp_path / "image.png"
    output = tmp_path / "predictions.jsonl"
    adapter = tmp_path / "adapter"
    base = tmp_path / "base"
    adapter.mkdir()
    base.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    (base / "model.safetensors").write_bytes(b"base")
    image.write_bytes(b"image")
    panel.write_text(json.dumps({"id": 1, "image": image.name}) + "\n")
    args = panel, tmp_path, adapter, base, output
    return args, image


def test_completed_cache_requires_unchanged_images(prediction_run, monkeypatch):
    args, image = prediction_run
    predict_markush_pilot.predict_panel(*args)

    def unexpected_model(**kwargs):
        pytest.fail("Cache reuse loaded a model")

    monkeypatch.setattr(predict_markush_pilot, "MarkushPredictor", unexpected_model)
    predict_markush_pilot.predict_panel(*args)
    image.write_bytes(b"changed image")
    with pytest.raises(ValueError, match="evaluation prefix"):
        predict_markush_pilot.predict_panel(*args)


def test_resume_discards_only_incomplete_row(prediction_run):
    args, image = prediction_run
    panel, _, _, _, output = args
    with panel.open("a") as stream:
        stream.write(json.dumps({"id": 2, "image": image.name}) + "\n")
    predict_markush_pilot.predict_panel(*args)
    first, second = output.read_bytes().splitlines(keepends=True)
    output.with_suffix(".sources.json").unlink()
    kept = json.loads(first)
    kept["prediction"] = "CO"
    first = (json.dumps(kept) + "\n").encode()
    output.write_bytes(first + second[:10])

    predict_markush_pilot.predict_panel(*args)

    assert output.read_bytes() == first + second
