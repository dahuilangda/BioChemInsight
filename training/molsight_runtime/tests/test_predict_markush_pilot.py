import json
from types import SimpleNamespace

import pytest

pytest.importorskip("glyph")

import predict_markush_pilot


def test_completed_cache_requires_unchanged_images(tmp_path, monkeypatch):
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
    predict_markush_pilot.predict_panel(*args)

    def unexpected_model(**kwargs):
        pytest.fail("Cache reuse loaded a model")

    monkeypatch.setattr(predict_markush_pilot, "MarkushPredictor", unexpected_model)
    predict_markush_pilot.predict_panel(*args)
    image.write_bytes(b"changed image")
    with pytest.raises(ValueError, match="evaluation prefix"):
        predict_markush_pilot.predict_panel(*args)
