from types import SimpleNamespace

import pytest
import requests

from services import structure_api
from utils import molsight_service, structure_recognition


def test_api_uses_configured_recognition_service(tmp_path, monkeypatch):
    crop = tmp_path / "crop.png"
    crop.write_bytes(b"source crop")
    expected = {"smiles": "CCO", "ok": True, "error": None}

    def post(url, *, files, timeout):
        assert url == "http://recognition/recognize"
        assert files["file"][1].read() == b"source crop"
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: expected)

    monkeypatch.setattr(structure_api, "STRUCTURE_RECOGNITION_URL", "http://recognition/recognize")
    monkeypatch.setattr(requests, "post", post)

    assert structure_api._recognize_file(str(crop)) == expected


@pytest.mark.parametrize("primary", [
    {"smiles": "", "ok": False, "error": "recognition_failed"},
    {"smiles": "C1", "ok": True, "error": None},
])
def test_api_preserves_recovery_when_primary_has_no_valid_graph(tmp_path, monkeypatch, primary):
    crop = tmp_path / "crop.png"
    crop.touch()
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: primary)

    monkeypatch.setattr(structure_api, "STRUCTURE_RECOGNITION_URL", "http://recognition/recognize")
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: response)
    monkeypatch.setattr(molsight_service, "molsight_service", lambda: SimpleNamespace(
        predict=lambda _path: {"smiles": "CCO", "ok": True},
    ))

    assert structure_api._recognize_file(str(crop)) == {"smiles": "CCO", "ok": True, "error": None}


def test_missing_configured_checkpoint_fails_explicitly(tmp_path, monkeypatch):
    missing = tmp_path / "missing.pth"
    monkeypatch.setattr(structure_recognition, "MOLNEXTR_MODEL_PATH", str(missing))

    with pytest.raises(FileNotFoundError, match="Structure recognition checkpoint not found"):
        structure_recognition.resolve_molnextr_model_path()


def test_visual_review_supplied_by_caller_skips_deployed_perception(tmp_path, monkeypatch):
    from utils import model_arbiter

    def unexpected_review():
        raise AssertionError("Deployed perception was invoked")

    monkeypatch.setattr(model_arbiter, "model_arbiter", unexpected_review)
    from PIL import Image

    crop = tmp_path / "crop.png"
    Image.new("RGB", (64, 64), "white").save(crop)
    matching = structure_api._verify_structure_impl(str(crop), "CCO", None, None, None, "matches")
    uncertain = structure_api._verify_structure_impl(None, "CCO", None, None, None, "uncertain")
    different = structure_api._verify_structure_impl(None, "CCO", None, None, None, "differs")

    assert matching["verdict"] == "verified"
    assert uncertain["verdict"] == "unverified"
    assert different["verdict"] == "contradiction"
