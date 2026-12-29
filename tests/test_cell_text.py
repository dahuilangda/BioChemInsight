import json
import sys
from types import SimpleNamespace

import fitz
import pytest
from fastapi import HTTPException

from frontend.backend.cell_text import parse_cell, read_cell


@pytest.mark.parametrize("value", ["+++", "≤0.05", "c", "001.0"])
def test_cell_transcription_preserves_notation(value):
    assert parse_cell(json.dumps({"text": value, "multiple": False}))["text"] == value


@pytest.mark.parametrize("response", ["null", "{}", '{"text": 42, "multiple": false}', '{"text": "c", "multiple": "no"}'])
def test_reject_unstructured_response(response):
    with pytest.raises(ValueError):
        parse_cell(response)


@pytest.mark.parametrize("text,multiple", [("++", False), ("", False), ("a b", True)])
def test_read_selected_cell(tmp_path, monkeypatch, text, multiple):
    path = tmp_path / "source.pdf"
    with fitz.open() as pdf:
        pdf.new_page(width=300, height=600)
        page = pdf.new_page(width=500, height=800)
        page.insert_text((55, 216), "++")
        pdf.save(path)
    crops = []

    def recognize(image_file, parser, **kwargs):
        image = fitz.Pixmap(image_file)
        crops.append((image.width, image.height, min(image.samples)))
        return parser(json.dumps({"text": text, "multiple": multiple}))

    scopes = []

    def scope():
        from contextlib import contextmanager

        @contextmanager
        def entered():
            scopes.append(True)
            yield

        return entered()

    monkeypatch.setitem(sys.modules, "utils.llm_utils", SimpleNamespace(run_vision_json_task=recognize))
    monkeypatch.setitem(sys.modules, "utils.perception_provider", SimpleNamespace(direct_model_scope=scope))
    region = SimpleNamespace(page=2, x=.1, y=.25, w=.2, h=.05)
    if multiple or not text:
        with pytest.raises(HTTPException) as error:
            read_cell(path, region)
        assert error.value.status_code == 422
    else:
        assert read_cell(path, region) == {"text": text}
    assert crops == [(600, 240, 0)] and scopes == [True]
