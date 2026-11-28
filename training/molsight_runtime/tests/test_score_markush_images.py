import hashlib

import pytest

pytest.importorskip("glyph")

from score_markush_images import score


def test_common_markush_score_checks_image_and_label(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"same image")
    checksum = hashlib.sha256(image.read_bytes()).hexdigest()
    gold = "*CO |$R1;;$|"
    panel = [{"id": 1, "cxsmiles_standard": gold}]
    native = [
        {"id": "1", "gold": gold, "prediction": "[R2]CO", "image_sha256": checksum}
    ]
    glyph = [
        {
            "sample_id": "1",
            "prediction_cxsmiles": "<r>R1</r>CO",
            "image_path": str(image),
        }
    ]
    result = score(panel, native, glyph)
    assert result["exact"] == {"native": 0, "glyph": 1}
    assert result["base_exact"] == {"native": 1, "glyph": 1}
    assert result["paired"] == {"glyph_only": 1}
    image.write_bytes(b"different image")
    with pytest.raises(ValueError, match="Input image differs"):
        score(panel, native, glyph)
