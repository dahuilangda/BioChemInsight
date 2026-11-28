import hashlib

import pytest

pytest.importorskip("glyph")

from score_markush_images import score, score_pair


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


def test_repeat_stratum_distinguishes_backbone_from_full_match():
    gold = "CCCC |Sg:n:1,2:n:ht:::,|"
    panel = [{"id": 1, "cxsmiles_standard": gold}]
    shared = {"id": "1", "gold": gold, "image_sha256": "same image"}
    native = [{**shared, "prediction": gold}]
    molnextr = [{**shared, "prediction": "CCCC"}]
    report = score_pair(panel, native, molnextr, "molnextr", "bracket-r")

    assert report["by_repeat_count"]["1"] == {
        "records": 1,
        "native": 1,
        "native_base_exact": 1,
        "molnextr": 0,
        "molnextr_base_exact": 1,
    }
    assert report["strata"]["repeat"] == report["by_repeat_count"]["1"]

    molnextr[0]["gold"] = "CCCC"
    with pytest.raises(ValueError, match="target differs"):
        score_pair(panel, native, molnextr, "molnextr", "bracket-r")


def test_empty_native_extension_preserves_plain_wildcard_identity():
    from molsight.structure import parse_structure

    structure = parse_structure("*C.CN1CCCCC1 ||")
    assert structure.equivalent(parse_structure("CN1CCCCC1.C*"))
    assert structure.equivalent(parse_structure(structure.model_text))
