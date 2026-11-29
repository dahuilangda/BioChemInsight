import pytest

pytest.importorskip("peptidecore")

from peptidecore import from_sequence

from cyclopeptide2d import api, depict_sequence, depict_sequences, render_svg


def test_sequence_batch_matches_single_layouts_in_input_order(monkeypatch):
    draw = api._depict_record_molecule
    calls = []

    def count_layout(record, molecule, **options):
        calls.append(record.smiles)
        return draw(record, molecule, **options)

    monkeypatch.setattr(api, "_depict_record_molecule", count_layout)
    inputs = ["AGK", "A[dA][Aib]G", "AGK"]
    results = depict_sequences(iter(inputs), input_format="sequence")
    assert calls == [from_sequence(text).smiles for text in inputs[:2]]
    for text, result in zip(inputs, results, strict=True):
        single = depict_sequence(text, input_format="sequence")
        assert result.accepted
        assert result.report["chemical_record"] == single.report["chemical_record"]
        assert render_svg(result) == render_svg(single)
    results[0].report["chemical_record"].clear()
    results[0].molecule.SetProp("test_property", "first")
    assert results[2].report["chemical_record"]
    assert not results[2].molecule.HasProp("test_property")
