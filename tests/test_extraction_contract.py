import json

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from utils.extraction_contract import Extraction, extraction


@pytest.mark.parametrize("row, field, expected", [
    ({"COMPOUND_ID": "001", "SMILES": "CCO"}, "compound_id", "001"),
    ({"STRUCTURE_TYPE": "markush", "MARKUSH_SCAFFOLD_PAGE": 4}, "structure_type", "markush"),
    ({"SEQ_ID": "9", "SEQUENCE": "AGS", "CYCLIC": "false"}, "sequence", "AGS"),
    ({"SEQUENCE_REF": "3", "SEQUENCE_SMILES": "NCC(=O)O"}, "smiles", "NCC(=O)O"),
    ({"SEQUENCE_REF": "3", "CHAIN_ROLE": "heavy chain"}, "chain_role", "heavy chain"),
    ({"SEQUENCE_REF": "3", "CHAIN_ROLE": "light chain"}, "chain_role", "light chain"),
])
def test_result_contract(row, field, expected):
    schema = Extraction.model_json_schema()
    Draft202012Validator.check_schema(schema)
    data = extraction([row], []).model_dump_json()
    Draft202012Validator(schema).validate(json.loads(data))
    assert json.loads(data)["structures"][0][field] == expected
    assert Extraction.model_validate_json(data).model_dump_json() == data


def test_multiple_components_and_repeated_values():
    cells = [{"page": page, "box": [0.1, 0.2, 0.5, 0.3]} for page in [3, 4]]
    structure = {"MARKUSH_SCAFFOLD_REGION": json.dumps(cells[0]),
                 "MARKUSH_FRAGMENT_SOURCES": json.dumps([dict(c, position=f"R{i}") for i, c in enumerate(cells)])}
    result = extraction([structure], [{"COMPOUND_ID": "7", "Rate": "<1", "Rate__source_cell": json.dumps(cells),
                                       "Rate__unit": "µM", "Rate__reason": "private"}])
    assert [c.source.page for c in result.structures[0].components] == [3, 3, 4]
    reading, = result.measurements
    assert (reading.value, reading.unit) == ("<1", "µM")
    assert [s.page for s in reading.sources] == [3, 4]
    assert "private" not in result.model_dump_json()


@pytest.mark.parametrize("box", [[0, 0, 1], [0, 0, 2, 1], [0, 1, 1, 0], [False, 0, 1, 1]])
def test_invalid_region(box):
    with pytest.raises(ValidationError):
        extraction([{"SEQUENCE_REGIONS": {"3": {"box": box}}}], [])


def test_unknown_fields_and_versions():
    result = extraction([], []).model_dump()
    for change in ({"schema_version": "2"}, {"analysis": "extra"}):
        with pytest.raises(ValidationError):
            Extraction.model_validate({**result, **change})


def test_open_gaps_from_workspace(tmp_path):
    from utils.extraction_contract import extraction_gaps

    audit = tmp_path / "audit"
    audit.mkdir()
    (audit / "sar_harness.json").write_text(json.dumps({"gaps": [
        {"field": "values", "page": 3, "reason": "unreadable", "status": "open"},
        {"field": "values", "page": 6, "reason": "reviewed", "status": "resolved"},
    ]}))
    assert extraction_gaps(tmp_path) == ["p.3 · values · unreadable"]


def test_csv_source_pages():
    row = {"PAGE_NUM": "14.0", "MARKUSH_SCAFFOLD_PAGE": "13.0"}
    result = extraction([row], []).structures[0]
    assert result.sources[0].page == 14
    assert result.components[0].source.page == 13
    with pytest.raises(ValueError):
        extraction([{"MARKUSH_SCAFFOLD_PAGE": "13.5"}], [])


@pytest.mark.parametrize("fields", [
    {"SMILES": "CCO"}, {"STRUCTURE_TYPE": "markush"}, {"SEQUENCE_TEXT": "AGS"},
    {"SEQUENCE_SMILES": "NCC(=O)O"}, {"CHAIN_ROLE": "light chain"}, {"CHAIN_ROLE": "heavy chain"},
])
def test_measurement_locations_survive_roundtrip(fields):
    cells = [{"box": [x, .2, x+.05, .3]} for x in [.1, .6]]
    observations = [{"page": 14, "column": "Rate", "value": "4.2", "source_cell": cell} for cell in cells]
    structure = dict(fields, COMPOUND_ID="17", BIOACTIVITY_OBSERVATIONS=json.dumps(observations))
    assay = {"COMPOUND_ID": "17", "Rate": "4.2", "Rate__source_page": "14", "Rate__source_cell": json.dumps(cells)}
    result = Extraction.model_validate_json(extraction([structure], [assay]).model_dump_json())
    assert result.measurements[0].sources == [item.sources[0] for item in result.measurements[1:]]
    assert [s.box[0] for s in result.measurements[0].sources] == [.1, .6]
    assert not result.gaps


def test_missing_measurement_position_is_a_gap():
    result = extraction([], [{"COMPOUND_ID": "17", "Rate": "4.2", "Rate__source_page": 14}])
    assert result.gaps == ["Missing measurement position: 17 · Rate"]
