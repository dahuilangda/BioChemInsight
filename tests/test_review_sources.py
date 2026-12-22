import json

from utils.document_harness import sequence_structure
from utils.measurement_evidence import assay_source_columns
from utils.review_sources import restore_sequences, sequence_notation


def test_sequence_notation_retains_modifications():
    assert sequence_notation("GSK", "Table 3 row for SEQ ID 9") == "GSK"
    assert sequence_notation("", "Table 3 row for SEQ ID 9") == ""
    assert sequence_notation("", "Table 2 row 'P': Ac-GSK-NH2") == "Ac-GSK-NH2"
    assert sequence_notation("", "c(G-[dA]-K)") == "c(G-[dA]-K)"


def test_legacy_sequence_requires_unique_source(tmp_path):
    path = tmp_path / "sequences.csv"
    path.write_text("PAGE_NUM,SEQ_ID,SOURCE_NOTATION,SEQUENCE,CYCLIC\n1,8,caption,GSK,False\n2,8,caption,GAK,False\n")
    row = {"STRUCTURE_TYPE": "sequence_only", "PAGE_NUM": "1", "SEQUENCE_REF": "8", "SEQUENCE_TEXT": "caption"}
    edited = {**row, "SEQUENCE_REVIEW_SOURCE": "user"}
    restore_sequences([row, edited], tmp_path)
    assert row["SEQUENCE_TEXT"] == "GSK"
    assert row["SEQUENCE_SOURCE_TEXT"] == "caption"
    assert row["SEQUENCE_STATUS"] == "source_conflict"
    assert edited["SEQUENCE_TEXT"] == "caption"


def test_unrelated_coordinates_are_never_imported(tmp_path):
    (tmp_path / "sequence_cells.json").write_text(json.dumps({"2": {"9": {"box": [0, 0, 1, 1]}}}))
    row = {"SEQUENCE_REF": "9", "PAGE_NUM": 2}
    restore_sequences([row], tmp_path)
    assert "SEQUENCE_REGIONS" not in row


def test_assembly_sources_belong_to_each_component(tmp_path):
    from pipeline import _build_markush_structure_candidates
    from utils.markush_evidence import fragment_sources
    rows = []
    for page, left in [(9, 0), (11, 10), (11, 20)]:
        path = tmp_path / f"{left}.json"
        path.write_text(json.dumps(dict(page_width=100, page_height=200, box=[left, 10, left+10, 30])))
        rows.append(dict(STRUCTURE_TYPE="fragment", PAGE_NUM=page, BOX_COORDS_FILE=str(path)))
    candidates = {item["ref"]: item for item in _build_markush_structure_candidates(rows)}
    assembly = dict(variable_positions=["R3", "R1", "R2"], fragment_refs=list(candidates))
    sources = fragment_sources(assembly, candidates)
    assert [(s["position"], s["page"], s["box"][0]) for s in sources] == [
        ("R1", 11, 0.1), ("R2", 11, 0.2), ("R3", 9, 0.0)]
    assembly["fragment_refs"][0] = "missing"
    assert fragment_sources(assembly, candidates)[2]["box"] is None


def test_definition_location_survives_consensus():
    from pipeline import _vote_markush_definitions
    from utils.llm_utils import parse_read_markush_definitions_payload
    payload = {"assignments": [{"variable": "R2", "substituent_text": "A", "source_id": 1}]}
    result = parse_read_markush_definitions_payload(json.dumps(payload), {1: [0.01, 0.02, 0.05, 0.09]})
    item, = _vote_markush_definitions(lambda _: result, 3)
    assert item["source_box"] == [0.01, 0.02, 0.05, 0.09]


def test_physical_axes():
    from utils.table_regions import cell_source
    window = {"table_index": 1, "rows": {"R1": [0.1, 0.2], "R2": [0.2, 0.3]}, "columns": {"C2": [0.3, 0.4]}}
    col = {"grid_column": "C2"}
    assert cell_source(window, {"grid_row": "R1"}, col)["source_cell"]["box"] == [0.3, 0.1, 0.4, 0.2]
    assert cell_source(window, col, {"grid_row": "R2"})["source_cell"]["box"] == [0.3, 0.2, 0.4, 0.3]
    assert not cell_source(window, col, {"grid_row": "R3"})


def test_fresh_sequence_regions():
    from utils.document_harness import DocumentHarness
    from utils.page_extractor import parse_page_entities
    h = DocumentHarness("unused")
    for n in (9, 12):
        seq = dict(seq_id="77", sequence_text="", sequence_one_letter="GLSAK", cyclic=False, source_id="R1C2")
        page = parse_page_entities(json.dumps(dict(compounds=[], sequences=[seq], rgroup_definitions=[], page_summary="", has_sequence_table=True)),
                                   regions={"R1C2": [0.1, 0.2, 0.5, 0.23]})
        h.page_entities.append(dict(page, page_num=n))
    row, = h.sequence_rows([])
    assert row["SEQUENCE_SMILES"]
    assert json.loads(row["SEQUENCE_REGIONS"]) == {n: {"box": [0.1, 0.2, 0.5, 0.23]} for n in ("9", "12")}


def test_visual_page_precedes_extraction_page():
    assert assay_source_columns("X", {"source_page": 4}) == {"X__source_page": "4"}
    item = {"assay_match": {"visual_page": 7}, "source_page": 4}
    assert assay_source_columns("X", item) == {"X__source_page": "7"}


def test_sequence_structure_requires_resolved_residues():
    assert sequence_structure("GSK", False)
    assert sequence_structure("GSK", True) != sequence_structure("GSK", False)
    for value in ("G[X]K", "GS-9", "GSK (SEQ ID 1)", "GSK*"):
        assert not sequence_structure(value, False)


def test_paddle_layout_page_order(tmp_path):
    from utils.paddleocr_client import save_page_layouts
    from utils.table_regions import paddle_grids
    boxes = [[x, y, x + 50, y + 20] for x in (0, 50) for y in (0, 20)]
    table = dict(width=100, height=100, table_res_list=[dict(cell_box_list=boxes)])
    save_page_layouts(dict(raw_predictions=[table, {}], page_numbers=[12, 7]), [7, 12], tmp_path)
    layout = json.loads((tmp_path / "assay_layout/12.json").read_text())
    grid, = paddle_grids(layout, 200, 200)
    assert grid[-2:] == ([0, 40, 80], [0, 100, 200])
    assert not list(paddle_grids({}, 200, 200))


def test_repeated_measurements_keep_their_own_regions():
    from activity_parser import merge_assay_results
    from utils.measurement_evidence import condition_measurement_values
    records = {}
    for row in ("R1", "R2"):
        evidence = {"visual_page": 5, "visual_source_cell": {"row": row, "column": "C2"},
                    "best_requested_assay": "Rate"}
        merge_assay_results(records, {"sample": {"value": "<1", "assay_match": evidence}})
    result = condition_measurement_values(records["sample"])
    assert result["Rate"] == "<1"
    assert [(cell["page"], cell["row"]) for cell in json.loads(result["Rate__source_cell"])] == [(5, "R1"), (5, "R2")]


def test_crop_projection_and_missing_geometry():
    from utils.source_geometry import measurement_box
    from utils.table_regions import cell_source
    assert measurement_box([0, 0, 500, 500], (.25, .25, .5, .5)) == {"source_cell": {"box": [.25, .25, .5, .5]}}
    assert not measurement_box([0, 0, 1001, 200])
    assert not measurement_box(None)
    window = {"table_index": 1, "rows": {"R1": [.1, .2]}, "columns": {"C2": [.3, .4]}}
    assert not cell_source(window, {"grid_row": "R1", "grid_column": "C2"}, {})


def test_indexed_measurement_contract():
    import pytest
    from utils.vision_schema import measurement_schema
    from utils.measurement_evidence import parse_measurement_table
    from utils.table_regions import cell_source

    window = dict(rows={"R2": [0.2, 0.3]}, columns={"C1": [0.3, 0.5]}, table_index=0)
    schema = measurement_schema(window, include_page=False, assays=[])
    endpoint = dict(grid="R2", endpoint="logP", unit="", target="", conditions="",
                    source_kind="experimental", header_evidence="logP")
    subject = dict(grid="C1", compound_id="A", values=["0.99"], sequence_ref="", sequence_reference_evidence="")
    payload = dict(tables=[dict(caption="", notes=[], columns=[endpoint], rows=[subject])], gaps=[], no_result_evidence="")
    table = parse_measurement_table(json.dumps(payload), schema=schema)["tables"][0]
    cell = cell_source(window, table["rows"][0], table["columns"][0])
    assert cell["source_cell"]["box"] == [0.3, 0.2, 0.5, 0.3]
    original = subject.copy()
    for change in ({"grid": "C2"}, {"comment": "extra"}, {"values": []}):
        subject.update(change)
        with pytest.raises(ValueError):
            parse_measurement_table(json.dumps(payload), schema=schema)
        subject.clear()
        subject.update(original)


def test_extraction_output_budget(monkeypatch, tmp_path):
    from utils import llm_utils, perception_provider

    image = tmp_path / "page.png"
    image.touch()
    budgets = []
    monkeypatch.setattr(perception_provider, "provider", lambda: "deployment")

    def read(*args, **kwargs):
        budgets.append(kwargs["max_response_tokens"])
        return "{}"

    monkeypatch.setattr(llm_utils, "call_visual_model", read)
    for task in ("extract_page_entities", "extract_sequence_table", "read_measurement_table"):
        llm_utils.run_vision_json_task(task_name=task, image_file=image, prompt="read", parser=json.loads)
    llm_utils.run_vision_json_task(task_name="read_measurement_table", image_file=image,
                                   prompt="read", parser=json.loads, max_response_tokens=4096)
    assert budgets == [llm_utils.EXTRACTION_MAX_TOKENS] * 3 + [4096]


def test_inconsistent_transcriptions_keep_both_readings():
    from utils.document_harness import DocumentHarness

    harness = DocumentHarness("unused")
    harness.page_entities = [{
        "page_num": 8, "sequence_annotations": [],
        "sequences": [dict(seq_id="5", sequence_one_letter="GLS", sequence_text="", source_id="R2C1",
                           source_box=[0.1, 0.2, 0.4, 0.3], cyclic=False)],
        "sequence_entries": [dict(seq_id="5", source_id="R2C1", sequence_text="GAS")],
    }]
    rows = harness.sequence_rows([])
    assert {row["SEQUENCE_TEXT"] for row in rows} == {"GLS", "GAS"}
    assert all(row["SEQUENCE_STATUS"] == "source_conflict" and not row["SEQUENCE_SMILES"] for row in rows)


def test_agent_uses_request_grid():
    from utils.perception_provider import _answer_problem
    from utils.vision_schema import measurement_schema

    schema = measurement_schema(dict(rows={"R0": []}, columns={"C1": []}), include_page=False, assays=[])
    data = dict(tables=[], gaps=[], no_result_evidence="Cover")
    assert not _answer_problem("read_measurement_table", data, schema=schema)
    assert _answer_problem("read_measurement_table", {**data, "extra": True}, schema=schema)


def test_prose_measurements_keep_individual_positions():
    import pytest
    from utils.measurement_evidence import parse_measurement_table
    from utils.vision_schema import measurement_schema

    schema = measurement_schema({}, include_page=True, assays=[], anchor_count=2)
    column = dict(grid="", endpoint="Rate", unit="%", target="", conditions="",
                  source_kind="experimental", header_evidence="Rate")
    row = dict(grid="", compound_id="A", values=[dict(value="55", source_id=2)], sequence_ref="",
               sequence_reference_evidence="", row_evidence="A", parameter="")
    payload = dict(tables=[dict(caption="", notes=[], columns=[column], rows=[row])], gaps=[], no_result_evidence="")
    result = parse_measurement_table(json.dumps(payload), schema=schema)
    assert result["tables"][0]["rows"][0]["source_ids"] == [2]
    row["values"][0]["source_id"] = 3
    with pytest.raises(ValueError, match="Invalid measurement"):
        parse_measurement_table(json.dumps(payload), schema=schema)
    row["values"][0]["source_id"] = 1
    row["source_boxes"] = [[500, 300, 540, 310]]
    with pytest.raises(ValueError, match="Invalid measurement"):
        parse_measurement_table(json.dumps(payload), schema=schema)


def test_direct_measurement_position():
    cell = {"page": 5, "box": [0.1, 0.2, 0.3, 0.4]}
    fields = assay_source_columns("Rate", {"source_cell": cell})
    assert fields["Rate__source_page"] == "5"
    assert json.loads(fields["Rate__source_cell"]) == cell
    mismatch = assay_source_columns("Rate", {"source_page": 7, "source_cell": cell})
    assert mismatch == {"Rate__source_page": "7"}


def test_sequence_positions_require_unique_source(tmp_path):
    import csv

    path = tmp_path / "sequences.csv"
    record = {"STRUCTURE_TYPE": "sequence_only", "PAGE_NUM": "4", "SEQUENCE_REF": "9"}
    regions = json.dumps({"4": {"box": [0.1, 0.2, 0.3, 0.4]}})
    with path.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["SEQ_ID", "PAGE_NUM", "SEQUENCE_REGIONS"])
        writer.writerow(["9", "4", regions])
    row = dict(record)
    restore_sequences([row], tmp_path)
    assert row["SEQUENCE_REGIONS"] == regions
    with path.open("a") as stream:
        csv.writer(stream).writerow(["9", "4", json.dumps({"4": {"box": [0.3, 0.4, 0.5, 0.6]}})])
    restore_sequences([record], tmp_path)
    assert "SEQUENCE_REGIONS" not in record


def test_repeated_substituents_keep_distinct_regions():
    from utils.llm_utils import parse_read_markush_definitions_payload

    anchors = {1: [.2, .4, .22, .42], 2: [.3, .4, .32, .42]}
    items = [dict(variable=site, compound_id='1', substituent_text='H', source_id=i)
             for i, site in enumerate(['R5', 'R6'], 1)]
    result = parse_read_markush_definitions_payload(json.dumps(dict(assignments=items)), anchors)
    assert [item['source_box'] for item in result['assignments']] == list(anchors.values())
    items[1]['source_id'] = 1
    result = parse_read_markush_definitions_payload(json.dumps(dict(assignments=items)), anchors)
    assert all('source_box' not in item for item in result['assignments'])


def test_fragment_position_requires_consensus():
    from pipeline import _vote_markush_definitions

    boxes = [[.1, .4, .12, .42], [.2, .4, .22, .42], [.2, .4, .22, .42]]

    def read(i):
        return dict(assignments=[dict(variable_position='R5', substituent_text='H', compound_id='1', source_box=boxes[i])])

    assert _vote_markush_definitions(read, 3)[0]['source_box'] == boxes[1]
    boxes[2] = [.3, .4, .32, .42]
    assert 'source_box' not in _vote_markush_definitions(read, 3)[0]
