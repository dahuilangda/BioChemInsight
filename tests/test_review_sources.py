import json

from utils.document_harness import sequence_structure
from utils.measurement_evidence import assay_source_columns
from utils.review_sources import restore_measurement_cells, restore_sequences, sequence_notation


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


def test_measurement_cells_require_provenance(tmp_path):
    cell = {"page": 7, "box": [0.1, 0.2, 0.3, 0.4]}
    (tmp_path / "assay_cells.json").write_text(json.dumps({"sample": {"A": cell, "C": cell}}))
    row = {"COMPOUND_ID": "sample", "A": "<1", "B": "<1", "C": "<1", "C__source_page": "6"}
    restore_measurement_cells([row], tmp_path)
    assert json.loads(row["A__source_cell"]) == cell
    assert "B__source_page" not in row
    assert "C__source_cell" not in row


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
        seq = dict(seq_id="77", sequence_text="", sequence_one_letter="GLSAK", cyclic=False, source_box=[100,200,500,230])
        page = parse_page_entities(json.dumps(dict(compounds=[], sequences=[seq], rgroup_definitions=[], page_summary="", has_sequence_table=True)))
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
