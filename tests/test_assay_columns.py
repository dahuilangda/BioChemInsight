import json
import re
from pathlib import Path

import pytest

import activity_parser
from utils import assay_columns, measurement_evidence
from utils.model_harness import ModelContractError, ModelEvidenceError

EC50 = "PARP10 · IC50 (µM)"
PIC50 = "PARP10 · pIC50"
HEADER = "PARP10cat / IC50 (µM)"


def _cell(column, value, assay=None, conditions="", grid="C1", page=13, parameter=""):
    cell = {"endpoint": "IC50", "target": "PARP10cat", "unit": "µM", "source_kind": "experimental", "conditions": conditions,
            "header_evidence": HEADER, "column": column, "subject_id": "22", "value": value, "evidence": "ID 22", "page": page,
            "table_index": 0, "table_caption": "TABLE 1", "parameter": parameter, "column_index": 0,
            "source_cell": {"table": 0, "row": "R1", "column": grid, "box": [0, 0, 1, 1], "page": page}}
    if assay is not None:
        cell["assay"] = assay
    return cell


def _report(cells):
    return {"records": [{"compound_id": "22", "page": cells[0]["page"], "table_index": 0, "notes": [], "observations": cells}],
            "tables": [], "gaps": [], "window_count": 1, "window_errors": []}


def _read(subject, value, page, endpoint, conditions, caption="TABLE 1", grid="C1", assigned=EC50):
    return {"endpoint": endpoint, "target": "PARP10cat", "source_kind": "experimental", "value": value, "unit": "µM", "method": assigned,
            "description": "", "confidence": "high", "reason": "header",
            "assay_match": {"best_requested_assay": assigned, "target": assigned, "value_verified_by": "read_measurement_table",
                            "visual_page": page, "visual_table_index": 0, "visual_table_caption": caption,
                            "visual_header": HEADER, "visual_conditions": conditions, "visual_row": subject,
                            "visual_source_cell": {"table": 0, "row": "R1", "column": grid, "box": [0, 0, 1, 1], "page": page}}}


def _stub_page(monkeypatch, pages):
    monkeypatch.setattr(measurement_evidence, "read_reviewed_measurement_page",
                        lambda pdf_file, page_number, *, audit_path=None, assay_names=None: pages[page_number])


def test_a_conditioned_cell_stays_with_its_assigned_assay(monkeypatch):
    _stub_page(monkeypatch, {13: _report([_cell(f"{EC50} · 1 h", "2.7", assay=EC50, conditions="1 h"),
                                          _cell("PARP11/PARP10", "1", grid="C2")])})

    results = activity_parser._read_page_tables("x.pdf", 13, [EC50])

    assert set(results) == {EC50, "PARP11/PARP10"}
    assert results[EC50]["22"]["assay_match"]["visual_conditions"] == "1 h"
    assert results["PARP11/PARP10"]["22"]["assay_match"]["visual_conditions"] == ""


def test_a_parameter_qualifier_keeps_its_own_column(monkeypatch):
    _stub_page(monkeypatch, {13: _report([_cell("Purity · 1", "98", assay="Purity", grid="C1", parameter="1"),
                                          _cell("Purity · 2", "99", assay="Purity", grid="C1", parameter="2")])})

    results = activity_parser._read_page_tables("x.pdf", 13, ["Purity"])

    assert list(results) == ["Purity"]
    assert [cell["column"] for cell in results["Purity"]["22"]["condition_observations"]] == ["Purity · 1", "Purity · 2"]
    assert [cell["value"] for cell in results["Purity"]["22"]["condition_observations"]] == ["98", "99"]


def test_request_groups_a_column_read_in_several_windows():
    assay_dicts = {EC50: {"22": _read("22", "1.8", 17, HEADER, ""), "23": _read("23", "2.7", 17, "IC50", "1 h")},
                   PIC50: {"22": _read("22", "6.5", 17, "pIC50", "", grid="C2", assigned=PIC50)}}

    request = assay_columns.build_request(assay_dicts, [EC50, PIC50])

    assert [(column["column_id"], column["page"], column["position"], column["requested_id"]) for column in request["columns"]] == [
        ("c1", 17, "C1", "a1"), ("c2", 17, "C2", "a2")]
    assert request["columns"][0]["reader"] == {"endpoint": [HEADER, "IC50"], "target": ["PARP10cat"], "unit": ["µM"], "conditions": ["1 h"]}
    assert request["columns"][0]["records"] == 2
    assert request["keys"] == {"c1": "17:0:C1", "c2": "17:0:C2"}
    assert "Standard assay classes" in assay_columns.prompt(request)
    schema = assay_columns.response_schema(["c1", "c2"], request["requested_ids"], request["classes"])
    assert schema["properties"]["columns"]["minItems"] == 2
    assert schema["properties"]["assays"]["items"]["properties"]["requested_id"]["enum"] == ["a1", "a2", None]


def _answer(request, *, confidence="high", quote=None, endpoint="IC50"):
    columns = [{"column_id": column["column_id"], "assay_id": 1 if column["position"] == "C1" else 2, "confidence": confidence,
                "evidence": [{"source_id": column["sources"][0], "quote": quote or column["header"]}], "reason": "same printed header"}
               for column in request["columns"]]
    assays = [{"assay_id": 1, "requested_id": "a1", "target": "PARP10cat", "endpoint": endpoint, "unit": "µM", "conditions": "",
               "source_kind": "experimental", "assay_class": "Pharmacology", "result_type": "IC50 (µM)",
               "evidence": [{"source_id": request["sources"][0]["source_id"], "quote": HEADER}], "reason": "enzyme inhibition"},
              {"assay_id": 2, "requested_id": "a2", "target": "PARP10cat", "endpoint": "pIC50", "unit": "", "conditions": "",
               "source_kind": "experimental", "assay_class": "Pharmacology", "result_type": "",
               "evidence": [{"source_id": request["sources"][0]["source_id"], "quote": "IC50"}], "reason": "log form"}]
    return json.dumps({"status": "completed", "columns": columns, "assays": assays, "reason": "two assays"})


def _assay_dicts():
    return {EC50: {"22": _read("22", "1.8", 17, HEADER, ""), "23": _read("23", "2.7", 18, "IC50", "1 h")},
            PIC50: {"22": _read("22", "6.5", 17, "pIC50", "", grid="C2", assigned=PIC50)},
            "Solubility": {"22": {"value": "12", "unit": "µM"}}}


def test_parse_groups_columns_and_names_the_assay():
    request = assay_columns.build_request(_assay_dicts(), [EC50, PIC50, "Solubility"])

    resolution = assay_columns.parse_response(_answer(request), request)

    assert [(group["name"], group["requested"], [column["column_id"] for column in group["columns"]]) for group in resolution["groups"]] == [
        ("PARP10cat · IC50 (µM)", ["a1"], ["c1", "c2"]), ("PARP10cat · pIC50", ["a2"], ["c3"])]
    assert resolution["groups"][0]["evidence"] == [{"source_id": "s1", "quote": HEADER}]
    assert resolution["groups"][0]["columns"][1]["key"] == "18:0:C1"
    assert resolution["status"] == "completed"


@pytest.mark.parametrize("answer, message", [
    (lambda request: _answer(request, confidence="medium"), "share one assay and each requires high confidence"),
    (lambda request: _answer(request, quote="PARP10 IC50 values"), "must be copied verbatim"),
    (lambda request: _answer(request, endpoint="nM"), "must name a measured quantity"),
])
def test_parse_rejects_unsupported_decisions(answer, message):
    request = assay_columns.build_request(_assay_dicts(), [EC50, PIC50, "Solubility"])

    with pytest.raises(ModelContractError, match=message):
        assay_columns.parse_response(answer(request), request)


def test_parse_rejects_partial_and_undecided_columns():
    request = assay_columns.build_request(_assay_dicts(), [EC50, PIC50, "Solubility"])
    payload = json.loads(_answer(request))
    payload["columns"] = payload["columns"][1:]
    payload["assays"].append({**payload["assays"][0], "assay_id": 3, "requested_id": None, "evidence": [{"source_id": "s1", "quote": "IC50"}]})

    with pytest.raises(ModelContractError, match="missing column IDs c1"):
        assay_columns.parse_response(json.dumps(payload), request)


def test_insufficient_evidence_is_an_evidence_error():
    request = assay_columns.build_request(_assay_dicts(), [EC50, PIC50])
    answer = json.dumps({"status": "insufficient_evidence", "columns": [], "assays": [], "reason": "header of c2 unreadable"})

    with pytest.raises(ModelEvidenceError, match="header of c2 unreadable"):
        assay_columns.parse_response(answer, request)
    with pytest.raises(ModelContractError, match="requires empty columns"):
        assay_columns.parse_response(json.dumps({**json.loads(answer), "reason": ""}), request)


def test_identical_assay_identities_stay_one_assay():
    request = assay_columns.build_request(_assay_dicts(), [EC50, PIC50])
    payload = json.loads(_answer(request))
    payload["assays"][1].update(endpoint="IC50", unit="µM", result_type="IC50 (µM)")

    resolution = assay_columns.parse_response(json.dumps(payload), request)

    assert len(resolution["groups"]) == 1
    assert resolution["groups"][0]["requested"] == ["a1", "a2"]
    assert [column["column_id"] for column in resolution["groups"][0]["columns"]] == ["c1", "c2", "c3"]


def test_resolution_rekeys_records_and_keeps_table_qualified_values():
    assay_dicts = _assay_dicts()
    activity_parser.merge_assay_results(assay_dicts[EC50], {"22": _read("22", "2.0", 19, HEADER, "", caption="TABLE 2", grid="C3")})
    request = assay_columns.build_request(assay_dicts, [EC50, PIC50, "Solubility"])
    assert [(column["column_id"], request["keys"][column["column_id"]]) for column in request["columns"]] == [
        ("c1", "17:0:C1"), ("c2", "19:0:C3"), ("c3", "18:0:C1"), ("c4", "17:0:C2")]
    payload = json.loads(_answer(request))
    for column, assay_id in zip(payload["columns"], [1, 1, 1, 2]):
        column["assay_id"] = assay_id
    payload["assays"] = payload["assays"][:2] + [{**payload["assays"][0], "assay_id": 3, "requested_id": "a3", "target": "", "endpoint": "Solubility",
                                                   "result_type": "", "evidence": [{"source_id": "s2", "quote": "TABLE 1"}]}]
    resolution = assay_columns.parse_response(json.dumps(payload), request)

    resolved = assay_columns.apply_resolution(assay_dicts, resolution)

    assert [group["name"] for group in resolution["groups"]] == ["PARP10cat · IC50 (µM)", "PARP10cat · pIC50", "Solubility (µM)"]
    assert set(resolved["PARP10cat · IC50 (µM)"]) == {"22", "23"}
    record = resolved["PARP10cat · IC50 (µM)"]["22"]
    assert record["endpoint"] == "IC50" and record["method"] == "PARP10cat · IC50 (µM)"
    assert record["assay_match"]["best_requested_assay"] == "PARP10cat · IC50 (µM)"
    values = measurement_evidence.condition_measurement_values(record)
    assert values["PARP10cat · IC50 (µM)"] == "1.8" and values["PARP10cat · IC50 (µM) · TABLE 2"] == "2.0"
    assert resolved["Solubility (µM)"]["22"] == {"value": "12", "unit": "µM"}
    assert resolved["PARP10cat · IC50 (µM)"]["23"]["assay_match"]["visual_conditions"] == "1 h"


def test_a_split_requested_assay_keeps_untabulated_reads_under_the_requested_name():
    assay_dicts = _assay_dicts()
    request = assay_columns.build_request(assay_dicts, [EC50, PIC50, "Solubility"])
    payload = json.loads(_answer(request))
    payload["columns"][1]["assay_id"] = 3
    payload["assays"].append({**payload["assays"][0], "assay_id": 3, "conditions": "1 h"})
    resolution = assay_columns.parse_response(json.dumps(payload), request)
    activity_parser.merge_assay_results(assay_dicts[EC50], {"24": {"value": "3.3", "unit": "µM"}})

    resolved = assay_columns.apply_resolution(assay_dicts, resolution)

    assert resolved["PARP10cat · IC50 (µM) · 1 h"]["23"]["value"] == "2.7"
    assert resolved[EC50] == {"24": {"value": "3.3", "unit": "µM"}}


def test_a_harness_failure_is_not_replaced_by_a_code_decision(monkeypatch, tmp_path):
    from utils import llm_utils

    def fail(**kwargs):
        raise ModelContractError("gave up")

    monkeypatch.setattr(llm_utils, "run_text_json_task", fail)

    with pytest.raises(ModelContractError, match="gave up"):
        assay_columns.resolve_assay_columns(_assay_dicts(), [EC50, PIC50, "Solubility"], tmp_path)
    assert not (Path(tmp_path) / "assay_columns.json").exists()


def test_resolved_names_feed_the_pipeline_output(monkeypatch, tmp_path):
    import pipeline

    assay_dicts = _assay_dicts()
    request = assay_columns.build_request(assay_dicts, [EC50, PIC50, "Solubility"])
    answer = _answer(request)
    monkeypatch.setattr(activity_parser, "extract_activity_data_multi", lambda **kwargs: {name: dict(rows) for name, rows in assay_dicts.items()})
    monkeypatch.setattr(activity_parser, "record_assay_warnings", lambda *args, **kwargs: None)
    monkeypatch.setattr("utils.chart_extraction.load_assay_snapshot_pages", lambda *args, **kwargs: [])
    monkeypatch.setattr("utils.llm_utils.run_text_json_task", lambda **kwargs: assay_columns.parse_response(answer, request))
    monkeypatch.setattr("utils.assay_context.load_page_text", lambda output_dir: {})
    stale = tmp_path / "PARP10_·_IC50_(µM)"
    stale.mkdir()
    (stale / "assay_data.json").write_text("{}", encoding="utf-8")

    resolved = pipeline.extract_assays("x.pdf", [17, 18], [EC50, PIC50, "Solubility"], ["22"], str(tmp_path))

    assert list(resolved) == ["PARP10cat · IC50 (µM)", "PARP10cat · pIC50", "Solubility"]
    assert assay_columns.resolved_names(tmp_path) == list(resolved)
    saved = json.loads((Path(tmp_path) / "assay_results.json").read_text(encoding="utf-8"))
    assert list(saved) == list(resolved) and saved["Solubility"] == {"22": {"value": "12", "unit": "µM"}}
    written = sorted(path.name for path in Path(tmp_path).glob("*_assay_data.json"))
    assert written == ["PARP10cat_·_IC50_(µM)_assay_data.json", "PARP10cat_·_pIC50_assay_data.json", "Solubility_assay_data.json"]
    per_assay = json.loads((tmp_path / "PARP10cat_·_IC50_(µM)_assay_data.json").read_text(encoding="utf-8"))
    assert set(per_assay) == {"22", "23"} and per_assay["22"]["method"] == "PARP10cat · IC50 (µM)"
    assert (stale / "assay_data.json").read_text(encoding="utf-8") == "{}"


def test_records_without_table_columns_are_left_unresolved(tmp_path):
    resolved = assay_columns.resolve_assay_columns({"Solubility": {"22": {"value": "12"}}}, ["Solubility"], tmp_path)

    assert resolved == {"Solubility": {"22": {"value": "12"}}}
    assert assay_columns.resolved_names(tmp_path) == ["Solubility"]


@pytest.fixture()
def agent(monkeypatch, tmp_path):
    from utils import perception_provider

    base = tmp_path / "perception"
    monkeypatch.setenv("PERCEPTION_REQUEST_DIR", str(base))
    perception_provider.set_provider("agent")
    perception_provider.set_task_id("task-1")
    perception_provider.abort_waits()
    yield base
    perception_provider.set_provider("")
    perception_provider.set_task_id("")


def test_the_agent_decides_columns_through_a_perception_request(tmp_path, agent):
    from utils import perception_provider
    from utils.perception_provider import PerceptionPromptNeeded

    assay_dicts = _assay_dicts()
    output = tmp_path / "out"
    output.mkdir()

    with pytest.raises(PerceptionPromptNeeded):
        assay_columns.resolve_assay_columns(assay_dicts, [EC50, PIC50, "Solubility"], output)

    request = json.loads(next((agent / "requests").glob("*.json")).read_text(encoding="utf-8"))
    assert (request["task_name"], request["task_id"]) == ("resolve_assay_columns", "task-1")
    assert "Scientific identity decisions belong to you" in request["prompt"]
    assert request["response_schema"]["required"] == ["status", "columns", "assays", "reason"]
    assert request["about"]["column_count"] == 3 and request["about"]["requested"] == [EC50, PIC50, "Solubility"]
    answer = json.loads(_answer(assay_columns.build_request(assay_dicts, [EC50, PIC50, "Solubility"])))
    assert perception_provider._answer_problem("resolve_assay_columns", answer, schema=request["response_schema"]) == ""
    assert "is a required property" in perception_provider._answer_problem(
        "resolve_assay_columns", {**answer, "assays": [{k: v for k, v in answer["assays"][0].items() if k != "reason"}]},
        schema=request["response_schema"])
    (agent / "answers" / f"{request['request_id']}.json").write_text(json.dumps(answer), encoding="utf-8")

    resolved = assay_columns.resolve_assay_columns(assay_dicts, [EC50, PIC50, "Solubility"], output)

    assert list(resolved) == ["PARP10cat · IC50 (µM)", "PARP10cat · pIC50", "Solubility"]
    assert assay_columns.load_resolution(output)["status"] == "completed"


def test_each_page_batch_reviews_only_the_values_printed_on_its_pages(monkeypatch, tmp_path):
    import pymupdf

    payload = {'IC50': [{'compound_id': 'a'}, {'compound_id': 'b'}, {'compound_id': 'c'}]}
    assays = {'IC50': {'a': {'source_page': 1}, 'b': {'source_page': 2}}}
    asked = []

    def review(*, prompt, image_file, **kwargs):
        asked.append(prompt)
        return {'corrections': []}

    monkeypatch.setattr(activity_parser, 'ASSAY_VISUAL_VALUE_REVIEW_MAX_PAGES', 1)
    monkeypatch.setattr(activity_parser, '_render_assay_review_contact_sheet', lambda *args: None)
    monkeypatch.setattr(activity_parser, 'run_vision_json_task', review)
    pdf = tmp_path / 'pages.pdf'
    with pymupdf.open() as document:
        document.new_page()
        document.new_page()
        document.save(pdf)
    report = activity_parser._review_assay_values_with_vision(str(pdf), [1, 2], payload, assays)
    assert report == {'corrections': []} and len(asked) == 2
    assert [name for name in 'abc' if f'"{name}"' in asked[0]] == ['a', 'c']
    assert [name for name in 'abc' if f'"{name}"' in asked[1]] == ['b']


def test_an_unread_chart_image_is_reported_in_the_log_only(monkeypatch, tmp_path, capsys):
    import pipeline

    assay_dicts = _assay_dicts()
    assay_dicts["Solubility"] = {}
    request = assay_columns.build_request(assay_dicts, [EC50, PIC50, "Solubility"])
    answer = _answer(request)
    gap = {"page": "17", "image": "imgs/a.jpg", "reason": "series endpoints match no detected assay: Cpd9"}
    monkeypatch.setattr(activity_parser, "extract_activity_data_multi", lambda **kwargs: {name: dict(rows) for name, rows in assay_dicts.items()})
    monkeypatch.setattr(activity_parser, "record_assay_warnings", lambda *args, **kwargs: None)
    monkeypatch.setattr("utils.chart_extraction.load_assay_snapshot_pages", lambda *args, **kwargs: {17: "md"})
    monkeypatch.setattr("utils.chart_extraction.detected_structure_boxes", lambda output_dir: {})
    monkeypatch.setattr("utils.chart_extraction.extract_charts_for_assays", lambda *args, **kwargs: ({}, [gap]))
    monkeypatch.setattr("utils.llm_utils.run_text_json_task", lambda **kwargs: assay_columns.parse_response(answer, request))
    monkeypatch.setattr("utils.assay_context.load_page_text", lambda output_dir: {})

    pipeline.extract_assays("x.pdf", [17, 18], [EC50, PIC50, "Solubility"], ["22"], str(tmp_path))

    assert f"Chart image not read on page 17 (imgs/a.jpg): {gap['reason']}" in capsys.readouterr().out
    assert not list(tmp_path.glob("chart_extraction_gaps*"))



def _many_columns(count):
    return {f"a{number}": {"22": _read("22", str(number), 17 + number, f"EP{number}", "", caption=f"TABLE {number}", grid="C1",
                                         assigned=f"a{number}")} for number in range(count)}


def _decide(kwargs):
    part_ids = re.findall(r'"column_id": "(c\d+)"', kwargs["prompt"])
    return {"status": "completed", "reason": "part", "requested": [], "groups": [
        {"name": f"PARP10cat · EP{cid}", "target": "PARP10cat", "endpoint": f"EP{cid}", "unit": "", "conditions": "",
         "source_kind": "experimental", "assay_class": "Pharmacology", "result_type": "", "requested": [], "evidence": [],
         "columns": [{"column_id": cid, "key": "17:0:C1", "assay": f"PARP10cat · EP{cid}", "confidence": "high",
                      "evidence": [], "reason": "own header"}], "assay_ids": [1]} for cid in part_ids]}


def test_columns_are_decided_in_small_parts(monkeypatch, tmp_path):
    from utils import llm_utils

    asked = []

    def run(**kwargs):
        asked.append(kwargs)
        return _decide(kwargs)

    monkeypatch.setattr(llm_utils, "run_text_json_task", run)
    monkeypatch.setattr(llm_utils, "LLM_TEXT_MODEL_CONCURRENCY", 2)
    monkeypatch.setattr(assay_columns, "STEP_COLUMNS", 4)
    assay_dicts = _many_columns(10)
    resolved = assay_columns.resolve_assay_columns(assay_dicts, list(assay_dicts), tmp_path)
    assert [len(re.findall(r'"column_id": "(c\d+)"', item["prompt"])) for item in asked] == [4, 4, 2]
    assert len(resolved) == 10 and assay_columns.load_resolution(tmp_path)["status"] == "completed"


def test_an_output_limit_splits_a_part_down_to_single_columns(monkeypatch, tmp_path):
    from utils import llm_utils
    from utils.model_harness import ModelOutputLimitError

    sizes = []

    def run(**kwargs):
        size = len(re.findall(r'"column_id": "(c\d+)"', kwargs["prompt"]))
        sizes.append(size)
        if size > 1:
            raise ModelOutputLimitError("model did not return valid JSON: Extra data")
        return _decide(kwargs)

    monkeypatch.setattr(llm_utils, "run_text_json_task", run)
    assay_dicts = _many_columns(3)
    resolved = assay_columns.resolve_assay_columns(assay_dicts, list(assay_dicts), tmp_path)
    assert sizes == [3, 2, 1, 1, 1] and len(resolved) == 3


def test_columns_decided_before_an_output_limit_are_kept(monkeypatch, tmp_path):
    from utils import llm_utils
    from utils.model_harness import ModelOutputLimitError

    asked = []

    def request_for(kwargs):
        asked.append(kwargs)
        ids = re.findall(r'"column_id": "(c\d+)"', kwargs["prompt"])
        request = assay_columns.build_request(_many_columns(4), [f"a{number}" for number in range(4)])
        return {**request, "columns": [column for column in request["columns"] if column["column_id"] in ids]}

    def run(**kwargs):
        request = request_for(kwargs)
        if len(asked) == 1:
            raise ModelOutputLimitError("cut", _part_answer(request, decided=2)[:-30])
        return kwargs["parser"](_part_answer(request, decided=len(request["columns"])))

    monkeypatch.setattr(llm_utils, "run_text_json_task", run)
    monkeypatch.setattr(assay_columns, "STEP_COLUMNS", 4)
    assay_dicts = _many_columns(4)
    resolved = assay_columns.resolve_assay_columns(assay_dicts, list(assay_dicts), tmp_path)
    assert [len(re.findall(r'"column_id": "(c\d+)"', item["prompt"])) for item in asked] == [4, 2, 2]
    groups = assay_columns.load_resolution(tmp_path)["groups"]
    assert [column["column_id"] for group in groups for column in group["columns"]] == ["c1", "c2", "c3", "c4"]


def _part_answer(request, decided):
    columns = [{"column_id": column["column_id"], "assay_id": index + 1, "confidence": "high",
                "evidence": [{"source_id": column["sources"][0], "quote": column["header"]}], "reason": "same printed header"}
               for index, column in enumerate(request["columns"][:decided])]
    assays = [{"assay_id": index + 1, "requested_id": None, "target": "PARP10cat", "endpoint": column["header"], "unit": "", "conditions": "",
               "source_kind": "experimental", "assay_class": "Pharmacology", "result_type": "",
               "evidence": [{"source_id": column["sources"][0], "quote": column["header"]}], "reason": "enzyme inhibition"}
              for index, column in enumerate(request["columns"][:decided])]
    return json.dumps({"status": "completed", "columns": columns, "assays": assays, "reason": "part"})
