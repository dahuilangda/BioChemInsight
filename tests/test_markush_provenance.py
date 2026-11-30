import json

from rdkit import Chem

import pipeline
from utils.markush_assembly import build_markush_assembly_candidates


def test_table_continuation_assembles_at_the_printed_sites():
    core = {
        "ref": "core",
        "structure_type": "markush",
        "page": 13,
        "molblock_full": Chem.MolToMolBlock(Chem.MolFromSmiles("[5*]c1c([6*])ccc2c1CCNC2=O")),
        "box_coords_file": "highlight_13_0.json",
    }
    fragment = {
        "ref": "indole",
        "structure_type": "fragment",
        "page": 14,
        "molblock_full": Chem.MolToMolBlock(Chem.MolFromSmiles("[1*]c1ccc2[nH]ccc2c1")),
        "box_coords_file": "highlight_14_3.json",
    }
    relation = {
        "record_id": "17",
        "compound_id": "17",
        "scaffold_ref": "core",
        "fragment_refs": ["indole"],
        "variable_positions": ["R6"],
        "text_default_assignments": [{"variable": "R5", "smiles": "*C", "substituent_text": "Me"}],
        "assembly_status": "ready",
        "pose_consistency": "consistent",
        "source_pages": [13, 14],
    }
    plan = {"relationships": [relation]}
    payload = {"structure_candidates": [core, fragment], "plan": plan}
    plan["assembly_candidates"] = build_markush_assembly_candidates(plan, [core, fragment])

    assembly, = plan["assembly_candidates"]
    product = Chem.MolFromSmiles("Cc1c(-c2ccc3[nH]ccc3c2)ccc2c1CCNC2=O")
    assert assembly["assembly_status"] == "assembled", assembly["blocked_reasons"]
    assert assembly["assembled_smiles"] == Chem.MolToSmiles(product)
    assert Chem.MolToSmiles(Chem.MolFromMolBlock(assembly["assembled_molblock"])) == Chem.MolToSmiles(product)
    assembly["assembled_visual_review"] = {"model_call_ok": True, "consistent": True}
    record, = pipeline._build_markush_assembled_structure_records(payload)
    assert (record["MARKUSH_SCAFFOLD_PAGE"], record["MARKUSH_SCAFFOLD_BOX_COORDS_FILE"]) == (13, "highlight_13_0.json")
    assert (record["MARKUSH_FRAGMENT_PAGE"], record["BOX_COORDS_FILE"]) == (14, "highlight_14_3.json")
    r5, r6 = json.loads(record["MARKUSH_FRAGMENT_SOURCES"])
    assert (r5["position"], r5["source_text"], r5["smiles"]) == ("R5", "Me", "*C")
    assert (r6["position"], r6["page"], r6["box_path"]) == ("R6", 14, "highlight_14_3.json")


    fragment["molblock_full"] = Chem.MolToMolBlock(Chem.MolFromSmiles("[1*]=CC"))
    rejected, = build_markush_assembly_candidates(plan, [core, fragment])
    assert rejected["assembly_status"] == "blocked"
    assert any("attachment_bond_order_conflict" in reason for reason in rejected["blocked_reasons"])
    assert not rejected["assembled_smiles"]

    assembly["assembled_molblock"] = Chem.MolToMolBlock(Chem.MolFromSmiles("CCO"))
    assert not pipeline._build_markush_assembled_structure_records(payload)
    assert "assembled_molblock_smiles_mismatch" in assembly["blocked_reasons"]


def test_graft_preserves_configuration_at_a_four_coordinate_anchor():
    from utils.markush_assembly import _combine_single_substituent

    scaffold = Chem.MolFromSmiles("F[C@]([1*])(Cl)Br")
    fragment = Chem.MolFromSmiles("*C")
    assert scaffold is not None and fragment is not None
    smiles, block, error, _ = _combine_single_substituent(scaffold, fragment)
    product = Chem.MolFromSmiles("F[C@](C)(Cl)Br")
    assert not error
    assert smiles == Chem.MolToSmiles(product)
    assert Chem.MolToSmiles(Chem.MolFromMolBlock(block)) == smiles


def test_plan_reviews_each_fragment_before_combining_assignments():
    relationship = {
        "record_id": "member",
        "compound_id": "X",
        "scaffold_ref": "core",
        "fragment_refs": ["a", "b"],
        "variable_positions": ["R2", "R3"],
        "assembly_status": "ready",
        "pose_consistency": "consistent",
    }
    plan = pipeline._ground_plan_variables({"relationships": [relationship]}, [])
    first, second = plan["relationships"]
    assert first["fragment_refs"] == ["a"] and first["variable_positions"] == ["R2"]
    assert second["fragment_refs"] == ["b"] and second["variable_positions"] == ["R3"]
    assert len(pipeline._aggregate_compound_relationships(plan)["relationships"]) == 2

    for record, page in [(first, 2), (second, 3)]:
        record["visual_review"] = {"model_call_ok": True, "assembly_status": "ready"}
        record["source_pages"] = [1, page]
    second["fragment_refs"] = ["a"]
    assert len(pipeline._aggregate_compound_relationships(plan)["relationships"]) == 2
    second["fragment_refs"] = ["b"]

    merged, = pipeline._aggregate_compound_relationships(plan)["relationships"]
    assert merged["source_pages"] == [1, 2, 3]
    assert merged["fragment_refs"] == ["a", "b"]
    assert merged["variable_positions"] == ["R2", "R3"]


def test_text_assignment_does_not_replace_a_reviewed_drawn_fragment(tmp_path):
    from utils.text_fragment_assembly import build_text_fragment_assemblies

    candidates = [{
        "page": 3,
        "fragment_visual_review": {
            "compound_id": "X",
            "visual_role": "fragment",
            "molnextr_consistent": True,
            "has_attachment_evidence": True,
            "attachment_site_consistent": True,
        },
    }]
    contexts = [{"page": 3, "text_assignments": [
        {"compound_id": "X", "variable_position": "R2", "substituent_text": "Me"},
    ]}]
    assemblies, fragments, gaps = build_text_fragment_assemblies(contexts, candidates, tmp_path)
    assert not assemblies and not fragments and not gaps


def test_perception_contract_is_independent_of_the_deployment_backend():
    from frontend.backend.schemas import FullPipelineRequest

    field = FullPipelineRequest.model_json_schema()["properties"]["perception_provider"]
    modes = next(item["enum"] for item in field["anyOf"] if "enum" in item)
    assert set(modes) == {"agent", "deployment"}
    assert FullPipelineRequest(pdf_id="doc", perception_provider="agent").perception_provider == "agent"
    assert FullPipelineRequest(pdf_id="doc", perception_provider="gemma").perception_provider == "deployment"


def test_fragment_review_recovers_a_missing_relationship_in_its_table_scope():
    scaffold = {
        "ref": "core",
        "page": 2,
        "structure_type": "markush",
        "molblock_full": Chem.MolToMolBlock(Chem.MolFromSmiles("[2*]c1ccccc1")),
    }
    review = {
        "model_call_ok": True,
        "visual_role": "fragment",
        "compound_id": "X",
        "compound_id_source": "row_label",
        "variable_position": "R2",
        "molnextr_consistent": True,
        "has_attachment_evidence": True,
        "molnextr_has_attachment_atom": True,
        "attachment_site_consistent": True,
    }
    fragment = {"ref": "fragment", "page": 3, "structure_type": "fragment", "fragment_visual_review": review}
    bad = {**fragment, "ref": "unowned", "fragment_visual_review": {**review, "compound_id_source": "unknown"}}
    contexts = [{"page": 3, "inherited_markush_context": {"active_scaffold_ref": "core"}}]
    plan = pipeline._recover_markush_fragment_relationships({}, contexts, [scaffold, fragment, bad], [3])
    relationship, = plan["relationships"]
    assert relationship["compound_id"] == "X"
    assert relationship["scaffold_ref"] == "core"
    assert relationship["fragment_refs"] == ["fragment"]
    assert relationship["variable_positions"] == ["R2"]
    assert relationship["source_pages"] == [2, 3]


def test_planner_keeps_a_grounded_relationship_beside_an_incomplete_one(monkeypatch):
    import json
    from utils import llm_utils

    good = {
        "record_id": "good",
        "compound_id": "X",
        "compound_id_source": "row_label",
        "source_pages": [1],
        "scaffold_ref": "scaffold",
        "fragment_refs": ["fragment"],
        "variable_positions": ["R2"],
        "assembly_status": "ready",
        "pose_consistency": "consistent",
        "confidence": "high",
        "reason": "Matches the printed row and site.",
    }
    answer = {
        "pages": [{
            "page": 1, "role": "markush_scaffold", "use_prior_markush_context": False,
            "context_source_page": None, "confidence": "high", "reason": "Visible scaffold.",
        }],
        "relationships": [good, {**good, "record_id": "incomplete", "fragment_refs": []}],
    }
    monkeypatch.setattr(llm_utils, "run_text_json_task", lambda **kwargs: kwargs["parser"](json.dumps(answer)))
    result = llm_utils.plan_markush_structure_context([{"page": 1}], [])
    first, second = result["relationships"]
    assert first["assembly_status"] == "ready"
    assert second["assembly_status"] == "uncertain"


def test_page_result_row_does_not_claim_a_drawn_structure():
    import json
    from utils.page_extractor import parse_page_entities

    row = {"label_in_page": "X", "name": "", "structure_type": "template_member",
           "evidence_kind": "result_row", "evidence": "Printed row.", "sequence_one_letter": ""}
    payload = {"compounds": [row], "sequences": [], "has_sequence_table": False,
               "rgroup_definitions": [], "page_summary": "Assay table."}
    parsed, = parse_page_entities(json.dumps(payload))["compounds"]
    assert parsed["structure_type"] == "unknown"
    assert parsed["evidence_kind"] == "result_row"


def test_fragment_site_and_text_are_bound_to_the_printed_columns(monkeypatch):
    from types import SimpleNamespace
    import pytest
    from utils import markush_table_evidence

    words = [
        (8, 20, 12, 28, "ID"),
        (26, 20, 34, 28, "Rs"),
        (53, 20, 57, 28, "R"),
        (8, 45, 12, 51, "X"),
        (27, 45, 33, 51, "Cl"),
    ]
    calls = []

    def read_headers(page, header, anchors, variables, audit_path):
        calls.append([anchor[4] for anchor in anchors])
        return ["R2", "R3"]

    monkeypatch.setattr(markush_table_evidence, "_read_headers", read_headers)
    page = SimpleNamespace(number=3)
    box = [47, 40, 64, 55]
    cache = {}
    for _ in range(2):
        evidence = markush_table_evidence.read_row_assignment(page, words, box, "X", {"R2", "R3"}, cache)
        assert evidence == {
            "variable": "R3", "text_assignments": {"R2": "Cl"}, "header_order": ["R2", "R3"], "source_page": 4,
        }
    assert calls == [["Rs", "R"]]
    with pytest.raises(ValueError, match="Printed table row"):
        markush_table_evidence.read_row_assignment(page, words, box, "Y", {"R2", "R3"}, cache)


def test_agent_reviews_dense_structure_pages_individually(monkeypatch):
    monkeypatch.setenv("PERCEPTION_PROVIDER", "agent")
    monkeypatch.setenv("PERCEPTION_SHEET_PAGES", "6")
    sheets = []

    def build(pdf, pages, output, **options):
        sheets.append((pages, options))

    def answer(*, metadata, **options):
        pages = metadata["pages"]
        return pages, {page: {"has_structure": True} for page in pages}

    monkeypatch.setattr(pipeline, "_build_structure_page_contact_sheet", build)
    monkeypatch.setattr(pipeline, "run_json_task", answer)
    assert pipeline.review_structure_pages_with_vision_contact_sheets("source.pdf", [2, 3])[0] == [2, 3]
    assert sheets == [
        ([2], {"columns": 1, "thumb_width": 1400, "render_scale": 2.0}),
        ([3], {"columns": 1, "thumb_width": 1400, "render_scale": 2.0}),
    ]


def test_claim_drawings_do_not_create_experimental_coverage_gaps():
    from utils.sar_harness import assess_sar

    page_entities = [{
        "page_num": 2,
        "compounds": [
            {"label_in_page": "", "evidence_kind": "claim_subject"},
            {"label_in_page": "Formula I", "evidence_kind": "claim_subject"},
            {"label_in_page": "A", "evidence_kind": "drawn_structure"},
        ],
    }]
    report = assess_sar([], page_entities=page_entities, result_pages=[])
    assert report["page_inventory"][0]["claim_subjects"] == 2
    assert report["page_inventory"][0]["missing_subjects"] == ["A"]
    assert [gap["gap_id"] for gap in report["gaps"]] == ["page:2:subject:A"]


def test_text_rows_select_scaffold_by_exact_site_labels(tmp_path):
    from utils.text_fragment_assembly import build_text_fragment_assemblies

    scaffolds = [
        {"ref": "first", "page": 2, "structure_type": "markush",
         "molblock": Chem.MolToMolBlock(Chem.MolFromSmiles("[2*]c1ccccc1"))},
        {"ref": "second", "page": 2, "structure_type": "markush",
         "molblock": Chem.MolToMolBlock(Chem.MolFromSmiles("[5*]c1ccncc1"))},
    ]
    contexts = [{"page": 2, "text_assignments": [
        {"compound_id": "A", "variable_position": "R2", "substituent_text": "F"},
        {"compound_id": "B", "variable_position": "R5", "substituent_text": "CF₃"},
        {"compound_id": "C", "variable_position": "R3", "substituent_text": "F"},
    ]}]
    assemblies, _, gaps = build_text_fragment_assemblies(contexts, scaffolds, tmp_path)
    assert [(row["compound_id"], row["scaffold_ref"]) for row in assemblies] == [
        ("A", "first"), ("B", "second"),
    ]
    assert assemblies[1]["assembled_smiles"].count("F") == 3
    assert [gap["compound_id"] for gap in gaps] == ["C"]


def test_assembled_measurements_keep_their_source_page():
    from utils.sar_harness import link_assembled_result_rows

    assemblies = [
        {"COMPOUND_ID": "A", "PAGE_NUM": page, "SMILES": smiles,
         "MARKUSH_ASSEMBLY_STATUS": "assembled", "MARKUSH_ASSEMBLY_VISUAL_REVIEW": "passed"}
        for page, smiles in ((14, "CCO"), (17, "OCC"))
    ]
    observations = [
        {"subject_id": "A", "page": page, "table_index": 0, "column": "IC50", "value": value}
        for page, value in ((14, "1.1"), (17, "2.2"), (19, "3.3"))
    ]
    measure = {"COMPOUND_ID": "A", "RESULT_ONLY": "true",
               "BIOACTIVITY_OBSERVATIONS": json.dumps(observations)}
    linked = link_assembled_result_rows([*assemblies, measure])
    assert [row["IC50"] for row in linked] == ["1.1", "2.2", "3.3"]
    assert [json.loads(row["RESULT_SOURCE_PAGES"]) for row in linked] == [[14], [17], [19]]


def test_verified_row_and_independent_name_are_distinct_evidence():
    from utils.sar_harness import assess_sar, plan_recovery

    row = {"COMPOUND_ID": "A", "SMILES": "CCO", "STRUCTURE_TYPE": "markush_assembled",
           "MARKUSH_ASSEMBLY_STATUS": "assembled", "MARKUSH_ASSEMBLY_VISUAL_REVIEW": "passed",
           "ID_SOURCE": "markush_table_evidence", "LOCAL_EVIDENCE_STATUS": "needs_review",
           "INDEPENDENT_NAME_REVIEW": json.dumps({"status": "unavailable"})}
    report = assess_sar([row], result_pages=[])
    assert report["coverage"]["gaps_by_field"] == {"independent_name": 1}
    assert plan_recovery(report)[0]["operation"] == "check_assembly_names"
    row["INDEPENDENT_NAME_REVIEW"] = json.dumps({"status": "no_named_heading", "searched_pages": [1, 2]})
    assert not assess_sar([row], result_pages=[])["coverage"]["gaps_by_field"]
    row["INDEPENDENT_NAME_REVIEW"] = json.dumps({"status": "conflict", "searched_pages": [1, 2]})
    assert assess_sar([row], result_pages=[])["coverage"]["gaps_by_field"] == {"independent_name": 1}


def test_reread_table_replaces_legacy_graph_and_keeps_observations():
    from utils.sar_harness import reconcile_table_assembly

    source = {"COMPOUND_ID": "A", "PAGE_NUM": 2, "MARKUSH_SCAFFOLD_REF": "source-scaffold",
              "MARKUSH_ASSEMBLY_METHOD": "name_parser_explicit_attachment",
              "MARKUSH_ASSEMBLY_STATUS": "assembled", "MARKUSH_ASSEMBLY_VISUAL_REVIEW": "passed"}
    legacy = {**source, "SMILES": "CC", "RECORD_ID": "original", "BIOACTIVITY_OBSERVATIONS": "[]",
              "MARKUSH_FRAGMENT_SOURCES": json.dumps([{"position": "R5", "source_text": "H"}])}
    fresh = {**source, "SMILES": "CCO", "RECORD_ID": "new",
             "MARKUSH_TEXT_ASSIGNMENTS": json.dumps([{
                 "variable": "R5", "source": "page_image_vision", "compound_id": "A", "page": 2,
             }])}
    records = [legacy, {**source, "SMILES": "CCO"}]
    correction = reconcile_table_assembly(records, fresh)
    assert correction["previous_smiles"] == "CC"
    assert records == [{**legacy, "RECORD_ID": "original", "SMILES": "CCO", "BIOACTIVITY_OBSERVATIONS": "[]"}]
