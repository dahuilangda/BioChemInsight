"""A page detection answer in another shape is read, the model is told why when
it is asked again, and a batch that stays refused is asked in halves."""
import json
import re

import fitz
import numpy as np
import pytest
from rdkit import Chem

import pipeline
from utils import model_harness, perception_provider
from utils.model_harness import ModelContractError, ModelOutputLimitError

TASK = "sequence_page_detection"


def _answer(pages, *, top="object", page=str, has=False, task="structure_page_detection"):
    note = ("evidence", "sequence") if task == TASK else ("reason", "prose")
    decisions = [
        {"page": page(p), "has_structure": has, "confidence": "high", note[0]: note[1]}
        for p in pages
    ]
    body = decisions if top == "list" else {"decisions": decisions}
    return f"```json\n{json.dumps(body)}\n```"


def test_a_bare_array_with_string_pages_is_read():
    pages = list(range(37, 55))
    fenced = _answer(pages, top="list", task=TASK)
    unfenced = fenced.split("```json", 1)[1].split("```", 1)[0].strip()
    for answer in (fenced, unfenced):
        detected, decisions = pipeline._parse_structure_page_detection_response(answer, pages, TASK)
        assert detected == []
        assert sorted(decisions) == pages
        assert {decisions[page]["evidence"] for page in decisions} == {"sequence"}
    single = _answer([37], top="list", task=TASK).split("```json", 1)[1].split("```", 1)[0].strip()
    detected, decisions = pipeline._parse_structure_page_detection_response(single, [37], TASK)
    assert detected == [] and list(decisions) == [37]


def test_the_object_form_with_integers_is_unchanged():
    detected, decisions = pipeline._parse_structure_page_detection_response(
        _answer([1, 2, 3], page=int, has=True, task=TASK), [1, 2, 3], TASK)
    assert detected == [1, 2, 3]
    assert sorted(decisions) == [1, 2, 3]


@pytest.mark.parametrize("answer, reason", [
    (_answer([1], page=lambda p: "x", task=TASK), "non-integer page"),
    (_answer([1], page=lambda p: "\u00b3\u2077", task=TASK), "non-integer page"),
    ('{"other": []}', "missing required keys: decisions"),
    (_answer([1], task=TASK), "missing decisions for pages: [2]"),
    ('{"decisions": [{"page": 1, "has_structure": true, "confidence": "maybe", "evidence": "sequence"}]}', "confidence"),
    ('{"decisions": [{"page": 1, "has_structure": true, "confidence": "high", "reason": "prose"}]}', "evidence"),
    ('{"decisions": [{"page": 1, "has_structure": true, "confidence": "high", "evidence": "Ala-Gly"}]}', "evidence"),
    ("[1, 2]", "must be an object"),
])
def test_what_is_still_refused_names_the_task(answer, reason):
    with pytest.raises((ModelContractError, ValueError)) as refused:
        pipeline._parse_structure_page_detection_response(answer, [1, 2], TASK)
    assert TASK in str(refused.value)
    assert reason in str(refused.value)


def _document(tmp_path, count):
    path = str(tmp_path / "document.pdf")
    with fitz.open() as document:
        for _ in range(count):
            document.new_page()
        document.save(path)
    return path


def _pages_in(prompt):
    return json.loads(re.search(r"(\[[\d,\s]+\])", prompt).group(1))


class _Model:
    asked = []
    script = None


@pytest.fixture()
def model(tmp_path, monkeypatch):
    """A model provider whose answers follow ``script(pages, attempt)``; the
    prompts it was asked are kept."""
    holder = _Model()
    holder.asked, holder.script = [], None
    monkeypatch.setenv("PERCEPTION_PROVIDER", "gemma")
    perception_provider.set_provider("gemma")
    monkeypatch.setattr(model_harness, "TASK_CIRCUIT_BREAKER_ENABLED", False)
    monkeypatch.setattr(perception_provider, "sheet_layout", lambda size, columns: (size, 2))

    def build(pdf_file, pages, out_path, **kwargs):
        import cv2
        cv2.imwrite(out_path, np.full((20, 20, 3), (sum(pages) % 255, 0, 0), dtype=np.uint8))
    monkeypatch.setattr(pipeline, "_build_structure_page_contact_sheet", build)

    def call(image_file, prompt, retries=None, **kwargs):
        pages = _pages_in(prompt)
        attempt = sum(_pages_in(earlier) == pages for earlier in holder.asked) + 1
        holder.asked.append(prompt)
        return holder.script(pages, attempt)
    monkeypatch.setattr("utils.llm_utils.call_visual_model", call)
    yield holder
    perception_provider.set_provider("")


def _wrong_page(pages, attempt):
    return _answer(pages, page=lambda p: "x" if attempt == 1 else int(p), has=True)


def test_a_refused_answer_is_asked_again_with_the_reason(tmp_path, model):
    model.script = _wrong_page
    detected, decisions = pipeline.detect_structure_pages_with_vision_contact_sheets(
        _document(tmp_path, 3), [1, 2, 3])
    assert detected == [1, 2, 3]
    assert sorted(decisions) == [1, 2, 3]
    assert len(model.asked) == 2
    assert "non-integer page" in model.asked[1] and "non-integer page" not in model.asked[0]
    assert model.asked[1].startswith(model.asked[0])


def _wrong_for_the_whole_batch(pages, attempt):
    if len(pages) == 8:
        return _answer(pages, page=lambda p: "x")
    return _answer(pages, page=int, has=True)


def test_a_batch_that_stays_refused_is_asked_in_halves(tmp_path, monkeypatch, model):
    monkeypatch.setattr(pipeline, "STRUCTURE_AUTO_DETECT_VISION_BATCH_SIZE", 8)
    model.script = _wrong_for_the_whole_batch
    detected, decisions = pipeline.detect_structure_pages_with_vision_contact_sheets(
        _document(tmp_path, 8), list(range(1, 9)))
    assert detected == list(range(1, 9))
    assert sorted(decisions) == list(range(1, 9))
    assert [len(_pages_in(prompt)) for prompt in model.asked] == [8, 8, 4, 4]
    assert "non-integer page" in model.asked[1]
    assert not any("non-integer page" in prompt for prompt in model.asked[2:])


def _wrong_above_the_floor(pages, attempt):
    return _answer(pages, page=lambda p: "x") if len(pages) > pipeline._SPLIT_MIN_PAGES else _answer(pages, page=int)


def test_a_half_is_not_split_below_the_floor(tmp_path, monkeypatch, model):
    monkeypatch.setattr(pipeline, "STRUCTURE_AUTO_DETECT_VISION_BATCH_SIZE", 8)
    model.script = lambda pages, attempt: _answer(pages, page=lambda p: "x")
    with pytest.raises(RuntimeError) as failed:
        pipeline.detect_structure_pages_with_vision_contact_sheets(
            _document(tmp_path, 8), list(range(1, 9)))
    assert "failed for pages [1, 2, 3, 4]" in str(failed.value)
    assert [len(_pages_in(prompt)) for prompt in model.asked] == [8, 8, 4, 4]


def test_an_infrastructure_error_is_not_split(tmp_path, monkeypatch, model):
    monkeypatch.setattr(pipeline, "STRUCTURE_AUTO_DETECT_VISION_BATCH_SIZE", 8)

    def call(image_file, prompt, retries=None, **kwargs):
        model.asked.append(prompt)
        raise ValueError("model endpoint is not configured")
    monkeypatch.setattr("utils.llm_utils.call_visual_model", call)
    with pytest.raises(RuntimeError) as failed:
        pipeline.detect_structure_pages_with_vision_contact_sheets(
            _document(tmp_path, 8), list(range(1, 9)))
    assert "failed for pages [1, 2, 3, 4, 5, 6, 7, 8]" in str(failed.value)
    assert len(model.asked) == 2


def _always_wrong(pages, attempt):
    return _answer(pages, page=lambda p: "x")


def test_a_single_page_that_stays_refused_fails_naming_itself(tmp_path, model):
    model.script = lambda pages, attempt: _answer(pages, page=lambda p: "x", task=TASK)
    with pytest.raises(RuntimeError) as failed:
        pipeline.detect_structure_pages_with_vision_contact_sheets(
            _document(tmp_path, 1), [1], sequence_scope=True)
    assert f"{TASK} failed for pages [1]" in str(failed.value)
    assert "structure_page_detection" not in str(failed.value)
    assert len(model.asked) == 2


def _sequence_pages(flagged):
    def answer(pages, attempt):
        return json.dumps({"decisions": [
            {"page": page, "has_structure": page in flagged, "confidence": "high",
             "evidence": "sequence" if page in flagged else "none"}
            for page in pages]})
    return answer


def test_sequence_pages_are_asked_one_page_at_a_time(tmp_path, model):
    model.script = _sequence_pages({2, 4})
    detected, decisions = pipeline.detect_structure_pages_with_vision_contact_sheets(
        _document(tmp_path, 5), [1, 2, 3, 4, 5], sequence_scope=True)
    assert detected == [2, 4]
    assert sorted(decisions) == [1, 2, 3, 4, 5]
    assert sorted(_pages_in(prompt)[0] for prompt in model.asked) == [1, 2, 3, 4, 5]


def _over_the_limit(pages, attempt):
    if len(pages) > 1:
        raise ModelOutputLimitError(f"{TASK} exceeded the output limit")
    return _answer(pages, page=int, has=True)


def test_an_answer_over_the_output_limit_is_asked_in_smaller_halves(tmp_path, monkeypatch, model):
    monkeypatch.setattr(pipeline, "STRUCTURE_AUTO_DETECT_VISION_BATCH_SIZE", 8)
    model.script = _over_the_limit
    detected, decisions = pipeline.detect_structure_pages_with_vision_contact_sheets(
        _document(tmp_path, 8), list(range(1, 9)))
    assert detected == list(range(1, 9))
    assert sorted(len(_pages_in(prompt)) for prompt in model.asked) == [1] * 8 + [2] * 4 + [4, 4, 8]


def _always_over_the_limit(pages, attempt):
    raise ModelOutputLimitError(f"{TASK} exceeded the output limit")


def test_a_single_page_over_the_output_limit_fails_naming_itself(tmp_path, model):
    model.script = _always_over_the_limit
    with pytest.raises(RuntimeError) as failed:
        pipeline.detect_structure_pages_with_vision_contact_sheets(
            _document(tmp_path, 1), [1], sequence_scope=True)
    assert f"{TASK} failed for pages [1]" in str(failed.value)
    assert len(model.asked) == 1


def test_a_page_that_fails_stops_the_pages_behind_it(tmp_path, monkeypatch, model):
    from utils import llm_utils

    monkeypatch.setattr(llm_utils, "VISION_MODEL_CONCURRENCY", 1)

    def script(pages, attempt):
        if pages == [3]:
            raise ValueError("model endpoint is not configured")
        return _answer(pages, page=int, has=True, task=TASK)
    model.script = script
    with pytest.raises(RuntimeError) as failed:
        pipeline.detect_structure_pages_with_vision_contact_sheets(
            _document(tmp_path, 12), list(range(1, 13)), sequence_scope=True)
    assert f"{TASK} failed for pages [3]" in str(failed.value)
    asked = [_pages_in(prompt) for prompt in model.asked]
    assert asked[:4] == [[1], [2], [3], [3]] and asked[4:] in ([], [[4]])


def _bare_array_first(pages, attempt):
    return _answer(pages, top="list", page=lambda p: "p" if attempt == 1 else int(p), has=True)


def test_each_page_task_reads_its_own_answer_shape():
    review = _answer([1], page=int, has=True)
    detected, decisions = pipeline._parse_structure_page_detection_response(review, [1], "structure_page_review")
    assert detected == [1] and decisions[1]["reason"] == "prose"
    sequence = _answer([2], page=int, has=True, task=TASK)
    detected, decisions = pipeline._parse_structure_page_detection_response(sequence, [2], TASK)
    assert detected == [2] and decisions[2]["evidence"] == "sequence"
    with pytest.raises(ModelContractError):
        pipeline._parse_structure_page_detection_response(review, [2], TASK)


def test_pages_asked_together_are_awaited_when_one_of_them_fails(tmp_path, monkeypatch, model):
    import threading
    import time
    from utils import llm_utils
    from utils.model_harness import ModelCapacityError

    monkeypatch.setattr(llm_utils, "VISION_MODEL_CONCURRENCY", 4)
    together = threading.Barrier(3, timeout=5)
    running = []

    def script(pages, attempt):
        page = pages[0]
        running.append(page)
        try:
            if page == 3:
                together.wait()
                raise ModelCapacityError("vision model is busy")
            if page > 3:
                time.sleep(0.3)
            else:
                together.wait()
            return _answer(pages, page=int, has=True, task=TASK)
        finally:
            running.remove(page)
    model.script = script
    with pytest.raises(RuntimeError) as failed:
        pipeline.detect_structure_pages_with_vision_contact_sheets(
            _document(tmp_path, 12), list(range(1, 13)), sequence_scope=True)
    assert f"{TASK} failed for pages [3]" in str(failed.value)
    assert running == []
    assert {_pages_in(prompt)[0] for prompt in model.asked} <= {1, 2, 3, 4, 5, 6}


def test_a_cancellation_inside_the_page_pool_stops_the_pages_behind_it(tmp_path, monkeypatch, model):
    import time
    from utils import llm_utils

    monkeypatch.setattr(llm_utils, "VISION_MODEL_CONCURRENCY", 4)
    running = []

    def script(pages, attempt):
        running.append(pages[0])
        time.sleep(0.2)
        running.remove(pages[0])
        return _answer(pages, page=int, has=True, task=TASK)

    def check_cancel():
        if len(model.asked) >= 3:
            raise RuntimeError("task canceled")
    model.script = script
    with pytest.raises(RuntimeError, match="task canceled"):
        pipeline.detect_structure_pages_with_vision_contact_sheets(
            _document(tmp_path, 12), list(range(1, 13)), sequence_scope=True, check_cancel=check_cancel)
    assert running == []
    assert sorted(_pages_in(prompt)[0] for prompt in model.asked) == [1, 2, 3]


def _stalled():
    raise TimeoutError("Request timed out.")


def test_a_page_that_times_out_is_asked_once_more(tmp_path, monkeypatch, model):
    monkeypatch.setattr(pipeline.time, "sleep", lambda seconds: None)

    def script(pages, attempt):
        if pages == [3] and attempt == 1:
            _stalled()
        return _answer(pages, page=int, has=True, task=TASK)
    model.script = script
    detected, decisions = pipeline.detect_structure_pages_with_vision_contact_sheets(
        _document(tmp_path, 5), [1, 2, 3, 4, 5], sequence_scope=True)
    assert detected == [1, 2, 3, 4, 5]
    assert sorted(decisions) == [1, 2, 3, 4, 5]
    assert sorted(_pages_in(prompt)[0] for prompt in model.asked) == [1, 2, 3, 3, 4, 5]


def test_a_page_that_times_out_again_fails_naming_itself(tmp_path, monkeypatch, model):
    from utils import llm_utils

    monkeypatch.setattr(llm_utils, "VISION_MODEL_CONCURRENCY", 1)
    monkeypatch.setattr(pipeline.time, "sleep", lambda seconds: None)

    def script(pages, attempt):
        if pages == [3]:
            _stalled()
        return _answer(pages, page=int, has=True, task=TASK)
    model.script = script
    with pytest.raises(RuntimeError) as failed:
        pipeline.detect_structure_pages_with_vision_contact_sheets(
            _document(tmp_path, 5), [1, 2, 3, 4, 5], sequence_scope=True)
    assert f"{TASK} failed for pages [3]" in str(failed.value) and "timed out" in str(failed.value)
    asked = [_pages_in(prompt) for prompt in model.asked]
    assert asked[:4] == [[1], [2], [3], [3]] and asked[4:] in ([], [[4]])


def test_a_half_that_times_out_after_its_sheet_is_asked_again(tmp_path, monkeypatch, model):
    monkeypatch.setattr(pipeline, "STRUCTURE_AUTO_DETECT_VISION_BATCH_SIZE", 8)
    monkeypatch.setattr(pipeline.time, "sleep", lambda seconds: None)
    whole = list(range(1, 9))

    def script(pages, attempt):
        if attempt == 1 and pages in (whole, whole[:4]):
            _stalled()
        if pages == whole:
            return _answer(pages, page=lambda p: "x")
        return _answer(pages, page=int, has=True)
    model.script = script
    detected, decisions = pipeline.detect_structure_pages_with_vision_contact_sheets(
        _document(tmp_path, 8), whole)
    assert detected == whole and sorted(decisions) == whole
    assert [len(_pages_in(prompt)) for prompt in model.asked] == [8, 8, 8, 4, 4, 4]


def test_a_review_page_that_times_out_is_asked_once_more(tmp_path, monkeypatch, model):
    monkeypatch.setattr(pipeline.time, "sleep", lambda seconds: None)

    def script(pages, attempt):
        if pages == [2] and attempt == 1:
            _stalled()
        return _answer(pages, page=int, has=pages != [3])
    model.script = script
    reviewed, decisions = pipeline.review_structure_pages_with_vision_contact_sheets(_document(tmp_path, 3), [1, 2, 3])
    assert reviewed == [1, 2]
    assert sorted(_pages_in(prompt)[0] for prompt in model.asked) == [1, 2, 2, 3]


def test_a_review_page_that_times_out_again_fails_naming_itself(tmp_path, monkeypatch, model):
    monkeypatch.setattr(pipeline.time, "sleep", lambda seconds: None)

    def script(pages, attempt):
        if pages == [2]:
            _stalled()
        return _answer(pages, page=int, has=True)
    model.script = script
    with pytest.raises(RuntimeError) as failed:
        pipeline.review_structure_pages_with_vision_contact_sheets(_document(tmp_path, 3), [1, 2, 3])
    assert "review failed for pages [2]" in str(failed.value) and "timed out" in str(failed.value)
    assert [_pages_in(prompt) for prompt in model.asked] == [[1], [2], [2]]


def test_a_sheet_that_times_out_is_asked_again_whole(tmp_path, monkeypatch, model):
    monkeypatch.setattr(pipeline, "STRUCTURE_AUTO_DETECT_VISION_BATCH_SIZE", 8)
    monkeypatch.setattr(pipeline.time, "sleep", lambda seconds: None)

    def script(pages, attempt):
        if attempt == 1:
            _stalled()
        return _answer(pages, page=int, has=True)
    model.script = script
    detected, _ = pipeline.detect_structure_pages_with_vision_contact_sheets(_document(tmp_path, 8), list(range(1, 9)))
    assert detected == list(range(1, 9))
    assert [len(_pages_in(prompt)) for prompt in model.asked] == [8, 8]


def test_the_structure_scope_is_corrected_the_same_way(tmp_path, model):
    model.script = _bare_array_first
    detected, _ = pipeline.detect_structure_pages_with_vision_contact_sheets(_document(tmp_path, 2), [1, 2])
    assert detected == [1, 2]
    assert "structure_page_detection" in model.asked[1]


def _parse_page(text):
    from utils.measurement_evidence import parse_page_evidence
    return parse_page_evidence(text)


def test_every_vision_json_task_is_asked_again_with_the_reason(tmp_path, monkeypatch):
    from utils import llm_utils, perception_provider

    asked = []

    def call(image_file, prompt, retries=None, **kwargs):
        asked.append(prompt)
        if len(asked) == 1:
            return '{"has_result_records": false, "confidence": "high", "endpoints": [], "evidence": "prose", "gap": ""}'
        return '{"decision": "no_results", "confidence": "high", "endpoints": [], "evidence": "prose", "gap": "", "protocol": false, "protocol_evidence": ""}'

    monkeypatch.setenv("PERCEPTION_PROVIDER", "gemma")
    perception_provider.set_provider("gemma")
    monkeypatch.setattr(llm_utils, "call_visual_model", call)
    monkeypatch.setattr(model_harness, "TASK_CIRCUIT_BREAKER_ENABLED", False)
    import cv2
    image = str(tmp_path / "page.png")
    cv2.imwrite(image, np.full((8, 8, 3), 255, dtype=np.uint8))
    try:
        result = llm_utils.run_vision_json_task(
            task_name="discover_measurement_page", image_file=image, prompt="Review the page.",
            parser=_parse_page, retry=2, audit_path=str(tmp_path / "calls.jsonl"))
    finally:
        perception_provider.set_provider("")
    assert result["decision"] == "no_results"
    assert len(asked) == 2
    assert asked[1].startswith(asked[0]) and "needs `decision`" in asked[1]


def test_the_measurement_prompt_states_one_field_for_the_decision():
    from utils.skill_prompt_loader import load_skill_reference, render_skill_reference

    scope = render_skill_reference(
        "biocheminsight-vision-models", "references/review_measurement_scope.md",
        {"MEASUREMENT_SCOPE": load_skill_reference(
            "biocheminsight-vision-models", "references/discover_measurement_page_prompt.md")})
    assert "has_result_records" not in scope
    assert "`decision`" in scope


def test_a_complete_peptide_sequence_gets_its_structure_and_a_protein_does_not():
    from utils.document_harness import sequence_structure

    linear = sequence_structure("GSK", cyclic=False)
    cyclic = sequence_structure("GSK", cyclic=True)
    assert Chem.MolFromSmiles(linear).GetNumAtoms()
    assert Chem.MolToSmiles(Chem.MolFromSmiles(linear)) != Chem.MolToSmiles(Chem.MolFromSmiles(cyclic))
    assert "C(=O)O" in linear and "C(=O)O" not in cyclic
    assert sequence_structure("GXK", cyclic=False) == ""
    assert sequence_structure("G" * 61, cyclic=False) == ""
    assert sequence_structure("G" * 60, cyclic=False)


def _sequence(seq_id, codes, **extra):
    entry = {"seq_id": seq_id, "sequence_one_letter": codes, "sequence_text": codes, "cyclic": False,
             "source_label": "", "chain_role": "", "in_sequence_listing": None,
             "first_residue": None, "last_residue": None, "declared_length": None}
    entry.update(extra)
    return entry


def test_a_page_read_peptide_sequence_gets_its_structure():
    from utils.document_harness import DocumentHarness

    harness = DocumentHarness("document.pdf")
    harness.page_entities = [{
        "page_num": 1, "compounds": [], "rgroup_definitions": [], "page_summary": "", "ok": True,
        "sequence_annotations": [],
        "sequences": [
            _sequence("5", "GSK", source_label="P1"),
            _sequence("6", "GSK", cyclic=True),
            _sequence("7", "GXK"),
            _sequence("8", "G", first_residue=1, last_residue=1, declared_length=3),
        ],
    }]
    rows = {row["SEQUENCE_REF"]: row for row in harness.sequence_rows([])}
    assert rows["5"]["STRUCTURE_TYPE"] == "sequence_only" and rows["5"]["SMILES"] == ""
    assert rows["5"]["SEQUENCE_SMILES"] and rows["5"]["SEQUENCE_SMILES"] != rows["6"]["SEQUENCE_SMILES"]
    assert rows["7"]["SEQUENCE_SMILES"] == ""
    assert rows["8"]["SEQUENCE_SMILES"] == "" and rows["8"]["SEQUENCE_STATUS"] == "incomplete"


def test_a_sequence_printed_two_ways_gets_no_structure():
    from utils.document_harness import DocumentHarness

    harness = DocumentHarness("document.pdf")
    harness.page_entities = [{
        "page_num": 1, "compounds": [], "rgroup_definitions": [], "page_summary": "", "ok": True,
        "sequence_annotations": [],
        "sequences": [_sequence("", "GSK", source_label="P1", cyclic=True), _sequence("", "GSA", source_label="P1", cyclic=True)],
    }]
    rows = harness.sequence_rows([])
    assert [row["SEQUENCE_STATUS"] for row in rows] == ["source_conflict", "source_conflict"]
    assert not any(row["SEQUENCE_SMILES"] for row in rows)


def test_one_sequence_read_two_ways_gets_no_structure():
    from utils.document_harness import DocumentHarness

    harness = DocumentHarness("document.pdf")
    harness.page_entities = [{
        "page_num": 1, "compounds": [], "rgroup_definitions": [], "page_summary": "", "ok": True,
        "sequence_annotations": [],
        "sequences": [_sequence("9", "GSK"), _sequence("9", "GSA")],
    }]
    rows = harness.sequence_rows([])
    assert len(rows) == 2 and not any(row["SEQUENCE_SMILES"] for row in rows)


def test_a_ring_needs_three_residues():
    from utils.document_harness import sequence_structure

    assert sequence_structure("G", cyclic=True) == ""
    assert sequence_structure("GGG", cyclic=True)
    assert sequence_structure("G", cyclic=False)


def test_an_array_after_a_sentence_is_read():
    pages = [1, 2]
    answer = "Here are the decisions. " + json.dumps([
        {"page": "1", "has_structure": True, "confidence": "high", "evidence": "sequence"},
        {"page": "2", "has_structure": False, "confidence": "low", "evidence": "none"}])
    detected, decisions = pipeline._parse_structure_page_detection_response(answer, pages, TASK)
    assert detected == [1] and sorted(decisions) == pages


def test_an_invalid_array_reports_its_own_error():
    with pytest.raises(ModelContractError) as refused:
        pipeline._parse_structure_page_detection_response('[{"page": 1, "page": 2}]', [1], TASK)
    assert "duplicate JSON key" in str(refused.value)
