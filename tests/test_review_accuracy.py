from utils import review_audit


def _record(record_id, compound_id, smiles="", draft="", **measurements):
    row = {"RECORD_ID": record_id, "COMPOUND_ID": compound_id, "SMILES": smiles, "DRAFT_MOLBLOCK": draft,
           "STRUCTURE_TYPE": "complete_compound", "Mass": "", "source_pages": "[3]"}
    row.update(measurements)
    return row


def _event(before, after, reason="user_edit"):
    return {"records": before, "after_records": after, "reason": reason, "actor": {"kind": "browser_session"},
            "changes": review_audit.changes(before, after)}


FIRST = [
    _record("a", "1", smiles="CCO", **{"ALK · IC50 (µM)": "5", "ALK · IC50 (µM)__source_kind": "experimental"}),
    _record("b", "2", draft="draft", **{"ALK · IC50 (µM)": "7", "ALK · IC50 (µM)__source_kind": "experimental"}),
    _record("c", "3", smiles="CCN", **{"ALK · IC50 (µM)": "", "ALK · IC50 (µM)__source_kind": "experimental"}),
]


def test_one_correction_counts_once_however_many_fields_the_system_writes_alongside():
    after = [dict(FIRST[0], **{"ALK · IC50 (µM)": "9", "USER_MEASUREMENT_EDITS": '{"ALK · IC50 (µM)": "9"}',
                              "MEASUREMENT_REVIEW_SOURCE": "user"}), *FIRST[1:]]
    change = _event(FIRST, after)["changes"][0]

    assert review_audit.correction_kinds(change) == {"measurement"}
    accuracy = review_audit.document_accuracy([_event(FIRST, after)], after)["measurement"]
    assert (accuracy["total"], accuracy["corrected"], accuracy["accuracy"]) == (2, 1, 0.5)


def test_a_structure_correction_covers_the_fields_the_system_marks_with_it():
    after = [dict(FIRST[0], SMILES="CCCO", MOLBLOCK="block", STRUCTURE_REVIEW_SOURCE="user", USER_LOCKED_FIELDS='["SMILES"]'),
             *FIRST[1:]]
    kinds = {k for change in _event(FIRST, after)["changes"] for k in review_audit.correction_kinds(change)}

    assert kinds == {"structure"}
    structure = review_audit.document_accuracy([_event(FIRST, after)], after)["structure"]
    assert (structure["total"], structure["corrected"], structure["drafts"], structure["resolved"]) == (3, 1, 1, 2)


def test_resolving_a_draft_is_a_structure_correction_and_the_draft_is_counted():
    after = [FIRST[0], dict(FIRST[1], SMILES="CCC", DRAFT_MOLBLOCK="", IS_COMPLETE_COMPOUND=True), FIRST[2]]
    structure = review_audit.document_accuracy([_event(FIRST, after)], after)["structure"]

    assert (structure["total"], structure["corrected"], structure["drafts"]) == (3, 1, 1)


def test_layout_columns_are_not_measurements_but_a_bare_endpoint_is():
    layout = [dict(FIRST[0], source_pages="[4]", group_id="2", Segment="seg.png"), *FIRST[1:]]
    reading = [dict(FIRST[0], **{"Efflux ratio": "1.4"}), *FIRST[1:]]

    assert review_audit.correction_kinds(_event(FIRST, layout)["changes"][0]) == set()
    assert review_audit.correction_kinds(_event(FIRST, reading)["changes"][0]) == {"measurement"}


def test_identifier_corrections_are_counted_separately():
    after = [dict(FIRST[0], COMPOUND_ID="1a"), *FIRST[1:]]
    identifier = review_audit.document_accuracy([_event(FIRST, after)], after)["identifier"]

    assert (identifier["total"], identifier["corrected"], identifier["accuracy"]) == (3, 1, round(2 / 3, 4))


def test_a_deleted_record_is_a_false_positive_and_an_added_one_a_false_negative():
    removed = [FIRST[0], FIRST[2]]
    added = [*FIRST, _record("d", "4", smiles="CCCC")]
    events = [_event(FIRST, removed), _event(removed, added)]

    accuracy = review_audit.document_accuracy(events, added)

    assert accuracy["records"] == 3
    assert (accuracy["false_positives"], accuracy["false_negatives"]) == (1, 1)
    assert (accuracy["structure"]["total"], accuracy["structure"]["corrected"]) == (4, 2)
    assert (accuracy["identifier"]["total"], accuracy["identifier"]["corrected"]) == (4, 2)


def test_a_restore_is_not_a_user_correction():
    wrong = [dict(FIRST[0], **{"ALK · IC50 (µM)": "9"}), *FIRST[1:]]
    events = [_event(FIRST, wrong), {**_event(wrong, FIRST), "reason": "restore"}]

    assert review_audit.document_accuracy(events, FIRST)["measurement"]["corrected"] == 1


def test_an_unreviewed_document_reports_no_corrections():
    accuracy = review_audit.document_accuracy([], FIRST)

    assert accuracy["structure"]["corrected"] == 0
    assert accuracy["measurement"] == {"total": 2, "corrected": 0, "accuracy": 1.0}
