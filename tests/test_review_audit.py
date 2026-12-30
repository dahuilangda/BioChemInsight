import pytest

from utils.review_audit import changes, column_changes, restore_records


def test_column_changes_track_markers_and_values():
    column = "EC50 (nM)"
    before = [{"COMPOUND_ID": "a", column: "1"}, {"COMPOUND_ID": "b", column: "2"}]
    removed = [{"COMPOUND_ID": "a", column: "1", "USER_REMOVED_MEASUREMENTS": '["EC50 (nM)"]'},
               {"COMPOUND_ID": "b"}]
    assert column_changes(before, removed) == {"removed": [column], "added": []}
    assert column_changes(removed, before) == {"removed": [], "added": [column]}
    added = [{"COMPOUND_ID": "a", "New (nM)": "", "USER_MEASUREMENT_EDITS": '{"New (nM)":""}'}]
    assert column_changes(before[:1], added) == {"removed": [column], "added": ["New (nM)"]}
    assert column_changes(before, [dict(row, SMILES="CCO") for row in before]) == {"removed": [], "added": []}


def test_column_restore_rebuilds_the_column_for_every_record():
    column, other = "EC50 (nM)", "Other (nM)"
    first = {"RECORD_ID": "1", "COMPOUND_ID": "a", column: "1", column + "__source_page": "3",
             "USER_MEASUREMENT_EDITS": '{"EC50 (nM)": "1"}',
             "BIOACTIVITY_OBSERVATIONS": '[{"column": "EC50 (nM)", "value": "1"}]'}
    current = [
        {"RECORD_ID": "1", "COMPOUND_ID": "a", "USER_REMOVED_MEASUREMENTS": '["EC50 (nM)"]', other: "9"},
        {"RECORD_ID": "2", "COMPOUND_ID": "b", "USER_REMOVED_MEASUREMENTS": '["EC50 (nM)", "Legacy (nM)"]'},
        {"RECORD_ID": "3", "COMPOUND_ID": "c", other: "8"},
    ]
    event = {"records": [first, {"RECORD_ID": "2", "COMPOUND_ID": "b", column: "2"}], "after_records": current}

    restored = restore_records(current, event, scope="column", column=column)

    assert restored[0] == {**first, other: "9"}
    assert restored[1] == {"RECORD_ID": "2", "COMPOUND_ID": "b", column: "2",
                           "USER_REMOVED_MEASUREMENTS": '["Legacy (nM)"]'}
    assert restored[2] == {"RECORD_ID": "3", "COMPOUND_ID": "c", column: "", other: "8",
                           "USER_MEASUREMENT_EDITS": '{"EC50 (nM)": ""}'}
    assert current[0] == {"RECORD_ID": "1", "COMPOUND_ID": "a",
                          "USER_REMOVED_MEASUREMENTS": '["EC50 (nM)"]', other: "9"}
    with pytest.raises(ValueError):
        restore_records(current, event, scope="column")


def test_column_restore_undoes_an_added_column():
    added = {"RECORD_ID": "1", "COMPOUND_ID": "a", "New (nM)": "5", "USER_MEASUREMENT_EDITS": '{"New (nM)": "5"}'}
    original = {"RECORD_ID": "1", "COMPOUND_ID": "a"}

    assert restore_records([added], {"records": [original], "after_records": [added]},
                           scope="column", column="New (nM)") == [original]


def test_event_restore_reverts_only_that_edit():
    column, other = "EC50 (nM)", "Other (nM)"
    before = [{"RECORD_ID": "1", "COMPOUND_ID": "a", column: "1", other: "9"}, {"RECORD_ID": "2", "COMPOUND_ID": "b", column: "2"},
              {"RECORD_ID": "3", "COMPOUND_ID": "c", column: "3"}]
    after = [{"RECORD_ID": "1", "COMPOUND_ID": "a", other: "9", "USER_REMOVED_MEASUREMENTS": '["EC50 (nM)"]'},
             {"RECORD_ID": "2", "COMPOUND_ID": "b", "USER_REMOVED_MEASUREMENTS": '["EC50 (nM)"]'},
             {"RECORD_ID": "3", "COMPOUND_ID": "c", "USER_REMOVED_MEASUREMENTS": '["EC50 (nM)"]'}]
    event = {"records": before, "after_records": after, "changes": changes(before, after),
             "columns": column_changes(before, after)}
    later = [{"RECORD_ID": "1", "COMPOUND_ID": "A2", other: "9", "USER_REMOVED_MEASUREMENTS": '["EC50 (nM)"]'},
             after[1], {"RECORD_ID": "4", "COMPOUND_ID": "d", other: "1"}]

    undone = restore_records(later, event, scope="event", side="before")

    assert undone[0] == {"RECORD_ID": "1", "COMPOUND_ID": "A2", column: "1", other: "9"}
    assert undone[1] == {"RECORD_ID": "2", "COMPOUND_ID": "b", column: "2"}
    assert undone[2] == {"RECORD_ID": "4", "COMPOUND_ID": "d", column: "", other: "1",
                         "USER_MEASUREMENT_EDITS": '{"EC50 (nM)": ""}'}
    redone = restore_records(undone, event, scope="event", side="after")
    assert [row["RECORD_ID"] for row in redone] == ["1", "2", "4"]
    assert all(row["USER_REMOVED_MEASUREMENTS"] == '["EC50 (nM)"]' for row in redone)
    assert all(column not in row for row in redone)


def test_event_restore_replays_record_additions_and_deletions():
    before = [{"RECORD_ID": "1", "COMPOUND_ID": "a"}, {"RECORD_ID": "2", "COMPOUND_ID": "b"}]
    after = [{"RECORD_ID": "1", "COMPOUND_ID": "a"}, {"RECORD_ID": "3", "COMPOUND_ID": "c"}]
    event = {"records": before, "after_records": after, "changes": changes(before, after), "columns": {}}
    current = [*after, {"RECORD_ID": "4", "COMPOUND_ID": "d"}]

    undone = restore_records(current, event, scope="event", side="before")

    assert [row["RECORD_ID"] for row in undone] == ["1", "2", "4"]
    assert [row["RECORD_ID"] for row in restore_records(undone, event, scope="event", side="after")] == ["1", "3", "4"]
