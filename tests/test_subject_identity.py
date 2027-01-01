import csv
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pandas as pd
import pytest

from utils.subject_identity import SUBJECT, assign_subjects, rename_subject


def completed_task(tmp_path):
    from types import SimpleNamespace

    return SimpleNamespace(id="task-1", type="full_pipeline", status="completed", result_path=str(tmp_path / "structures.csv"),
                           params={}, created_at="", pdf_id="pdf-1", metadata={})


def write(name, rows):
    with (name.parent / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def unbound_files(tmp_path):
    write(tmp_path / "structures.csv", [{"COMPOUND_ID": "9", "SMILES": "CCO"}, {"COMPOUND_ID": "10", "SMILES": "CCC"}])
    write(tmp_path / "assays.csv", [{"COMPOUND_ID": "9", "SPR K_D": "D"}, {"COMPOUND_ID": "10", "SPR K_D": "D"},
                                    {"COMPOUND_ID": "12", "SPR K_D": "C"}])


def result_handlers(monkeypatch, task):
    from frontend.backend import main as backend
    from frontend.backend.schemas import TaskStatusResponse

    status = TaskStatusResponse(task_id=task.id, type="full_pipeline", status="completed", progress=1.0, message="", pdf_id="",
                                result_path=task.result_path, error=None, params={}, created_at="", updated_at="")
    monkeypatch.setattr(backend, "_get_task_or_404", lambda task_id: task)
    monkeypatch.setattr(backend, "_task_status_response", lambda current, **kwargs: status)
    monkeypatch.setattr(backend, "restore_sequences", lambda *args, **kwargs: None)
    monkeypatch.setattr(backend, "_complete_measurement_boxes", lambda *args, **kwargs: None)
    return backend


def test_result_files_are_bound_before_the_pipeline_reports_completion(tmp_path, monkeypatch):
    task = completed_task(tmp_path)
    unbound_files(tmp_path)
    backend = result_handlers(monkeypatch, task)

    backend._bind_subjects(task, backend._load_csv_records(tmp_path / "structures.csv", tmp_path),
                           backend._load_csv_records(tmp_path / "assays.csv", tmp_path), tmp_path)
    monkeypatch.setattr(backend, "_write_subject_column", lambda *args: pytest.fail("bound result files were rewritten"))
    structures, assays = backend._task_structures(task.id), backend._task_assays(task.id)

    subjects = {row["COMPOUND_ID"]: row[SUBJECT] for row in structures.records}
    assert subjects == {"9": subjects["9"], "10": subjects["10"]} and subjects["9"] != subjects["10"]
    assert [(row["COMPOUND_ID"], row[SUBJECT]) for row in assays.records] == [
        ("9", subjects["9"]), ("10", subjects["10"]), ("12", assays.records[2][SUBJECT])]
    assert assays.records[2][SUBJECT] not in subjects.values()


def test_result_files_are_loaded_while_the_write_lock_is_held(tmp_path, monkeypatch):
    task = completed_task(tmp_path)
    unbound_files(tmp_path)
    backend = result_handlers(monkeypatch, task)
    holders, loads = set(), []
    lock, load = backend._write_lock, backend._load_csv_records

    @contextmanager
    def tracked_lock(folder):
        holders.add(threading.get_ident())
        try:
            with lock(folder):
                yield
        finally:
            holders.discard(threading.get_ident())

    def tracked_load(path, base):
        if path.name in {"structures.csv", "assays.csv"}:
            loads.append((path.name, threading.get_ident() in holders))
        return load(path, base)

    monkeypatch.setattr(backend, "_write_lock", tracked_lock)
    monkeypatch.setattr(backend, "_load_csv_records", tracked_load)
    backend._task_structures(task.id)
    backend._task_assays(task.id)

    assert sorted(name for name, _ in loads) == ["assays.csv", "assays.csv", "structures.csv", "structures.csv"]
    assert all(held for _, held in loads)


def test_simultaneous_first_loads_agree_on_the_subjects(tmp_path, monkeypatch):
    backend = result_handlers(monkeypatch, completed_task(tmp_path))
    for attempt in range(12):
        folder = tmp_path / str(attempt)
        folder.mkdir()
        unbound_files(folder)
        task = completed_task(folder)
        monkeypatch.setattr(backend, "_get_task_or_404", lambda task_id, task=task: task)
        with ThreadPoolExecutor(max_workers=2) as pool:
            structures, assays = list(pool.map(lambda call: call(task.id), [backend._task_structures, backend._task_assays]))

        subjects = {row["COMPOUND_ID"]: row[SUBJECT] for row in structures.records}
        assert [(row["COMPOUND_ID"], row[SUBJECT]) for row in assays.records][:2] == [("9", subjects["9"]), ("10", subjects["10"])]


def test_assays_bind_to_the_structure_with_the_same_identifier():
    structures = [{"COMPOUND_ID": "1005"}, {"COMPOUND_ID": "BMT-001"}]
    assays = [{"COMPOUND_ID": "1005", "IC50": "0.0014"}, {"COMPOUND_ID": "Compound 1009", "IC50": "0.0029"}]
    assert assign_subjects(structures, assays) is True
    assert assays[0][SUBJECT] == structures[0][SUBJECT]
    assert assays[1][SUBJECT] != structures[0][SUBJECT] and assays[1][SUBJECT] != structures[1][SUBJECT]
    assert assign_subjects(structures, assays) is False


def test_bound_subjects_survive_a_rename_and_are_not_rematched():
    structures = [{"COMPOUND_ID": "1005"}]
    assays = [{"COMPOUND_ID": "1005"}]
    assign_subjects(structures, assays)
    subject = assays[0][SUBJECT]
    structures[0]["COMPOUND_ID"] = "Compound 1005"
    assert assign_subjects(structures, assays) is False
    assert assays[0][SUBJECT] == subject == structures[0][SUBJECT]
    assert rename_subject(assays, subject, "Compound 1005") == 1
    assert assays[0]["COMPOUND_ID"] == "Compound 1005"
    assert rename_subject(assays, subject, "Compound 1005") == 0


def test_ambiguous_identifiers_stay_unbound():
    structures = [{"COMPOUND_ID": "1005"}, {"COMPOUND_ID": "1005 "}]
    assays = [{"COMPOUND_ID": "1005"}]
    assign_subjects(structures, assays)
    assert assays[0][SUBJECT] not in {row[SUBJECT] for row in structures}


def test_sample_identifier_takes_precedence_for_assay_rows():
    structures = [{"COMPOUND_ID": "Compound 1005"}]
    assays = [{"COMPOUND_ID": "renamed", "USER_ORIGINAL_SAMPLE_ID": "Compound 1005"}]
    assign_subjects(structures, assays)
    assert assays[0][SUBJECT] == structures[0][SUBJECT]


def test_identifier_round_trip_through_csv(tmp_path):
    structures = [{"COMPOUND_ID": "1005", SUBJECT: "abc"}]
    assays = [{"COMPOUND_ID": "1005"}]
    assign_subjects(structures, assays)
    path = tmp_path / "assays.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["COMPOUND_ID", SUBJECT])
        writer.writeheader()
        writer.writerows(assays)
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0][SUBJECT] == "abc"


def test_backend_binds_on_load_and_syncs_a_rename(tmp_path):
    from types import SimpleNamespace
    from frontend.backend.main import _bind_subjects, _load_csv_records, _sync_renamed_subjects

    def write(name, rows):
        with (tmp_path / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write("structures.csv", [{"RECORD_ID": "r1", "COMPOUND_ID": "1005", "MOLNEXTR_RAW_MOLBLOCK": "raw", "SEGMENT_FILE": "segment/a.png"},
                             {"RECORD_ID": "r2", "COMPOUND_ID": "BMT-001"}])
    write("assays.csv", [{"COMPOUND_ID": "1005", "IC50": "0.0014"}])
    task = SimpleNamespace(type="full_pipeline", result_path=str(tmp_path / "structures.csv"))
    _bind_subjects(task, _load_csv_records(tmp_path / "structures.csv", tmp_path), _load_csv_records(tmp_path / "assays.csv", tmp_path), tmp_path)
    bound_structures = _load_csv_records(tmp_path / "structures.csv", tmp_path)
    bound_assays = _load_csv_records(tmp_path / "assays.csv", tmp_path)
    assert bound_assays[0][SUBJECT] == bound_structures[0][SUBJECT]
    assert bound_structures[0]["COMPOUND_ID"] == "1005" and bound_assays[0]["IC50"] == "0.0014"
    assert "IC50" not in bound_structures[0]
    stored = pd.read_csv(tmp_path / "structures.csv", dtype=str, keep_default_na=False).to_dict("records")
    assert stored[0]["MOLNEXTR_RAW_MOLBLOCK"] == "raw" and stored[0]["SEGMENT_FILE"] == "segment/a.png"
    assert [row[SUBJECT] for row in stored] == [row[SUBJECT] for row in bound_structures]

    _sync_renamed_subjects([(bound_structures[0][SUBJECT], "Compound 1005")], tmp_path)
    renamed_assays = _load_csv_records(tmp_path / "assays.csv", tmp_path)
    assert renamed_assays[0]["COMPOUND_ID"] == "Compound 1005" and renamed_assays[0]["IC50"] == "0.0014"
    assert _load_csv_records(tmp_path / "structures.csv", tmp_path)[0]["COMPOUND_ID"] == "1005"


def test_backend_rebinding_keeps_an_existing_binding_after_a_rename(tmp_path):
    from types import SimpleNamespace
    from frontend.backend.main import _bind_subjects, _load_csv_records

    def write(name, rows):
        with (tmp_path / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write("structures.csv", [{"RECORD_ID": "r1", "COMPOUND_ID": "Compound 1005", SUBJECT: "s1"}])
    write("assays.csv", [{"COMPOUND_ID": "1005", SUBJECT: "s1"}])
    task = SimpleNamespace(type="full_pipeline", result_path=str(tmp_path / "structures.csv"))
    _bind_subjects(task, _load_csv_records(tmp_path / "structures.csv", tmp_path), _load_csv_records(tmp_path / "assays.csv", tmp_path), tmp_path, locked=True)
    assert _load_csv_records(tmp_path / "assays.csv", tmp_path)[0][SUBJECT] == "s1"


def test_structure_tasks_are_left_alone(tmp_path):
    from types import SimpleNamespace
    from frontend.backend.main import _bind_subjects

    task = SimpleNamespace(type="structure_extraction", result_path=None)
    structures, assays = [{"COMPOUND_ID": "1005"}], []
    _bind_subjects(task, structures, assays, tmp_path)
    assert SUBJECT not in structures[0] and not list(tmp_path.iterdir())


def test_saving_a_renamed_record_updates_the_assay_identifier(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from frontend.backend import main as backend
    from frontend.backend.schemas import UpdateStructuresRequest

    def write(name, rows):
        with (tmp_path / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write("structures.csv", [{"RECORD_ID": "r1", "COMPOUND_ID": "1005", SUBJECT: "s1", "SMILES": "CCO"},
                             {"RECORD_ID": "r2", "COMPOUND_ID": "BMT-001", SUBJECT: "s2", "SMILES": "CCC"}])
    write("assays.csv", [{"COMPOUND_ID": "1005", SUBJECT: "s1", "IC50": "0.0014"}])
    task = SimpleNamespace(id="task-1", type="full_pipeline", status="completed", result_path=str(tmp_path / "structures.csv"), params={})
    monkeypatch.setattr(backend, "_get_task_or_404", lambda task_id: task)
    from frontend.backend.schemas import TaskStatusResponse

    monkeypatch.setattr(backend, "_task_reference", lambda current: TaskStatusResponse(
        task_id="task-1", type="full_pipeline", status="completed", progress=1.0, message="", pdf_id="", result_path=None, error=None,
        params={}, created_at="", updated_at=""))
    monkeypatch.setattr(backend, "_get_filtered_structures_csv_path", lambda current: tmp_path / "filtered_structures.csv")
    monkeypatch.setattr(backend, "_get_markush_relationships_path", lambda current: tmp_path / "markush_relationships.json")
    monkeypatch.setattr(backend, "_write_sar_review_report", lambda *args, **kwargs: None)
    monkeypatch.setattr(backend, "restore_sequences", lambda *args, **kwargs: None)
    monkeypatch.setattr(backend.task_manager, "update", lambda *args, **kwargs: task)

    records = backend._load_csv_records(tmp_path / "structures.csv", tmp_path)
    records[0] = {**records[0], "COMPOUND_ID": "Compound 1005"}
    result = backend._commit_structure_edit("task-1", UpdateStructuresRequest(records=records, base_revision="0", reason="user_edit", actor_session="probe"))

    assert [row["COMPOUND_ID"] for row in result.records] == ["Compound 1005", "BMT-001"]
    assays = backend._load_csv_records(tmp_path / "assays.csv", tmp_path)
    assert [(row["COMPOUND_ID"], row["SUBJECT_ID"], row["IC50"]) for row in assays] == [("Compound 1005", "s1", "0.0014")]
    events = [json.loads(path.read_text(encoding="utf-8")) for path in (tmp_path / "record_revisions").glob("*.json")]
    assert [change["compound_id"] for change in events[0]["changes"]] == ["Compound 1005"]


def test_an_unbound_assay_binds_once_its_identifier_matches_a_structure():
    structures = [{"COMPOUND_ID": "B-4", SUBJECT: "s1"}]
    assays = [{"COMPOUND_ID": "4", SUBJECT: "s2", "EC50": "c"}]
    assert assign_subjects(structures, assays) is False
    structures[0]["COMPOUND_ID"] = "4"
    assert assign_subjects(structures, assays) is True
    assert assays[0][SUBJECT] == "s1"
    assert assign_subjects(structures, assays) is False
    structures.append({"COMPOUND_ID": "4 ", SUBJECT: "s3"})
    assays.append({"COMPOUND_ID": "4"})
    assert assign_subjects(structures, assays) is True
    assert assays[1][SUBJECT] not in {"s1", "s3"}
    assert assays[0][SUBJECT] == "s1"


def test_backend_binds_unbound_assays_on_load(tmp_path):
    from types import SimpleNamespace
    from frontend.backend.main import _bind_subjects, _load_csv_records

    def write(name, rows):
        with (tmp_path / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write("structures.csv", [{"RECORD_ID": "r1", "COMPOUND_ID": "4", SUBJECT: "s1"}])
    write("assays.csv", [{"COMPOUND_ID": "4", SUBJECT: "s2", "EC50": "c"}])
    task = SimpleNamespace(type="full_pipeline", result_path=str(tmp_path / "structures.csv"))
    assays = _load_csv_records(tmp_path / "assays.csv", tmp_path)
    _bind_subjects(task, _load_csv_records(tmp_path / "structures.csv", tmp_path), assays, tmp_path, locked=True)
    assert _load_csv_records(tmp_path / "assays.csv", tmp_path)[0][SUBJECT] == "s1"
    assert assays[0]["EC50"] == "c"


def test_assay_identifiers_bind_through_the_alias_resolver():
    structures = [{"COMPOUND_ID": "4", SUBJECT: "s1"}, {"COMPOUND_ID": "B-21", SUBJECT: "s2"}]
    assays = [{"COMPOUND_ID": "Ex. No. 4"}, {"COMPOUND_ID": "B21"}, {"COMPOUND_ID": "21"}]
    assert assign_subjects(structures, assays) is True
    assert [row[SUBJECT] for row in assays] == ["s1", "s2", assays[2][SUBJECT]]
    assert assays[2][SUBJECT] not in {"s1", "s2"}
