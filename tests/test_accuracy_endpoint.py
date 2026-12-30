import os

import frontend.backend.main as backend


CSV = ("RECORD_ID,COMPOUND_ID,SMILES,STRUCTURE_TYPE,Mass,source_pages\n"
       "a,1,CCO,complete_compound,5,[3]\n"
       "b,2,CCN,complete_compound,7,[3]\n")


def _document(tmp_path):
    task = backend.task_manager.create("structure_extraction")
    task.status = "completed"
    task.result_path = str(tmp_path / "structures.csv")
    with backend.task_manager.database.transaction() as db:
        backend.task_manager.save(task, db, create=True)
    (tmp_path / "structures.csv").write_text(CSV, encoding="utf-8")
    return task, backend.task_manager.get(task.id)


def test_a_documents_accuracy_is_read_again_only_when_its_records_change(tmp_path, monkeypatch):
    _task, task = _document(tmp_path)
    loads = []
    original = backend._load_csv_records

    def counted(*args, **kwargs):
        loads.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(backend, "_load_csv_records", counted)
    backend._ACCURACY_CACHE.clear()

    first = backend._task_accuracy(task)
    second = backend._task_accuracy(task)
    assert len(loads) == 1 and first == second and second is not first
    assert (first["structure"]["total"], first["structure"]["drafts"], first["measurement"]["total"]) == (2, 0, 2)
    assert (first["revisions"], first["corrections"], first["task_id"]) == (0, 0, task.id)

    second["structure"]["total"] = 0
    assert backend._task_accuracy(task)["structure"]["total"] == 2
    os.utime(task.result_path, ns=(10 ** 15, 10 ** 15))
    assert backend._task_accuracy(task)["structure"]["total"] == 2
    assert len(loads) == 2
