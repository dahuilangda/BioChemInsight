from datetime import datetime

from frontend.backend import task_paths
from frontend.backend.task_database import TaskDatabase
from frontend.backend.task_manager import TaskManager


def test_task_directory_uses_creation_day(tmp_path, monkeypatch):
    manager = TaskManager(TaskDatabase.initialize(tmp_path / "tasks.db"))
    monkeypatch.setattr(task_paths, "task_database", lambda: manager.database)
    monkeypatch.setattr(task_paths, "TASK_OUTPUT_ROOT", tmp_path)
    task = manager.create("full_pipeline")
    task.created_at = datetime(2026, 12, 31, 23, 59)
    folder = tmp_path / "2026-12-31" / task.id
    assert task_paths.task_directory(task.id, task.created_at) == folder
    with manager.database.transaction() as db:
        manager.save(task, db, create=True)
    assert task_paths.task_directory(task.id) == folder
    assert task_paths.artifact_task_id(folder.relative_to(tmp_path) / "image.png") == task.id
    legacy = tmp_path / task.id
    legacy.mkdir()
    assert task_paths.task_directory(task.id) == legacy
    assert task_paths.artifact_task_id(legacy.relative_to(tmp_path) / "image.png") == task.id
