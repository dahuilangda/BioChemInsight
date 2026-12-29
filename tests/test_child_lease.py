import sys
import types

import pytest

sys.modules.setdefault("frontend.backend.celery_app", types.SimpleNamespace(
    celery_app=types.SimpleNamespace(task=lambda *args, **kwargs: (lambda fn: fn))))
from frontend.backend import celery_tasks


class _Manager:
    def get(self, task_id):
        return types.SimpleNamespace(status="running", metadata={})

    def update(self, task_id, **fields):
        pass


class _Clock:
    now = 1000.0

    def monotonic(self):
        return self.now

    def time(self):
        return self.now

    def sleep(self, seconds):
        pass


class _Child:
    pid = 4242

    def __init__(self, command, **kwargs):
        pass

    def poll(self):
        celery_tasks.time.now += celery_tasks.TASK_CHILD_POLL_SECONDS
        return 0 if celery_tasks.time.now >= 1050.0 else None


def _run_child(monkeypatch, tmp_path, renew):
    import frontend.backend.main as main_module

    terminated = []
    monkeypatch.setattr(main_module, "task_manager", _Manager())
    monkeypatch.setattr(celery_tasks, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(celery_tasks, "execution_lease_seconds", lambda: 60.0)
    monkeypatch.setattr(celery_tasks, "renew_execution_lock", lambda task_id, token: renew(celery_tasks.time.now))
    monkeypatch.setattr(celery_tasks.subprocess, "Popen", _Child)
    monkeypatch.setattr(celery_tasks, "_terminate_child", lambda process, grace: terminated.append(process))
    monkeypatch.setattr(celery_tasks, "time", _Clock())
    return terminated


def test_the_lease_is_renewed_at_a_third_of_its_lifetime(monkeypatch, tmp_path):
    renewals = []
    _run_child(monkeypatch, tmp_path, lambda now: renewals.append(now) or True)

    celery_tasks._run_job_in_child("task", {"task_name": "full_pipeline"}, "lock")

    step = celery_tasks.TASK_CHILD_POLL_SECONDS
    assert len(renewals) == 2
    assert 1020 <= renewals[0] < 1020 + step and renewals[1] - renewals[0] >= 20


def test_a_lost_lease_stops_the_child(monkeypatch, tmp_path):
    terminated = _run_child(monkeypatch, tmp_path, lambda now: False)

    with pytest.raises(celery_tasks.ExecutionLeaseLostError):
        celery_tasks._run_job_in_child("task", {"task_name": "full_pipeline"}, "lock")
    assert len(terminated) == 1
