import sys
import types
from pathlib import Path

sys.modules.setdefault("frontend.backend.celery_app", types.SimpleNamespace(
    celery_app=types.SimpleNamespace(task=lambda *args, **kwargs: (lambda fn: fn))))
from frontend.backend import celery_tasks


def test_failure_detail_keeps_the_traceback_tail():
    log = Path(__file__).parent / "child_stderr.log"
    log.write_text("loading model\nTraceback (most recent call last):\n  File \"app/main.py\", line 9, in <module>\n"
                   "ImportError: cannot import name 'Thing' from 'x'\n", encoding="utf-8")
    assert celery_tasks._child_failure_detail(str(log)) == (
        'Traceback (most recent call last):\n  File "app/main.py", line 9, in <module>\n'
        "ImportError: cannot import name 'Thing' from 'x'")
    assert celery_tasks._child_failure_detail(str(log.with_name("missing.log"))) == ""
    assert celery_tasks._child_failure_detail(None) == ""


def test_failure_detail_trims_noise_without_a_traceback():
    log = Path(__file__).parent / "child_noise.log"
    log.write_text("\n".join(["progress %d" % index for index in range(60)] + ["Killed"]) + "\n", encoding="utf-8")
    detail = celery_tasks._child_failure_detail(str(log))
    assert detail.endswith("Killed") and detail.startswith("progress") and len(detail) <= 2000
    log.unlink()
    Path(__file__).with_name("child_stderr.log").unlink()


def test_stopped_error_reports_the_exit_code():
    error = celery_tasks.ChildProcessStoppedError(1, " Traceback\nValueError: bad ")
    assert str(error) == "Task child process exited with code 1"
    assert error.detail == "Traceback\nValueError: bad"
    assert celery_tasks.ChildProcessStoppedError(2).detail == ""


def test_child_process_stderr_is_captured(tmp_path, monkeypatch):
    captured = {}

    class Manager:
        def get(self, task_id):
            return None

    class Child:
        pid = 4242

        def __init__(self, command, **kwargs):
            captured["stderr"] = kwargs["stderr"]

        def poll(self):
            with open(captured["stderr"].name, "a", encoding="utf-8") as handle:
                handle.write("Traceback (most recent call last):\nRuntimeError: boom\n")
            return 1

    import frontend.backend.main as main_module

    monkeypatch.setattr(main_module, "task_manager", Manager())
    monkeypatch.setattr(celery_tasks, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(celery_tasks.subprocess, "Popen", Child)
    monkeypatch.setattr(celery_tasks, "renew_execution_lock", lambda *args, **kwargs: True)
    try:
        celery_tasks._run_job_in_child("task", {"task_name": "full_pipeline"}, "lock")
    except celery_tasks.ChildProcessStoppedError as error:
        assert error.detail == "Traceback (most recent call last):\nRuntimeError: boom"
    else:
        raise AssertionError("expected ChildProcessStoppedError")
    assert not Path(captured["stderr"].name).exists()
