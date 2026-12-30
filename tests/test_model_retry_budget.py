import json

import pytest

from utils import model_harness as h


def _run(monkeypatch, responses, *, retry=2, audit_path=None):
    monkeypatch.setattr(h, "TASK_CIRCUIT_BREAKER_ENABLED", False)
    calls = []

    def operation():
        item = responses[min(len(calls), len(responses) - 1)]
        calls.append(item)
        if isinstance(item, BaseException):
            raise item
        return item

    outcome = None
    try:
        outcome = h.run_json_task(task_name="budget", channel="text", operation=operation,
                                  parser=lambda text: h.require_json_object(text, "budget"),
                                  retry=retry, retry_delays=[0] * retry, audit_path=audit_path)
    except Exception as exc:
        outcome = exc
    return outcome, len(calls)


def test_a_transport_timeout_is_asked_once_more(monkeypatch):
    outcome, calls = _run(monkeypatch, [TimeoutError("Request timed out."), '{"ok": true}'])
    assert outcome == {"ok": True} and calls == 2


def test_a_call_that_stalls_again_fails_as_a_timeout(monkeypatch):
    outcome, calls = _run(monkeypatch, [TimeoutError("Request timed out.")])
    assert isinstance(outcome, h.ModelTimeoutError) and calls == 2
    assert "after 2 attempts" in str(outcome)


def test_a_timeout_leaves_the_contract_attempts_intact(monkeypatch):
    outcome, calls = _run(monkeypatch, [TimeoutError("Request timed out."), "{broken", "{broken"])
    assert isinstance(outcome, h.ModelContractError) and calls == 3


def test_an_expired_call_is_not_asked_again(monkeypatch):
    outcome, calls = _run(monkeypatch, [h.ModelTimeoutError("exceeded its deadline"), '{"ok": true}'])
    assert isinstance(outcome, h.ModelTimeoutError) and calls == 1


def test_each_reask_is_audited_as_its_own_attempt(tmp_path, monkeypatch):
    path = tmp_path / "audit.jsonl"
    _run(monkeypatch, [TimeoutError("Request timed out."), '{"ok": true}'], audit_path=path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(row["ok"], row["attempts"], row["error_type"]) for row in rows] == [
        (False, 1, "timeout"), (True, 2, "")]
