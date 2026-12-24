from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import HTTPException, Request

from frontend.backend import agent_jobs
from frontend.backend.task_connection import (
    WORKBENCH_COOKIE, can_manage_task, credential_digest, http_request, issue_connection,
    issue_workbench_session, workbench_owner,
)
from frontend.backend.task_database import TaskDatabase
from frontend.backend.task_manager import TaskManager


@pytest.fixture
def manager(tmp_path):
    token = http_request.set(None)
    yield TaskManager(TaskDatabase.initialize(tmp_path / "jobs.db"))
    http_request.reset(token)


def visit(browser=None, key=None):
    headers = []
    if browser:
        headers.append((b"cookie", f"{WORKBENCH_COOKIE}={browser}".encode()))
    if key:
        headers.append((b"authorization", f"Bearer {key}".encode()))
    http_request.set(Request({"type": "http", "headers": headers, "path": "/api/tasks"}))


def pair(manager, key):
    visit(key=key)
    return agent_jobs.issue_pairing(manager)


def add(manager, connection):
    task = manager.create("full_pipeline", metadata={"connection": credential_digest(connection)})
    with manager.database.transaction() as db:
        manager.save(task, db, create=True)
    return task.id


def listed(manager, browser):
    visit(browser)
    linked = set(agent_jobs.linked_connections(manager).values())
    rows = manager.user_summaries(workbench_owner(manager), None, linked=linked)
    return [r["task_id"] for r in rows]


def test_browser_lists_past_and_future_jobs_without_receiving_edit_access(manager):
    key = issue_connection(manager)
    browser = issue_workbench_session(manager)
    other = issue_workbench_session(manager)
    first = add(manager, key)
    add(manager, issue_connection(manager))
    invitation = pair(manager, key)
    assert key not in str(invitation)
    assert listed(manager, browser) == []
    agent_jobs.link_jobs(manager, invitation["code"])
    second = add(manager, key)
    assert listed(manager, browser) == [second, first]
    assert not can_manage_task(manager, credential_digest(key), None, first)
    assert listed(manager, other) == []
    with pytest.raises(HTTPException):
        agent_jobs.link_jobs(manager, invitation["code"])
    with pytest.raises(HTTPException):
        agent_jobs.unlink_jobs(manager, invitation["connection_id"])
    visit(browser)
    agent_jobs.unlink_jobs(manager, invitation["connection_id"])
    assert listed(manager, browser) == []
    assert len(manager.user_summaries(None, credential_digest(key))) == 2


def test_pairing_requires_both_credentials_and_expires(manager, monkeypatch):
    visit(key="0" * 64)
    with pytest.raises(HTTPException):
        agent_jobs.issue_pairing(manager)
    key = issue_connection(manager)
    old = pair(manager, key)
    current = pair(manager, key)
    with pytest.raises(HTTPException):
        agent_jobs.link_jobs(manager, current["code"])
    visit(issue_workbench_session(manager))
    with pytest.raises(HTTPException):
        agent_jobs.link_jobs(manager, old["code"])
    now = agent_jobs.time()
    monkeypatch.setattr(agent_jobs, "time", lambda: now + current["expires_in"])
    with pytest.raises(HTTPException):
        agent_jobs.link_jobs(manager, current["code"])
    assert not agent_jobs.linked_connections(manager)


def test_agent_revocation_removes_only_its_own_grants_and_codes(manager):
    keys = [issue_connection(manager) for _ in range(2)]
    browsers = [issue_workbench_session(manager) for _ in range(2)]
    first, second = [add(manager, key) for key in keys]
    for browser in browsers:
        for key in keys:
            invitation = pair(manager, key)
            visit(browser)
            agent_jobs.link_jobs(manager, invitation["code"])
        assert listed(manager, browser) == [second, first]
    pending = pair(manager, keys[0])
    agent_jobs.revoke_pairings(manager)
    for browser in browsers:
        assert listed(manager, browser) == [second]
        with pytest.raises(HTTPException):
            agent_jobs.link_jobs(manager, pending["code"])


def test_only_one_browser_can_claim_a_code(manager):
    code = pair(manager, issue_connection(manager))["code"]
    browsers = [issue_workbench_session(manager) for _ in range(2)]

    def claim(browser):
        visit(browser)
        try:
            agent_jobs.link_jobs(manager, code)
        except HTTPException as exc:
            return exc.status_code
        return 200

    with ThreadPoolExecutor(max_workers=2) as workers:
        assert sorted(workers.map(claim, browsers)) == [200, 404]
