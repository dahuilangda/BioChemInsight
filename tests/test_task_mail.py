import re
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, Request

from frontend.backend import task_mail
from frontend.backend.task_connection import (
    WORKBENCH_COOKIE, can_manage_task, http_request, issue_workbench_session, workbench_owner,
)
from frontend.backend.task_database import TaskDatabase
from frontend.backend.task_manager import TaskManager


@pytest.fixture
def mail(tmp_path, monkeypatch):
    manager = TaskManager(TaskDatabase.initialize(tmp_path / "tasks.db"))
    import constants_example as defaults
    config = SimpleNamespace(**{key: value for key, value in vars(defaults).items() if key.startswith(("SMTP_", "MAIL_"))})
    config.MAIL_SECRET = "x" * 64
    config.SMTP_USER = "sender@example.org"
    config.SMTP_HOST = "test"
    config.SMTP_PASS = "test"
    service = task_mail.TaskMail(manager, config, lambda _: "report <1>.pdf")
    with manager.database.connect() as db:
        db.executescript(task_mail.SCHEMA)
    outbox = []
    monkeypatch.setattr(service, "send", lambda *args: outbox.append(args))
    clock = [int(task_mail.time())]
    monkeypatch.setattr(task_mail, "time", lambda: clock[0])
    marker = http_request.set(None)

    def browser():
        cookie = f"{WORKBENCH_COOKIE}={issue_workbench_session(manager)}"
        http_request.set(Request(dict(type="http", headers=[(b"cookie", cookie.encode())])))
        return workbench_owner(manager)

    browser()
    yield SimpleNamespace(service=service, manager=manager, clock=clock, browser=browser,
                          outbox=outbox, address="alice@example.org",
                          code=lambda: re.search(r"\b[0-9]{6}\b", outbox[-1][2])[0])
    http_request.reset(marker)


def test_scope_and_replay(mail):
    owner = workbench_owner(mail.manager)
    mail.browser()
    mail.service.request_code(mail.address, "first")
    code = mail.code()
    with pytest.raises(HTTPException):
        mail.service.verify(mail.address, code, "second")
    mail.service.verify(mail.address, code, "first")
    with pytest.raises(HTTPException):
        mail.service.verify(mail.address, code, "first")
    assert can_manage_task(mail.manager, None, owner, "first")
    assert not can_manage_task(mail.manager, None, owner, "second")
    mail.browser()
    assert not can_manage_task(mail.manager, None, owner, "first")


def test_expiry_and_rate_limit(mail):
    mail.service.request_code(mail.address)
    with pytest.raises(HTTPException) as error:
        mail.service.request_code(mail.address, "other")
    assert error.value.status_code == 429
    mail.clock[0] += 600
    with pytest.raises(HTTPException):
        mail.service.verify(mail.address, mail.code())
    mail.service.request_code(mail.address)
    for _ in range(5):
        with pytest.raises(HTTPException):
            mail.service.verify(mail.address, "wrong")
    with pytest.raises(HTTPException):
        mail.service.verify(mail.address, mail.code())


def test_browser_and_address_binding(mail):
    mail.service.request_code(mail.address)
    with pytest.raises(HTTPException):
        mail.service.verify("eve@example.org", mail.code())
    mail.browser()
    with pytest.raises(HTTPException):
        mail.service.verify(mail.address, mail.code())


@pytest.mark.parametrize("address", ["", "a", "a@b", "a@b.com\nCc: bad@example.org", "a..b@test.org"])
def test_bad_addresses(address):
    with pytest.raises(HTTPException):
        task_mail.email_address(address)


def test_delivery_retry_and_cleanup(mail, monkeypatch):
    task = mail.manager.create("full_pipeline", pdf_id="pdf")
    with mail.manager.database.transaction() as db:
        mail.manager.save(task, db, create=True)
        db.execute("INSERT INTO task_mail(task_id,address) VALUES (?,?)", (task.id, mail.address))
    assert not mail.service.deliver_next()
    task.status = "completed"
    with mail.manager.database.transaction() as db:
        mail.manager.save(task, db)
    with monkeypatch.context() as patch:
        def fail(*args):
            raise TimeoutError()
        patch.setattr(mail.service, "send_result", fail)
        assert mail.service.deliver_next()
        assert not mail.service.deliver_next()
    mail.clock[0] += 60
    monkeypatch.setattr(mail.service, "send_result", lambda address, item: mail.outbox.append((address, item.id)))
    assert mail.service.deliver_next()
    assert not mail.service.deliver_next()
    assert mail.outbox == [(mail.address, task.id)]
    with mail.manager.database.transaction() as db:
        db.execute("DELETE FROM tasks WHERE id=?", (task.id,))
        assert not db.execute("SELECT * FROM task_mail").fetchall()

def test_notification_links_do_not_grant_access(mail):
    task = mail.manager.create("full_pipeline", pdf_id="pdf", params={"assay_records_count": 5})
    task.status = "completed"
    mail.service.send_result(mail.address, task)
    address, subject, text, html = mail.outbox[-1]
    assert address == mail.address and "results are ready" in subject
    assert "report &lt;1&gt;.pdf" in html and "Assay records: 5" in text
    assert f"fullPipelineTask={task.id}&step=4#recover" in text
    assert all(secret not in text + html for secret in (mail.address, workbench_owner(mail.manager), "token="))


@pytest.mark.parametrize("task_id, title", [("", "Verify your email"), ("first", "Restore editing access")])
def test_code_message(mail, task_id, title):
    mail.service.request_code(mail.address, task_id)
    _, subject, text, html = mail.outbox[-1]
    assert title in subject and mail.code() not in subject
    for body in (text, html):
        assert mail.code() in body
        assert f"{mail.service.config.MAIL_CODE_SECONDS // 60} minutes" in body
        assert "Never share" in body


@pytest.mark.parametrize("status, title", [("failed", "couldn’t finish"), ("canceled", "was canceled")])
def test_unfinished_message(mail, status, title):
    task = mail.manager.create("full_pipeline", pdf_id="pdf")
    task.status = status
    mail.service.send_result(mail.address, task)
    _, subject, text, html = mail.outbox[-1]
    assert title in subject
    for body in (text, html):
        assert "Open task" in body and "step=1" in body
        assert "#recover" not in body and "Open results" not in body
