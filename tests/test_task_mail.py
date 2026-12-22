import re
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, Request

from frontend.backend import task_mail
from frontend.backend.task_connection import (
    WORKBENCH_COOKIE, can_manage_task, http_request, issue_workbench_session,
    remember_task, workbench_owner,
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
    mail.service.request_code(mail.address, "first")
    with pytest.raises(HTTPException) as error:
        mail.service.request_code(mail.address, "other")
    assert error.value.status_code == 429
    mail.clock[0] += 600
    with pytest.raises(HTTPException):
        mail.service.verify(mail.address, mail.code(), "first")
    mail.service.request_code(mail.address, "first")
    for _ in range(5):
        with pytest.raises(HTTPException):
            mail.service.verify(mail.address, "wrong", "first")
    with pytest.raises(HTTPException):
        mail.service.verify(mail.address, mail.code(), "first")


def test_browser_and_address_binding(mail):
    mail.service.request_code(mail.address, "first")
    with pytest.raises(HTTPException):
        mail.service.verify("eve@example.org", mail.code(), "first")
    mail.browser()
    with pytest.raises(HTTPException):
        mail.service.verify(mail.address, mail.code(), "first")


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
    address, subject, text = mail.outbox[-1]
    assert address == mail.address and "results are ready" in subject
    assert "report <1>.pdf" in text and "Assay records: 5" in text
    assert f"fullPipelineTask={task.id}&step=4" in text
    assert all(secret not in text for secret in (mail.address, workbench_owner(mail.manager), "token="))


def test_code_message(mail):
    mail.service.request_code(mail.address, "first")
    _, subject, text = mail.outbox[-1]
    assert "Editing access code" in subject and mail.code() not in subject
    assert mail.code() in text
    assert f"{mail.service.config.MAIL_CODE_SECONDS // 60} minutes" in text
    assert "Never share" in text


@pytest.mark.parametrize("status, title", [("failed", "Extraction failed"), ("canceled", "Extraction canceled")])
def test_unfinished_message(mail, status, title):
    task = mail.manager.create("full_pipeline", pdf_id="pdf")
    task.status = status
    mail.service.send_result(mail.address, task)
    _, subject, text = mail.outbox[-1]
    assert title in subject
    assert "Open task" in text and "step=1" in text
    assert "#recover" not in text and "Open results" not in text


def register_task(mail, status):
    owner = workbench_owner(mail.manager)
    task = mail.manager.create("full_pipeline", pdf_id="pdf", metadata={"browser_owner": owner})
    task.status = status
    with mail.manager.database.transaction() as db:
        mail.manager.save(task, db, create=True)
        mail.service.register(db, task.id, mail.address, owner)
    return task


@pytest.mark.parametrize("status", ["completed", "failed", "canceled"])
def test_access_precedes_outcome(mail, status):
    task = register_task(mail, status)
    assert mail.service.deliver_next()
    _, subject, text = mail.outbox[0]
    token = re.search(r"\b[a-f0-9]{64}\b", text)[0]
    assert token not in subject
    assert token not in re.search(r"https?://\S+", text)[0]
    assert mail.service.deliver_next()
    assert not mail.service.deliver_next()
    assert token not in "".join(mail.outbox[1])
    assert len(mail.outbox) == 2
    http_request.set(Request(dict(type="http", headers=[(b"authorization", f"Bearer {token}".encode())])))
    owner = task.metadata["browser_owner"]
    assert can_manage_task(mail.manager, None, owner, task.id)
    assert not can_manage_task(mail.manager, None, owner, "other")
    with mail.manager.database.connect() as db:
        assert token not in "".join(db.iterdump())


def test_access_retry(mail, monkeypatch):
    task = register_task(mail, "running")
    with monkeypatch.context() as patch:
        def fail(address, item, token):
            mail.outbox.append(token)
            raise TimeoutError()
        patch.setattr(mail.service, "send_access", fail)
        assert mail.service.deliver_next()
    assert not mail.service.deliver_next()
    mail.clock[0] += 60
    assert mail.service.deliver_next()
    assert mail.outbox[0] in mail.outbox[1][2]
    assert not mail.service.deliver_next()
    task.status = "completed"
    with mail.manager.database.transaction() as db:
        mail.manager.save(task, db)
    assert mail.service.deliver_next()
    assert "Open results" in mail.outbox[-1][2]


def test_submission_limit_rolls_back_task(mail):
    register_task(mail, "running")
    with pytest.raises(HTTPException) as error:
        register_task(mail, "running")
    assert error.value.status_code == 429
    with mail.manager.database.connect() as db:
        assert db.execute("SELECT count(*) FROM tasks").fetchone()[0] == 1


@pytest.mark.parametrize("status", ["pending", "running", "completed"])
def test_jobs_follow_browser_and_explicit_access(mail, status):
    manager = mail.manager
    owner = workbench_owner(manager)
    task = register_task(mail, status)
    with manager.database.transaction() as db:
        other = manager.create("patent_import", metadata={"browser_owner": owner})
        manager.save(other, db, create=True)
        manager.save(manager.create("full_pipeline"), db, create=True)
    assert mail.service.deliver_next()
    token = re.search(r"\b[a-f0-9]{64}\b", mail.outbox[0][2])[0]
    assert {row["task_id"] for row in manager.user_summaries(owner, None)} == {task.id, other.id}
    browser = mail.browser()
    cookie = http_request.get().headers["cookie"].encode()

    def visit(access_token=None):
        headers = [(b"cookie", cookie)]
        if access_token:
            headers.append((b"authorization", f"Bearer {access_token}".encode()))
        http_request.set(Request(dict(type="http", headers=headers)))

    assert not manager.user_summaries(browser, None)
    assert not can_manage_task(manager, None, owner, task.id)
    visit("0" * 64)
    with pytest.raises(HTTPException):
        remember_task(manager, task)
    visit(token)
    with pytest.raises(HTTPException):
        remember_task(manager, other)
    assert can_manage_task(manager, None, owner, task.id)
    assert not manager.user_summaries(browser, None)
    remember_task(manager, task)
    if status != "completed":
        manager.update(task.id, status="completed")
    visit()
    assert can_manage_task(manager, None, owner, task.id)
    assert not can_manage_task(manager, None, owner, other.id)
    assert [row["task_id"] for row in manager.user_summaries(browser, None)] == [task.id]
    assert not manager.user_summaries(mail.browser(), None)
    assert not manager.user_summaries(None, None)
    assert not can_manage_task(manager, None, owner, task.id)


def test_smtp_receipts(mail, monkeypatch):
    task = register_task(mail, "completed")
    messages = []

    class Relay(task_mail.NotificationSMTP):
        def __init__(self, *args, **kwargs):
            pass

        def __exit__(self, *args):
            pass

        def login(self, *args):
            pass

        def send_message(self, message):
            messages.append(message)
            self.data(message.as_bytes())

    monkeypatch.setattr(task_mail.smtplib.SMTP_SSL, "data", lambda *args: (250, b"Mail OK queued as test-123"))
    monkeypatch.setattr(task_mail, "NotificationSMTP", Relay)
    service = task_mail.TaskMail(mail.manager, mail.service.config, mail.service.filename)
    assert service.deliver_next()
    assert service.deliver_next()
    assert not service.deliver_next()
    with mail.manager.database.connect() as db:
        receipts = db.execute("SELECT * FROM mail_receipts WHERE task_id=? ORDER BY stage", (task.id,)).fetchall()
    assert [row["stage"] for row in receipts] == ["access", "result"]
    assert [row["message_id"] for row in receipts] == [message["Message-ID"] for message in messages]
    assert all(row["queue_id"] == "test-123" for row in receipts)
    assert all(message.get_content_type() == "text/plain" for message in messages)
    token = service.digest("task-access", task.id, mail.address)
    assert token in messages[0].get_content()
    assert token not in messages[1].get_content()


def test_harness_mail_grants_only_task_access(mail):
    from frontend.backend.task_connection import credential_digest, issue_connection, require_connection

    manager = mail.manager
    key = issue_connection(manager)
    owner = credential_digest(key)
    task = manager.create("full_pipeline", pdf_id="pdf", metadata={"connection": owner, "email_recovery": True})
    task.status = "awaiting_perception"
    with manager.database.transaction() as db:
        manager.save(task, db, create=True)
        mail.service.register(db, task.id, mail.address, owner)
    assert mail.service.deliver_next()
    assert not mail.service.deliver_next()
    token = re.search(r"\b[a-f0-9]{64}\b", mail.outbox[0][2])[0]
    browser = mail.browser()
    cookie = http_request.get().headers["cookie"].encode()

    def visit(path, credential=None):
        headers = [(b"cookie", cookie)]
        if credential:
            headers.append((b"authorization", f"Bearer {credential}".encode()))
        http_request.set(Request(dict(type="http", path=path, headers=headers)))

    visit("/access", token)
    with pytest.raises(HTTPException):
        require_connection(manager)
    assert not can_manage_task(manager, owner, None, "other")
    remember_task(manager, task)
    visit("/review")
    assert can_manage_task(manager, owner, None, task.id)
    assert [row["task_id"] for row in manager.user_summaries(browser, None)] == [task.id]
    for credential in (None, token):
        visit("/perception/answer", credential)
        assert not can_manage_task(manager, owner, None, task.id)
    visit("/perception/answer", key)
    assert can_manage_task(manager, owner, None, task.id)
    manager.update(task.id, status="completed")
    assert mail.service.deliver_next()
    assert not mail.service.deliver_next()
    assert all(key not in "".join(message) for message in mail.outbox)
    assert token not in "".join(mail.outbox[1])
