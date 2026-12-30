from __future__ import annotations

from contextvars import ContextVar
from hashlib import sha256
from secrets import compare_digest, token_hex
from time import time

from fastapi import HTTPException, Request


http_request: ContextVar[Request | None] = ContextVar("task_request", default=None)
REVIEW_LINK_SECONDS = 300
REVIEW_SESSION_SECONDS = 3600
WORKBENCH_COOKIE = "bci_workbench"
WORKBENCH_SESSION_SECONDS = 365 * 24 * 3600


def credential_digest(credential: str) -> str | None:
    if len(credential) != 64:
        return None
    try:
        value = bytes.fromhex(credential)
    except ValueError:
        return None
    return sha256(value).hexdigest() if len(value) == 32 else None


def bearer_digest(request: Request | None = None) -> str | None:
    request = request or http_request.get()
    if request is None:
        return None
    scheme, _, credential = request.headers.get("authorization", "").partition(" ")
    return credential_digest(credential) if scheme.lower() == "bearer" else None


def _save_credential(db, kind, scope, digest, expires_at=None):
    db.execute("INSERT INTO task_credentials VALUES (?, ?, ?, ?)", (kind, scope, digest, expires_at))


def _issue_credential(manager, kind, scope="", ttl=None):
    credential = token_hex(32)
    with manager.database.transaction() as db:
        now = time()
        db.execute("DELETE FROM task_credentials WHERE expires_at <= ?", (now,))
        _save_credential(db, kind, scope, credential_digest(credential), now + ttl if ttl else None)
    return credential


def _valid_credential(manager, kind, digest):
    with manager.database.connect() as db:
        return db.execute("""
            SELECT 1 FROM task_credentials
            WHERE kind = ? AND scope = '' AND digest = ? AND (expires_at IS NULL OR expires_at > ?)
        """, (kind, digest, time())).fetchone() is not None


def issue_connection(manager) -> str:
    return _issue_credential(manager, "connection")


def require_connection(manager) -> str:
    digest = bearer_digest()
    if not digest or not _valid_credential(manager, "connection", digest):
        raise HTTPException(status_code=401, detail="A task connection is required",
                            headers={"WWW-Authenticate": "Bearer"})
    return digest


def workbench_owner(manager) -> str | None:
    request = http_request.get()
    if request is None:
        return None
    if not hasattr(request.state, "workbench_owner"):
        digest = credential_digest(request.cookies.get(WORKBENCH_COOKIE, ""))
        request.state.workbench_owner = (
            digest if digest and _valid_credential(manager, "workbench", digest) else None
        )
    return request.state.workbench_owner


def issue_workbench_session(manager) -> str:
    return _issue_credential(manager, "workbench", ttl=WORKBENCH_SESSION_SECONDS)


def review_cookie_name(task_id: str) -> str:
    return f"bci_review_{task_id}"


def issue_review_link(manager, task_id: str) -> str:
    return _issue_credential(manager, "review_link", task_id, REVIEW_LINK_SECONDS)


def redeem_review_link(manager, task_id: str, code: str) -> str:
    digest = credential_digest(code)
    if not digest:
        raise HTTPException(status_code=404, detail="Review link expired or already used")
    session = token_hex(32)
    with manager.database.transaction() as db:
        now = time()
        redeemed = db.execute("""
            DELETE FROM task_credentials
            WHERE kind = 'review_link' AND scope = ? AND digest = ? AND expires_at > ?
        """, (task_id, digest, now))
        if not redeemed.rowcount:
            raise HTTPException(status_code=404, detail="Review link expired or already used")
        _save_credential(db, "review_session", task_id, credential_digest(session), now + REVIEW_SESSION_SECONDS)
    return session


def token_access(manager, task_id, owner, browser_owner):
    digest = bearer_digest()
    if not digest:
        return False
    request = http_request.get()
    if not owner or not compare_digest(digest, owner):
        if not (owner or browser_owner) or not task_id or "perception" in request.scope.get("path", "").split("/"):
            return False
        with manager.database.connect() as db:
            return bool(db.execute("SELECT 1 FROM task_credentials WHERE kind='mail_token' AND scope=? AND digest=?",
                                   (task_id, digest)).fetchone())
    if not hasattr(request.state, "connection_valid"):
        request.state.connection_valid = bool(_valid_credential(manager, "connection", digest))
    return request.state.connection_valid


def remember_task(manager, task):
    browser = workbench_owner(manager)
    if not browser:
        raise HTTPException(401, "Refresh the page and try again.")
    if not token_access(manager, task.id, task.metadata.get("connection"), task.metadata.get("browser_owner")):
        raise HTTPException(403, "This token does not grant access to this task.")
    with manager.database.transaction() as db:
        db.execute("INSERT OR REPLACE INTO task_credentials VALUES ('browser_edit', ?, ?, ?)",
                   (task.id, browser, time() + WORKBENCH_SESSION_SECONDS))


def can_manage_task(manager, owner: str | None, browser_owner: str | None, task_id: str | None = None) -> bool:
    request = http_request.get()
    if request is None or (owner is None and browser_owner is None):
        return True
    current = workbench_owner(manager)
    if current and browser_owner and compare_digest(current, browser_owner):
        return True
    if current and task_id and "perception" not in request.scope.get("path", "").split("/"):
        if not hasattr(request.state, "browser_grants"):
            with manager.database.connect() as db:
                rows = db.execute("""
                    SELECT scope FROM task_credentials
                    WHERE kind IN ('mail_edit', 'browser_edit') AND digest=? AND expires_at>?
                """, (current, time()))
                request.state.browser_grants = {row["scope"] for row in rows}
        if task_id in request.state.browser_grants:
            return True
    return token_access(manager, task_id, owner, browser_owner)


def can_access_task(manager, owner: str | None, browser_owner: str | None, task_id: str | None = None) -> bool:
    request = http_request.get()
    if request is not None and "perception" not in request.url.path.split("/"):
        if request.method in {"GET", "HEAD"}:
            return True
        route = getattr(request.scope.get("route"), "path", None)
        if request.method == "POST" and route in {"/api/tasks/{task_id}/exports", "/api/tasks/{task_id}/workspace",
                                                  "/api/tasks/{task_id}/assay-context"}:
            return True
    return can_manage_task(manager, owner, browser_owner, task_id)
