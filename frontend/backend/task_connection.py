from __future__ import annotations

from contextvars import ContextVar
from hashlib import sha256
from secrets import compare_digest, token_hex

from fastapi import HTTPException, Request


http_request: ContextVar[Request | None] = ContextVar("task_request", default=None)
REVIEW_LINK_SECONDS = 300
REVIEW_SESSION_SECONDS = 3600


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


def issue_connection(manager) -> str:
    credential = token_hex(32)
    manager.redis.set(f"{manager.key_prefix}:task_connection:{credential_digest(credential)}", "1")
    return credential


def require_connection(manager) -> str:
    digest = bearer_digest()
    if not digest or not manager.redis.exists(f"{manager.key_prefix}:task_connection:{digest}"):
        raise HTTPException(status_code=401, detail="A task connection is required",
                            headers={"WWW-Authenticate": "Bearer"})
    return digest


def review_cookie_name(task_id: str) -> str:
    return f"bci_review_{task_id}"


def issue_review_link(manager, task_id: str) -> str:
    code = token_hex(32)
    manager.redis.set(f"{manager.key_prefix}:review_link:{task_id}:{credential_digest(code)}",
                      "1", ex=REVIEW_LINK_SECONDS)
    return code


def redeem_review_link(manager, task_id: str, code: str) -> str:
    digest = credential_digest(code)
    if not digest or not manager.redis.getdel(f"{manager.key_prefix}:review_link:{task_id}:{digest}"):
        raise HTTPException(status_code=404, detail="Review link expired or already used")
    session = token_hex(32)
    manager.redis.set(f"{manager.key_prefix}:review_session:{task_id}:{credential_digest(session)}",
                      "1", ex=REVIEW_SESSION_SECONDS)
    return session


def can_access_task(manager, task_id: str, owner: str | None, review_task_id: str | None = None) -> bool:
    request = http_request.get()
    if owner is None or request is None:
        return True
    digest = bearer_digest(request)
    if digest and compare_digest(digest, owner):
        return True
    path = request.url.path.split("/")
    if "perception" in path:
        return False
    if request.method not in {"GET", "HEAD"} and not (request.method == "POST" and path[-1] == "exports"):
        return False
    scope = review_task_id or task_id
    session = credential_digest(request.cookies.get(review_cookie_name(scope), ""))
    return bool(session and manager.redis.exists(f"{manager.key_prefix}:review_session:{scope}:{session}"))
