from __future__ import annotations

from contextvars import ContextVar
from hashlib import sha256
from secrets import compare_digest, token_hex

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


def workbench_owner(manager) -> str | None:
    request = http_request.get()
    if request is None:
        return None
    if not hasattr(request.state, "workbench_owner"):
        digest = credential_digest(request.cookies.get(WORKBENCH_COOKIE, ""))
        request.state.workbench_owner = (
            digest if digest and manager.redis.exists(f"{manager.key_prefix}:workbench_session:{digest}") else None
        )
    return request.state.workbench_owner


def issue_workbench_session(manager) -> str:
    credential = token_hex(32)
    manager.redis.set(f"{manager.key_prefix}:workbench_session:{credential_digest(credential)}",
                      "1", ex=WORKBENCH_SESSION_SECONDS)
    return credential


def review_cookie_name(task_id: str) -> str:
    return f"bci_review_{task_id}"


def issue_review_link(manager, task_id: str) -> str:
    code = token_hex(32)
    manager.redis.set(f"{manager.key_prefix}:review_link:{task_id}:{credential_digest(code)}",
                      "1", ex=REVIEW_LINK_SECONDS)
    return code


_REDEEM_REVIEW_LINK = """
if redis.call('DEL', KEYS[1]) == 0 then return 0 end
redis.call('SET', KEYS[2], '1', 'EX', ARGV[1])
return 1
"""


def redeem_review_link(manager, task_id: str, code: str) -> str:
    digest = credential_digest(code)
    if not digest:
        raise HTTPException(status_code=404, detail="Review link expired or already used")
    session = token_hex(32)
    redeemed = manager.redis.eval(
        _REDEEM_REVIEW_LINK, 2,
        f"{manager.key_prefix}:review_link:{task_id}:{digest}",
        f"{manager.key_prefix}:review_session:{task_id}:{credential_digest(session)}",
        REVIEW_SESSION_SECONDS,
    )
    if not redeemed:
        raise HTTPException(status_code=404, detail="Review link expired or already used")
    return session


def can_access_task(
    manager, task_id: str, owner: str | None, review_task_id: str | None = None,
    browser_owner: str | None = None,
) -> bool:
    request = http_request.get()
    if request is None:
        return True
    if browser_owner is not None:
        current = workbench_owner(manager)
        return bool(current and compare_digest(current, browser_owner))
    if owner is None:
        return True
    digest = bearer_digest(request)
    if digest and compare_digest(digest, owner):
        if not hasattr(request.state, "connection_valid"):
            request.state.connection_valid = bool(manager.redis.exists(f"{manager.key_prefix}:task_connection:{digest}"))
        return request.state.connection_valid
    path = request.url.path.split("/")
    if "perception" in path:
        return False
    if request.method not in {"GET", "HEAD"} and not (request.method == "POST" and path[-1] == "exports"):
        return False
    scope = review_task_id or task_id
    session = credential_digest(request.cookies.get(review_cookie_name(scope), ""))
    return bool(session and manager.redis.exists(f"{manager.key_prefix}:review_session:{scope}:{session}"))
