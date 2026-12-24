from __future__ import annotations

from hashlib import sha256
from secrets import token_urlsafe
from time import time

from fastapi import HTTPException

from .task_connection import WORKBENCH_SESSION_SECONDS, require_connection, workbench_owner


PAIRING_SECONDS = 300


def _digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def connection_id(connection: str) -> str:
    return _digest(connection)[:16]


def issue_pairing(manager) -> dict:
    connection = require_connection(manager)
    code = f"BCI-{token_urlsafe(18)}"
    with manager.database.transaction() as db:
        db.execute("DELETE FROM task_credentials WHERE kind='jobs_code' AND (scope=? OR expires_at<=?)",
                   (connection, time()))
        db.execute("INSERT INTO task_credentials VALUES ('jobs_code', ?, ?, ?)",
                   (connection, _digest(code), time() + PAIRING_SECONDS))
    return {"code": code, "connection_id": connection_id(connection), "expires_in": PAIRING_SECONDS}


def link_jobs(manager, code: str) -> None:
    browser = workbench_owner(manager)
    if not browser:
        raise HTTPException(401, "Refresh the page and try again.")
    with manager.database.transaction() as db:
        now = time()
        source = db.execute("""
            DELETE FROM task_credentials
            WHERE kind='jobs_code' AND digest=? AND expires_at>?
              AND scope IN (SELECT digest FROM task_credentials WHERE kind='connection' AND scope=''
                            AND (expires_at IS NULL OR expires_at>?))
            RETURNING scope
        """, (_digest(code), now, now)).fetchone()
        if not source:
            raise HTTPException(404, "Pairing code invalid, expired or already used.")
        db.execute("INSERT OR REPLACE INTO task_credentials VALUES ('jobs_view', ?, ?, ?)",
                   (source["scope"], browser, now + WORKBENCH_SESSION_SECONDS))


def linked_connections(manager) -> dict[str, str]:
    browser = workbench_owner(manager)
    if not browser:
        return {}
    with manager.database.connect() as db:
        now = time()
        rows = db.execute("""
            SELECT link.scope FROM task_credentials AS link
            JOIN task_credentials AS agent ON agent.kind='connection' AND agent.scope='' AND agent.digest=link.scope
            WHERE link.kind='jobs_view' AND link.digest=? AND link.expires_at>?
              AND (agent.expires_at IS NULL OR agent.expires_at>?)
            ORDER BY link.expires_at DESC
        """, (browser, now, now))
        return {connection_id(row["scope"]): row["scope"] for row in rows}


def unlink_jobs(manager, identifier: str) -> None:
    connection = linked_connections(manager).get(identifier)
    if not connection:
        raise HTTPException(404, "Agent connection not found.")
    with manager.database.transaction() as db:
        db.execute("DELETE FROM task_credentials WHERE kind='jobs_view' AND scope=? AND digest=?",
                   (connection, workbench_owner(manager)))


def revoke_pairings(manager) -> None:
    connection = require_connection(manager)
    with manager.database.transaction() as db:
        db.execute("DELETE FROM task_credentials WHERE kind IN ('jobs_code', 'jobs_view') AND scope=?",
                   (connection,))
