import hashlib
import hmac
import logging
import re
import secrets
import smtplib
import ssl
import threading
from email.message import EmailMessage
from email.utils import formataddr, formatdate, make_msgid
from time import time
from urllib.parse import urlencode

from fastapi import HTTPException

from .task_connection import WORKBENCH_SESSION_SECONDS, credential_digest, http_request, workbench_owner


log = logging.getLogger(__name__)
SCHEMA = """
CREATE TABLE IF NOT EXISTS task_mail (
    task_id TEXT PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
    address TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    due REAL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS task_mail_due ON task_mail(due) WHERE due IS NOT NULL;
CREATE TABLE IF NOT EXISTS mail_receipts (
    task_id TEXT NOT NULL REFERENCES task_mail(task_id) ON DELETE CASCADE,
    stage TEXT NOT NULL,
    accepted_at REAL NOT NULL,
    message_id TEXT PRIMARY KEY,
    queue_id TEXT
);
CREATE TABLE IF NOT EXISTS pending_access_mail (
    task_id TEXT PRIMARY KEY REFERENCES task_mail(task_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS mail_codes (
    scope TEXT PRIMARY KEY,
    digest TEXT NOT NULL,
    remaining INTEGER NOT NULL,
    expires REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS mail_limits (
    bucket TEXT NOT NULL,
    sent REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS mail_limits_bucket ON mail_limits(bucket, sent);
"""


def email_address(value):
    value = value.strip()
    if (len(value) > 254 or '..' in value or value.startswith('.') or '.@' in value
            or not re.fullmatch(r"[A-Za-z0-9._+%-]{1,64}@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+", value)):
        raise HTTPException(422, "Enter a valid email address.")
    return value


class NotificationSMTP(smtplib.SMTP_SSL):
    queue_id = None

    def data(self, msg):
        status, reply = super().data(msg)
        queued = re.search(rb"queued as ([\w.,+-]+)", reply, re.IGNORECASE)
        if status == 250 and queued:
            self.queue_id = queued[1].decode("ascii")
        return status, reply


class TaskMail:
    def __init__(self, manager, config, filename):
        self.wake = threading.Event()
        self.manager = manager
        self.database = manager.database
        self.config = config
        self.filename = filename
        self.secret = getattr(config, "MAIL_SECRET", "").encode()

    def start(self):
        stop = threading.Event()
        if self.enabled:
            with self.database.connect() as db:
                db.executescript(SCHEMA)
            threading.Thread(target=self.run, args=(stop,), name="result-mail", daemon=True).start()
        return stop

    @property
    def enabled(self):
        return len(self.secret) >= 32 and all(getattr(self.config, key, None) for key in ("SMTP_USER", "SMTP_HOST", "SMTP_PASS"))

    def require_enabled(self):
        if not self.enabled:
            raise HTTPException(503, "Email delivery is unavailable. Please try again later.")

    def owner(self):
        self.require_enabled()
        owner = workbench_owner(self.manager)
        if not owner:
            raise HTTPException(401, "Refresh the page and try again.")
        return owner

    def digest(self, *parts):
        return hmac.new(self.secret, "\0".join(parts).encode(), hashlib.sha256).hexdigest()

    def send(self, address, subject, text):
        cfg = self.config
        message = EmailMessage()
        message["From"] = formataddr((cfg.SMTP_SENDER_NAME, cfg.SMTP_USER))
        message["To"] = address
        message["Subject"] = subject
        message["Date"] = formatdate(localtime=False)
        message["Message-ID"] = make_msgid(domain=cfg.SMTP_USER.split("@")[-1])
        message.set_content(text, cte="quoted-printable")
        with NotificationSMTP(cfg.SMTP_HOST, cfg.SMTP_PORT,
                              context=ssl.create_default_context(), timeout=cfg.SMTP_TIMEOUT_SECONDS) as smtp:
            smtp.login(cfg.SMTP_USER, cfg.SMTP_PASS)
            smtp.send_message(message)
            return str(message["Message-ID"]), smtp.queue_id

    def check_limits(self, db, address, owner, now):
        client = http_request.get().client
        subjects = {"address": address.lower(), "browser": owner, "network": client.host if client else ""}
        db.execute("DELETE FROM mail_limits WHERE sent <= ?", (now - 3600,))
        for kind, maximum in self.config.MAIL_HOURLY_LIMITS.items():
            bucket = self.digest(kind, subjects[kind])
            delay = self.config.MAIL_RESEND_SECONDS if kind == "address" else 0
            count, last = db.execute("SELECT count(*), max(sent) FROM mail_limits WHERE bucket=?", (bucket,)).fetchone()
            if count >= maximum or (last and last + delay > now):
                raise HTTPException(429, "Too many requests. Please try again later.")
            db.execute("INSERT INTO mail_limits VALUES (?, ?)", (bucket, now))

    def register(self, db, task_id, address, owner):
        self.require_enabled()
        self.check_limits(db, address, owner, time())
        db.execute("INSERT INTO task_mail(task_id, address) VALUES (?, ?)", (task_id, address))
        db.execute("INSERT INTO pending_access_mail VALUES (?)", (task_id,))

    def request_code(self, address, task_id):
        owner = self.owner()
        address = email_address(address)
        scope = self.digest(owner, task_id, address)
        code = f"{secrets.randbelow(1000000):06d}"
        digest = self.digest(scope, code)
        now = time()
        with self.database.transaction() as db:
            self.check_limits(db, address, owner, now)
            db.execute("DELETE FROM mail_codes WHERE expires <= ?", (now,))
            db.execute("INSERT OR REPLACE INTO mail_codes VALUES (?, ?, ?, ?)",
                       (scope, digest, self.config.MAIL_CODE_ATTEMPTS, now + self.config.MAIL_CODE_SECONDS))
        title = "Editing access code"
        intro = "Enter this code in BioChemInsight to restore editing access."
        minutes = self.config.MAIL_CODE_SECONDS // 60
        try:
            self.send(address, f"BioChemInsight | {title}",
                      f"{intro}\n\n{code}\n\nThis code expires in {minutes} minutes. Never share it. "
                      "If you didn’t request it, you can ignore this email.")
        except (OSError, smtplib.SMTPException) as exc:
            with self.database.transaction() as db:
                db.execute("DELETE FROM mail_codes WHERE digest=?", (digest,))
            log.warning("Verification delivery failed (%s)", type(exc).__name__)
            raise HTTPException(503, "Email delivery failed. Please try again later.") from None

    def verify(self, address, code, task_id):
        owner = self.owner()
        address = email_address(address)
        scope = self.digest(owner, task_id, address)
        with self.database.transaction() as db:
            now = time()
            row = db.execute("SELECT digest FROM mail_codes WHERE scope=? AND remaining>0 AND expires>?",
                             (scope, now)).fetchone()
            valid = row and hmac.compare_digest(row["digest"], self.digest(scope, code))
            if valid:
                db.execute("DELETE FROM mail_codes WHERE scope=?", (scope,))
                db.execute("INSERT OR REPLACE INTO task_credentials VALUES ('mail_edit', ?, ?, ?)",
                           (task_id, owner, now + WORKBENCH_SESSION_SECONDS))
            elif row:
                db.execute("UPDATE mail_codes SET remaining=remaining-1 WHERE scope=?", (scope,))
        if not valid:
            raise HTTPException(400, "Invalid or expired code. Check your email or request a new code.")
        return address

    def recipient(self, task_id):
        self.owner()
        with self.database.connect() as db:
            row = db.execute("SELECT address FROM task_mail WHERE task_id=?", (task_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Email recovery is not enabled for this task.")
        return row["address"]

    def deliver_next(self):
        now = time()
        with self.database.transaction() as db:
            row = db.execute("""
                SELECT m.task_id, m.address, m.attempts, p.task_id IS NOT NULL AS initial
                FROM task_mail m JOIN tasks t ON t.id=m.task_id
                LEFT JOIN pending_access_mail p ON p.task_id=m.task_id
                WHERE m.due<=? AND (p.task_id IS NOT NULL OR
                    json_extract(t.summary, '$.status') IN ('completed','failed','canceled'))
                ORDER BY m.due LIMIT 1
            """, (now,)).fetchone()
            if not row:
                return False
            task_id = row["task_id"]
            lease = now + self.config.MAIL_LEASE_SECONDS
            db.execute("UPDATE task_mail SET due=? WHERE task_id=?", (lease, task_id))
            if row["initial"]:
                token = self.digest("task-access", task_id, row["address"])
                db.execute("INSERT OR IGNORE INTO task_credentials VALUES ('mail_token', ?, ?, NULL)",
                           (task_id, credential_digest(token)))
        due = None
        receipt = None
        try:
            task = self.manager.get(task_id)
            if task and not task.archived_at:
                if row["initial"]:
                    receipt = self.send_access(row["address"], task, token)
                else:
                    receipt = self.send_result(row["address"], task)
        except Exception as exc:
            log.warning("Task notification failed for %s (%s)", task_id, type(exc).__name__)
            if row["attempts"] < len(self.config.MAIL_RETRY_SECONDS):
                due = time() + self.config.MAIL_RETRY_SECONDS[row["attempts"]]
        with self.database.transaction() as db:
            if receipt:
                db.execute("""
                    INSERT INTO mail_receipts(task_id, stage, accepted_at, message_id, queue_id)
                    SELECT task_id, ?, ?, ?, ? FROM task_mail WHERE task_id=?
                """, ("access" if row["initial"] else "result", time(), *receipt, task_id))
            if row["initial"] and due is None:
                if db.execute("UPDATE task_mail SET due=0, attempts=0 WHERE task_id=? AND due=?",
                              (task_id, lease)).rowcount:
                    db.execute("DELETE FROM pending_access_mail WHERE task_id=?", (task_id,))
            else:
                db.execute("UPDATE task_mail SET due=?, attempts=attempts+1 WHERE task_id=? AND due=?",
                           (due, task_id, lease))
        return True

    def task_url(self, task, step):
        query = urlencode(dict(pdf=task.pdf_id, fullPipelineTask=task.id, step=step))
        return self.config.MAIL_PUBLIC_URL.rstrip("/") + "/workbench?" + query

    def document_name(self, task):
        filename = self.filename({"pdf_id": task.pdf_id}) or "PDF"
        return " ".join(filename.split())[:120]

    def send_access(self, address, task, token):
        name = self.document_name(task)
        text = (
            f"Your extraction for {name} has been submitted.\n\n"
            f"View task\n{self.task_url(task, 1)}\n\n"
            f"Access token\n{token}\n\n"
            "To edit your results on another device, open Review, select the lock and enter this token. "
            "Keep it private.\n\nBioChemInsight will email you when processing finishes."
        )
        return self.send(address, f"BioChemInsight | Access token for {name}", text)

    def send_result(self, address, task):
        name = self.document_name(task)
        if task.status == "completed":
            title = "Extraction results are ready"
            lines = [name]
            for key, label in (("structure_records_count", "Structure and sequence records"),
                               ("assay_records_count", "Assay records")):
                if key in task.params:
                    lines.append(f"{label}: {task.params[key]}")
            text = "\n".join(lines) + f"\n\nOpen results\n{self.task_url(task, 4)}\n\n"
            text += "To edit on another device, use the token from your submission email."
        else:
            canceled = task.status == "canceled"
            title = "Extraction canceled" if canceled else "Extraction failed"
            action = "Start a new extraction" if canceled else "Review the error and try again"
            text = f"{name}\n\n{action} in BioChemInsight.\n\nOpen task\n{self.task_url(task, 1)}"
        return self.send(address, f"BioChemInsight | {title}", text)

    def run(self, stop):
        while not stop.is_set():
            try:
                if self.deliver_next():
                    continue
            except Exception:
                log.exception("Task notification queue unavailable")
            self.wake.wait(self.config.MAIL_POLL_SECONDS)
            self.wake.clear()
