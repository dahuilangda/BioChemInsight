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
from html import escape
from time import time
from urllib.parse import urlencode

from fastapi import HTTPException

from .task_connection import WORKBENCH_SESSION_SECONDS, http_request, workbench_owner


log = logging.getLogger(__name__)
SCHEMA = """
CREATE TABLE IF NOT EXISTS task_mail (
    task_id TEXT PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
    address TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    due REAL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS task_mail_due ON task_mail(due) WHERE due IS NOT NULL;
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


class TaskMail:
    def __init__(self, manager, config, filename):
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

    def owner(self):
        if not self.enabled:
            raise HTTPException(503, "Email is unavailable. You can submit without email.")
        owner = workbench_owner(self.manager)
        if not owner:
            raise HTTPException(401, "Refresh the page and try again.")
        return owner

    def digest(self, *parts):
        return hmac.new(self.secret, "\0".join(parts).encode(), hashlib.sha256).hexdigest()

    def send(self, address, subject, text, html=None):
        cfg = self.config
        message = EmailMessage()
        message["From"] = formataddr((cfg.SMTP_SENDER_NAME, cfg.SMTP_USER))
        message["To"] = address
        message["Subject"] = subject
        message["Date"] = formatdate(localtime=False)
        message["Message-ID"] = make_msgid(domain=cfg.SMTP_USER.split("@")[-1])
        message.set_content(text)
        if html:
            message.add_alternative(html, subtype="html")
        with smtplib.SMTP_SSL(cfg.SMTP_HOST, cfg.SMTP_PORT,
                              context=ssl.create_default_context(), timeout=cfg.SMTP_TIMEOUT_SECONDS) as smtp:
            smtp.login(cfg.SMTP_USER, cfg.SMTP_PASS)
            smtp.send_message(message)

    def request_code(self, address, task_id=""):
        owner = self.owner()
        address = email_address(address)
        scope = self.digest(owner, task_id, address)
        code = f"{secrets.randbelow(1000000):06d}"
        digest = self.digest(scope, code)
        now = time()
        client = http_request.get().client
        subjects = {"address": address.lower(), "browser": owner, "network": client.host if client else ""}
        with self.database.transaction() as db:
            db.execute("DELETE FROM mail_limits WHERE sent <= ?", (now - 3600,))
            db.execute("DELETE FROM mail_codes WHERE expires <= ?", (now,))
            for kind, maximum in self.config.MAIL_HOURLY_LIMITS.items():
                bucket = self.digest(kind, subjects[kind])
                delay = self.config.MAIL_RESEND_SECONDS if kind == "address" else 0
                count, last = db.execute("SELECT count(*), max(sent) FROM mail_limits WHERE bucket=?", (bucket,)).fetchone()
                if count >= maximum or (last and last + delay > now):
                    raise HTTPException(429, "Too many requests. Please wait before sending another code.")
                db.execute("INSERT INTO mail_limits VALUES (?, ?)", (bucket, now))
            db.execute("INSERT OR REPLACE INTO mail_codes VALUES (?, ?, ?, ?)",
                       (scope, digest, self.config.MAIL_CODE_ATTEMPTS, now + self.config.MAIL_CODE_SECONDS))
        purpose = f"restore editing for task {task_id}" if task_id else "confirm your email for extraction results"
        try:
            self.send(address, "BioChemInsight verification code",
                      f"Use {code} to {purpose}.\n\nThis code expires in {self.config.MAIL_CODE_SECONDS // 60} minutes. "
                      "Do not share it. If you did not request it, ignore this email.")
        except (OSError, smtplib.SMTPException) as exc:
            with self.database.transaction() as db:
                db.execute("DELETE FROM mail_codes WHERE digest=?", (digest,))
            log.warning("Verification delivery failed (%s)", type(exc).__name__)
            raise HTTPException(503, "Email delivery failed. Please try again later.") from None

    def verify(self, address, code, task_id=""):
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
                if task_id:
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
        with self.database.connect() as db:
            row = db.execute("""
                SELECT m.task_id, m.address, m.attempts, m.due FROM task_mail m JOIN tasks t ON t.id=m.task_id
                WHERE m.due<=? AND json_extract(t.summary, '$.status') IN ('completed','failed','canceled')
                ORDER BY m.due LIMIT 1
            """, (now,)).fetchone()
        if not row:
            return False
        task_id = row["task_id"]
        with self.database.transaction() as db:
            if not db.execute("UPDATE task_mail SET due=? WHERE task_id=? AND due=?",
                              (now + self.config.MAIL_LEASE_SECONDS, task_id, row["due"])).rowcount:
                return True
        due = None
        try:
            task = self.manager.get(task_id)
            if task and not task.archived_at:
                self.send_result(row["address"], task)
        except Exception as exc:
            log.warning("Task notification failed for %s (%s)", task_id, type(exc).__name__)
            if row["attempts"] < len(self.config.MAIL_RETRY_SECONDS):
                due = now + self.config.MAIL_RETRY_SECONDS[row["attempts"]]
        with self.database.transaction() as db:
            db.execute("UPDATE task_mail SET due=?, attempts=attempts+1 WHERE task_id=?", (due, task_id))
        return True

    def send_result(self, address, task):
        filename = self.filename({"pdf_id": task.pdf_id}) or "PDF"
        complete = task.status == "completed"
        query = urlencode(dict(pdf=task.pdf_id, fullPipelineTask=task.id, step=4 if complete else 1))
        url = self.config.MAIL_PUBLIC_URL.rstrip("/") + "/workbench?" + query
        subject = f"BioChemInsight extraction {task.status}"
        summary = f"{filename}\nStatus: {task.status}"
        if complete:
            for key, label in (("structure_records_count", "Structure and sequence records"),
                               ("assay_records_count", "Assay records")):
                if key in task.params:
                    summary += f"\n{label}: {task.params[key]}"
        links = [("Open results" if complete else "Open task", url)]
        if complete:
            links.append(("Restore editing access", url + "#recover"))
        text = summary + "\n\n" + "\n".join(f"{label}: {link}" for label, link in links)
        style = ("background:#315e97;color:white;padding:10px 16px;display:inline-block;"
                 "border-radius:6px;text-decoration:none")
        buttons = "".join(f'<p><a style="{style}" href="{escape(link)}">{label}</a></p>' for label, link in links)
        body = "<br>".join(escape(line) for line in summary.splitlines())
        self.send(address, subject, text, f"<h2>{subject}</h2><p>{body}</p>{buttons}")

    def run(self, stop):
        while not stop.is_set():
            try:
                if self.deliver_next():
                    continue
            except Exception:
                log.exception("Task notification queue unavailable")
            stop.wait(self.config.MAIL_POLL_SECONDS)
