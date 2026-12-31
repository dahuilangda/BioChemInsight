from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from unittest import TestCase
from unittest.mock import patch

from fastapi import HTTPException

from frontend.backend import work_queue
from frontend.backend.task_connection import issue_review_link, redeem_review_link
from frontend.backend.task_database import TaskDatabase
from frontend.backend.task_manager import TaskManager


class TaskStorageTest(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "tasks.sqlite3"
        database = TaskDatabase.initialize(self.path)
        self.manager = TaskManager(database)
        self.enterContext(patch.object(work_queue, "task_database", return_value=database))

    def enqueue(self, partition="pdf:doc"):
        task = self.manager.create("full_pipeline")
        with self.manager.database.transaction() as db:
            self.manager.save(task, db, create=True)
            work_queue.enqueue_task(task.id, task.type, partition, transaction=db)
        return task

    def test_registration_and_job_rollback_together(self):
        with self.assertRaises(ValueError):
            with self.manager.database.transaction() as db:
                task = self.manager.create("full_pipeline")
                self.manager.save(task, db, create=True)
                work_queue.enqueue_task(task.id, task.type, "pdf:doc", transaction=db)
                raise ValueError("transaction interrupted")
        self.assertIsNone(self.manager.get(task.id))
        self.assertIsNone(work_queue.get_job(task.id))

    def test_claim_survives_reopen_and_expired_delivery_is_fenced(self):
        first = self.enqueue()
        second = self.enqueue()
        with ThreadPoolExecutor(max_workers=4) as pool:
            claims = pool.map(lambda _: work_queue.claim_next_job(4, 4, ()), range(4))
            job, = [claim for claim in claims if claim is not None]
        self.assertEqual(first.id, job["task_id"])
        claim = job["claim_id"]
        token = work_queue.acquire_execution_lock(first.id, claim_id=claim)
        self.assertTrue(token)
        reopened = TaskManager(TaskDatabase(self.path))
        self.assertEqual(first.id, reopened.get(first.id).id)
        self.assertFalse(work_queue.requeue_front(first.id, claim, manager=reopened))
        reopened.update(first.id, status="running")
        with reopened.database.transaction() as db:
            db.execute("UPDATE queue_jobs SET lease_until = ? WHERE task_id = ?", (time() - 1, first.id))
        self.assertTrue(work_queue.requeue_front(first.id, claim, manager=reopened))
        replacement = work_queue.claim_next_job(4, 4, ())
        self.assertEqual(first.id, replacement["task_id"])
        work_queue.finish_execution(first.id, token)
        self.assertIsNone(work_queue.acquire_execution_lock(first.id, claim_id=claim))
        token = work_queue.acquire_execution_lock(first.id, claim_id=replacement["claim_id"])
        self.assertTrue(token)
        work_queue.finish_execution(first.id, token)
        self.assertEqual(second.id, work_queue.claim_next_job(4, 4, ())["task_id"])

    def test_waiting_job_resumes_once_with_same_id(self):
        task = self.enqueue()
        job = work_queue.claim_next_job(4, 4, ())
        token = work_queue.acquire_execution_lock(task.id, claim_id=job["claim_id"])
        self.manager.update(task.id, status="awaiting_perception")
        self.assertFalse(work_queue.queue_perception_resume(
            self.manager, task.id, task.type, "pdf:doc", args=[],
        ))
        work_queue.finish_execution(task.id, token)
        self.assertTrue(work_queue.queue_perception_resume(
            self.manager, task.id, task.type, "pdf:doc", args=[],
        ))
        self.assertFalse(work_queue.queue_perception_resume(
            self.manager, task.id, task.type, "pdf:doc", args=[],
        ))
        self.assertEqual("pending", self.manager.get(task.id).status)
        self.assertEqual(task.id, work_queue.claim_next_job(4, 4, ())["task_id"])

    def test_failed_job_resumes_in_place_with_reset_progress(self):
        task = self.enqueue()
        job = work_queue.claim_next_job(4, 4, ())
        token = work_queue.acquire_execution_lock(task.id, claim_id=job["claim_id"])
        work_queue.finish_execution(task.id, token)
        self.manager.update(task.id, status="failed", progress=0.6, params={"measurement_review_failures": [97]})
        self.assertTrue(work_queue.queue_perception_resume(
            self.manager, task.id, task.type, "pdf:doc", args=[], resumable_statuses=frozenset({"failed", "canceled"})))
        resumed = self.manager.get(task.id)
        self.assertEqual(("pending", 0.0, "Resume queued"), (resumed.status, resumed.progress, resumed.message))
        self.assertNotIn("measurement_review_failures", resumed.params)
        self.assertEqual(task.id, work_queue.claim_next_job(4, 4, ())["task_id"])

    def test_review_link_is_single_use_after_reopen(self):
        task = self.enqueue()
        code = issue_review_link(self.manager, task.id)
        reopened = TaskManager(TaskDatabase(self.path))
        self.assertTrue(redeem_review_link(reopened, task.id, code))
        with self.assertRaises(HTTPException):
            redeem_review_link(reopened, task.id, code)
