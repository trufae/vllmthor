"""Tests for opt-in normal capture and independently graded retries."""

import json
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlsplit

from oracles import request_key
from router import Router
from store import Store
from test_router import QuietHandler, Stub, body, listen, request
from worker import Worker
from workflow import write


class WorkerTests(unittest.TestCase):
    def test_normal_capture_filter_and_opt_out(self):
        with tempfile.TemporaryDirectory() as tmp, listen(
            Stub, answer=lambda req: dict(content="PASS"), pause=0, seen=[],
        ) as primary:
            root = Path(tmp)
            eligible = body(prompt="Check source")
            write(root / "oracles.json", [dict(request_sha256=request_key(eligible), domain="facts", group="repo",
                                              evidence="Inspected source", expected_text="PASS")])
            config = root / "router.toml"
            config.write_text(
                'default="primary"\nauto_approve_oracles="oracles.json"\n'
                f'[backends.primary]\nurl="{primary}"\nmodel="primary"\n'
                '[learning]\ncapture="normal"\ncapture_pattern="^Check "'
            )
            store = Store(root / "state")
            with listen(QuietHandler, router=Router(config, store)) as endpoint:
                for payload in (dict(eligible, store=False), body(prompt="Private discussion")):
                    with request(endpoint, payload) as response:
                        self.assertIsNone(response.headers.get("X-Learn-Turn"))
                        response.read()
                with request(endpoint, dict(eligible, stream=True)) as response:
                    self.assertIsNotNone(response.headers.get("X-Learn-Turn"))
                    response.read()
            example, = store.examples("facts")
            self.assertEqual(example["answer"]["content"], "PASS")
            self.assertFalse(store.pending())

    def test_worker_requires_oracle_checks_and_records_teacher(self):
        teacher_calls = []
        with (tempfile.TemporaryDirectory() as tmp,
              listen(Stub, answer=lambda req: dict(content="FAIL"), pause=0, seen=[]) as primary,
              listen(Stub, answer=lambda req: dict(content="PASS"), pause=0, seen=teacher_calls) as teacher):
            root = Path(tmp)
            approved = body(prompt="Check first recorded status")
            rejected = body(prompt="Check second recorded status")
            private = body(prompt="Ordinary private conversation without an answer key")
            write(root / "oracles.json", [
                dict(request_sha256=request_key(payload), domain="facts", group="repo",
                     evidence="Inspected source", expected_text=expected)
                for payload, expected in ((approved, "PASS"), (rejected, "UNKNOWN"))
            ])
            config = root / "router.toml"
            config.write_text(
                'default="primary"\nauto_approve_oracles="oracles.json"\n'
                f'[backends.primary]\nurl="{primary}"\nmodel="primary"\n'
                f'[backends.teacher]\nurl="{teacher}"\nmodel="teacher-model"\n'
                '[learning]\ncapture="normal"\n[learning.worker]\nbackend="teacher"\ntrigger="rated-bad"'
            )
            store = Store(root / "state")
            router = Router(config, store)
            with self.assertRaisesRegex(ValueError, "own router"):
                Worker(router, urlsplit(teacher).port)
            worker = Worker(router, 8002)
            with listen(QuietHandler, router=router) as endpoint:
                for payload in (approved, rejected, private):
                    with request(endpoint, payload) as response:
                        turn = response.headers["X-Learn-Turn"]
                        ident = json.load(response)["id"]
                    self.assertEqual(store.pending(turn)["answer"]["content"], "FAIL")
                    self.assertEqual(worker.cycle(), [])
                    with request(endpoint, {"metadata": {"rating": "bad"}}, completion_id=ident):
                        pass
                    outcome = worker.cycle()
                    if payload != private:
                        self.assertEqual(len(outcome), 1)
                        self.assertEqual(outcome[0]["status"], "approved" if payload == approved else "rejected")
                    else:
                        self.assertFalse(outcome)
                self.assertFalse(worker.cycle())

            example, = store.examples("facts")
            self.assertEqual(example["answer"]["content"], "PASS")
            self.assertEqual(example["teacher"]["backend"], "teacher")
            self.assertEqual([req["messages"] for req, _ in teacher_calls], [approved["messages"], rejected["messages"]])
            self.assertTrue(all("metadata" not in req and "store" not in req for req, _ in teacher_calls))
            self.assertEqual(len(store.pending()), 2)
