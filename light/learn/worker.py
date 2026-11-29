"""Retry queued text tasks on an explicitly configured, independently graded teacher."""

import math
import os
import sqlite3
import subprocess
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep, time
from urllib.parse import urlsplit
from uuid import uuid4

from oracles import request_key, validates
from router import ERRORS, finished_text, specialist_input
from store import digest, encode


class Worker:
    def __init__(self, router, router_port):
        settings = router.worker
        if not settings:
            raise ValueError("Configure [learning.worker] before running the learning worker")
        self.router = router
        self.backend = router.backends[settings["backend"]]
        self.method = settings.get("method", "api")
        self.trigger = settings.get("trigger", "oracle-miss")
        self.timeout = float(settings.get("timeout", self.backend.timeout))
        self.interval = float(settings.get("interval", 30))
        self.retry_after = float(settings.get("retry_after", max(300, self.timeout)))
        self.limit = settings.get("limit", 2)
        self.pmai = settings.get("pmai", "pmai")
        if self.method not in ("api", "pmai") or self.trigger not in ("oracle-miss", "rated-bad"):
            raise ValueError("Select worker method api or pmai and trigger oracle-miss or rated-bad")
        if (not math.isfinite(self.timeout) or not 0 < self.timeout <= 3600
                or not math.isfinite(self.interval) or self.interval < 1
                or not math.isfinite(self.retry_after) or self.retry_after < self.timeout
                or type(self.limit) is not int or self.limit < 1):
            raise ValueError("Worker limits must be positive and retry_after must cover timeout")
        upstream = urlsplit(self.backend.url)
        local = upstream.hostname in ("localhost", "0.0.0.0", "::1") or upstream.hostname.startswith("127.")
        if local and upstream.port == router_port:
            raise ValueError("The learning worker must point at a model server instead of its own router")
        self.source = dict(backend=self.backend.name, model=self.backend.model, method=self.method)
        if self.backend.version:
            self.source["version"] = self.backend.version
        self.key = digest([self.backend.identity, self.method, self.trigger, router.approval, self.timeout])

    def pmai_answer(self, payload):
        env = os.environ.copy()
        env.pop("PMAI_API_KEY", None)
        env.pop("PMAI_API_KEY_FILE", None)
        provider = dict(id="teacher", kind="openAICompatible", baseURL=self.backend.url)
        if self.backend.key_env:
            key = os.environ.get(self.backend.key_env)
            if not key:
                raise ValueError(f"Missing backend credential in {self.backend.key_env}")
            provider["apiKeyEnvironment"] = self.backend.key_env
            env[self.backend.key_env] = key
        count = payload.get("max_completion_tokens") or payload.get("max_tokens") or 128
        config = dict(
            defaultAgent="teacher", providers=[provider],
            agents=[dict(id="teacher", provider="teacher", model=self.backend.model, stream=False,
                         instructions="Answer the last user turn in the attached conversation as plain text.",
                         toolNames=[], toolGroupNames=[], subagentNames=[],
                         options=dict(additional={"max_tokens": count, "temperature": 0}))],
            memory={"enabled": False}, use={"plan": False, "agentsmd": "off"},
        )
        with TemporaryDirectory(prefix="light-learn-pmai-") as temp:
            work = Path(temp)
            path = work / "config.json"
            path.write_text(encode(config), encoding="utf-8")
            # The answer key stays inside the router. Pocket Mai receives only the input.
            answer = subprocess.run(
                [self.pmai, "--config", str(path), "--home", str(work / "home"), "--state", str(work / "chats"),
                 "-C", str(work), "-a", "teacher", "--no-tools", "--tool-agent", "-", "--max-turns", "1",
                 "--no-markdown", "--stdin", "Answer the final user turn in the attached JSON conversation."],
                input=encode(payload["messages"]), capture_output=True, text=True, env=env, timeout=self.timeout,
                check=True,
            ).stdout.strip()
            if not answer:
                raise ValueError("Pocket Mai returned an empty answer")
            return answer

    def answer(self, payload):
        if self.method == "pmai":
            return self.pmai_answer(payload)
        return finished_text(replace(self.backend, timeout=self.timeout).complete(payload))

    def cycle(self):
        if not self.router.oracles:
            return []
        store = self.router.store
        results = []
        for turn, _, item in store.pending():
            payload, original = item["request"], item["answer"]
            # This pilot learns text responses. Agent calls and files are reviewed separately.
            if original.get("tool_calls") or not specialist_input(payload):
                continue
            if self.trigger == "rated-bad" and item.get("rating") != "bad":
                continue
            oracle = self.router.oracles.get(request_key(payload))
            if not oracle or validates(item, oracle):
                continue
            started = int(time())
            expired = started - math.ceil(self.timeout) - 60
            retry = started - math.ceil(self.retry_after)
            if not store.claim_attempt(turn, self.key, started, expired, retry):
                continue
            try:
                answer = dict(role="assistant", content=self.answer(payload))
            except (*ERRORS, subprocess.SubprocessError) as error:
                outcome = dict(turn=turn, status="failed", error=type(error).__name__)
            else:
                if not validates(dict(request=payload, answer=answer), oracle):
                    outcome = dict(turn=turn, status="rejected")
                elif self.router.approval == "review":
                    queued = uuid4().hex
                    candidate = dict(request=payload, answer=answer, backend=self.backend.name, teacher=self.source)
                    staged = store.stage_replacement(turn, self.key, started, queued, candidate)
                    outcome = (dict(turn=turn, status="review", replacement=queued) if staged
                               else dict(turn=turn, status="removed"))
                else:
                    example = store.approve(turn, oracle["domain"], oracle["group"], oracle["evidence"],
                                            answer, oracle, teacher=self.source)
                    outcome = dict(turn=turn, status="approved" if example else "removed", example=example)
            store.finish_attempt(turn, self.key, started, outcome["status"])
            results.append(outcome)
            if len(results) >= self.limit:
                break
        return results

    def run(self, watch=False, log=None):
        while True:
            try:
                results = self.cycle()
            except sqlite3.OperationalError:
                if not watch:
                    raise
                results = [{"status": "failed", "error": "OperationalError"}]
            if log is None:
                print(encode(results), flush=True)
            else:
                for result in results:
                    log(encode(result))
            if not watch:
                return
            sleep(self.interval)


def start(router, port):
    worker = Worker(router, port)

    def log(line):
        print("Light learning worker " + line, flush=True)

    Thread(target=worker.run, kwargs=dict(watch=True, log=log), daemon=True, name="light-learning").start()
