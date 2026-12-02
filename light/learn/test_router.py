"""Protocol and lifecycle tests for the local router, with isolated HTTP backends."""

import io
import json
import os
import tempfile
import time
import unittest
from argparse import Namespace
from contextlib import contextmanager, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from oracles import request_key
from router import Handler, Router
from store import Store, encode
from workflow import evaluate, write


@contextmanager
def listen(handler, **options):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        for name, value in options.items():
            setattr(server, name, value)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            thread.join()


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append((req, self.headers.get("Authorization")))
        if self.server.pause:
            time.sleep(self.server.pause)
        reply = self.server.answer(req)
        self.send_response(200)
        messages = dict(id="test-response", model=req["model"], created=1)
        usage = dict(prompt_tokens=3, completion_tokens=1, total_tokens=4)
        if req.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            include_usage = (req.get("stream_options") or {}).get("include_usage")
            tools = reply.get("tool_calls")
            if tools:
                call, = tools
                deltas = [
                    (dict(role="assistant"), None),
                    (dict(tool_calls=[dict(index=0, id=call["id"], function=dict(name="read", arguments="{"))]), None),
                    (dict(tool_calls=[dict(index=0, function=dict(arguments="}"))]), None),
                    ({}, "tool_calls"),
                ]
            else:
                deltas = [(dict(role="assistant"), None), (reply, None), ({}, "stop")]
            for delta, finish in deltas:
                body = dict(messages, choices=[dict(index=0, delta=delta, finish_reason=finish)])
                if include_usage:
                    body["usage"] = None
                self.wfile.write(("data: " + encode(body) + "\n\n").encode())
            if include_usage:
                self.wfile.write(("data: " + encode(dict(messages, choices=[], usage=usage)) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            body = dict(messages, choices=[dict(index=0, message=dict(role="assistant", **reply), finish_reason="stop")],
                        usage=usage)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(encode(body).encode())


class QuietHandler(Handler):
    def log_message(self, *args):
        pass


def body(model="learn", prompt="Check the test status", **fields):
    return dict(model=model, messages=[dict(role="user", content=prompt)], **fields)


def request(url, payload, completion_id=None):
    path = "/chat/completions" + (f"/{completion_id}" if completion_id else "")
    return urlopen(Request(url + path, data=encode(payload).encode(),
                           headers={"Content-Type": "application/json", "Authorization": "Bearer client-key"}), timeout=5)


class RouterTests(unittest.TestCase):
    def test_throughput_logs_without_changing_stream_usage(self):
        calls = []
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, listen(
                Stub, answer=lambda req: dict(content="evidence"), pause=0, seen=calls) as upstream:
            root = Path(tmp)
            config = root / "router.toml"
            config.write_text(f'default="light"\n[backends.light]\nurl="{upstream}"\nmodel="inkling-light"\n')
            store = Store(root / "state")
            with redirect_stdout(output), listen(QuietHandler, router=Router(config, store)) as endpoint:
                with request(endpoint, body()) as response:
                    self.assertEqual(json.load(response)["usage"]["completion_tokens"], 1)
                with request(endpoint, body(stream=True)) as response:
                    stream = response.read()
                    self.assertNotIn(b'"usage"', stream)
                    self.assertNotIn(b"\n\n\n", stream)
                capture = body("learn-capture", stream=True, stream_options={"include_usage": False})
                with request(endpoint, capture) as response:
                    turn = response.headers["X-Learn-Turn"]
                    stream = response.read()
                    self.assertNotIn(b'"usage"', stream)
                    self.assertIn(f'chatcmpl-{turn}'.encode(), stream)
                    self.assertTrue(stream.endswith(b"data: [DONE]\n\n"))
                with request(endpoint, {"metadata": {"rating": "good"}}, completion_id=f"chatcmpl-{turn}") as response:
                    self.assertNotIn("usage", json.load(response))
                with request(endpoint, body(stream=True, stream_options={"include_usage": True})) as response:
                    events = [json.loads(line[6:]) for line in response if line.startswith(b"data: {")]
                    self.assertEqual(events[-1]["usage"]["completion_tokens"], 1)

        self.assertTrue(all(payload["stream_options"]["include_usage"] for payload, _ in calls[1:]))
        logs = output.getvalue().splitlines()
        self.assertEqual(len(logs), 4)
        for line, mode in zip(logs, ("json", "stream", "stream", "stream")):
            self.assertRegex(line, rf"^Learner backend='light' mode={mode} prompt_tokens=3 completion_tokens=1 "
                                   r"elapsed_s=\d+\.\d{3} output=\d+\.\d{2} tok/s$")

    def test_capture_is_opt_in_and_requires_approval(self):
        calls = []

        def answer(req):
            if req.get("tools"):
                return dict(tool_calls=[dict(id="call-1", function=dict(name="read", arguments="{}"))])
            return dict(content="evidence")

        with tempfile.TemporaryDirectory() as tmp, listen(Stub, answer=answer, pause=0, seen=calls) as upstream:
            root = Path(tmp)
            config = root / "config.toml"
            config.write_text(f'default="inkling-light"\n[backends.inkling-light]\nurl="{upstream}"\nmodel="upstream-id"\n')
            store = Store(root / "state")
            router = Router(config, store)
            with listen(QuietHandler, router=router) as endpoint:
                with request(endpoint, body()) as response:
                    self.assertEqual(json.load(response)["choices"][0]["message"]["content"], "evidence")
                    self.assertIsNone(response.headers.get("X-Learn-Turn"))
                self.assertEqual(store.pending(), [])
                with request(endpoint, body("learn-capture", stream=True, tools=[{"type": "function"}])) as response:
                    tool_turn = response.headers["X-Learn-Turn"]
                    self.assertIn(b"[DONE]", response.read())
                self.assertEqual(store.pending(tool_turn)["answer"]["tool_calls"][0]["function"],
                                 {"name": "read", "arguments": "{}"})
                with request(endpoint, body("learn-capture")) as response:
                    text_turn = response.headers["X-Learn-Turn"]
                    self.assertEqual(json.load(response)["model"], "upstream-id")
                self.assertEqual(store.examples("check"), [])
                store.approve(text_turn, "check", "repo", "Independent receipt", dict(role="assistant", content="correction"))
                self.assertEqual(store.examples("check")[0]["answer"]["content"], "correction")
                self.assertTrue(store.discard(tool_turn))
                self.assertEqual(store.pending(), [])
                self.assertTrue(all(token is None for _, token in calls))
                self.assertNotIn("stream_options", calls[1][0])

    def test_update_stored_completion_metadata(self):
        calls = []
        with tempfile.TemporaryDirectory() as tmp, listen(
                Stub, answer=lambda req: dict(content="evidence"), pause=0, seen=calls) as upstream:
            root = Path(tmp)
            config = root / "router.toml"
            config.write_text(f'default="light"\n[backends.light]\nurl="{upstream}"\nmodel="upstream-id"\n')
            store = Store(root / "state")
            with listen(QuietHandler, router=Router(config, store)) as endpoint:
                with request(endpoint, body("learn", store=True, stream=True, metadata={"tag": "test"})) as response:
                    turn = response.headers["X-Learn-Turn"]
                    events = [json.loads(line[6:]) for line in response if line.startswith(b"data: {")]
                completion_id = f"chatcmpl-{turn}"
                self.assertTrue(events)
                self.assertEqual({event["id"] for event in events}, {completion_id})
                self.assertEqual(store.pending(turn)["backend"], "light")

                path = dict(completion_id=completion_id)
                with request(endpoint, {"metadata": {"rating": "good"}}, **path) as response:
                    result = json.load(response)
                self.assertEqual(result["id"], completion_id)
                self.assertEqual(result["choices"][0]["message"]["content"], "evidence")
                self.assertEqual(result["metadata"], {"tag": "test", "rating": "good"})
                self.assertEqual(store.pending(turn)["rating"], "good")
                with request(endpoint, {"metadata": {"rating": "bad"}}, **path) as response:
                    self.assertEqual(json.load(response)["metadata"]["rating"], "bad")
                self.assertEqual(store.pending(turn)["rating"], "bad")
                self.assertEqual(len(calls), 1)
                self.assertTrue({"store", "metadata"}.isdisjoint(calls[0][0]))

                store.discard(turn)
                with self.assertRaises(HTTPError) as removed:
                    request(endpoint, {"metadata": {"rating": "good"}}, **path)
                with removed.exception as response:
                    self.assertEqual(response.code, 404)

    def test_automatic_capture_checks_exact_request_and_preserves_review(self):
        answer = dict(content='{"status":false,"code":1}')
        with tempfile.TemporaryDirectory() as tmp, listen(Stub, answer=lambda req: answer, pause=0, seen=[]) as upstream:
            root = Path(tmp)
            config = root / "config.toml"
            config.write_text(
                f'default="inkling-light"\nauto_approve_oracles="oracles.json"\n'
                f'[backends.inkling-light]\nurl="{upstream}"\nmodel="upstream-id"\n'
            )
            payload = body("learn-capture")
            write(root / "oracles.json", [dict(request_sha256=request_key(payload), domain="status", group="example",
                                              evidence="Inspected exit code", expected_json=dict(code=1, status=False))])
            store = Store(root / "state")
            with listen(QuietHandler, router=Router(config, store)) as endpoint:
                with request(endpoint, dict(payload, stream=True)) as response:
                    self.assertIn(b"[DONE]", response.read())
                example = store.examples("status")[0]
                self.assertEqual(example["oracle"]["expected_json"], dict(code=1, status=False))
                self.assertEqual(store.pending(), [])

                answer["content"] = '{"status":false,"status":false,"code":1}'
                with request(endpoint, payload) as response:
                    response.read()
                self.assertEqual(len(store.pending()), 1)

                answer["content"] = '{"code":1,"status":false}'
                with request(endpoint, body("learn-capture", prompt="Unregistered request")) as response:
                    response.read()
                self.assertEqual(len(store.pending()), 2)

                store.revise(example["id"], dict(role="assistant", content="Reviewed correction"), "Updated evidence")
                with request(endpoint, payload) as response:
                    response.read()
                revision, = store.examples("status")
                self.assertEqual(revision["answer"]["content"], "Reviewed correction")
                self.assertNotIn("oracle", revision)

    def test_grade_activate_route_and_fallback(self):
        primary_calls, candidate_calls, reviewer_calls = [], [], []
        verdict = {"ok": True}
        primary_answer = lambda req: dict(content="primary answer")
        candidate_answer = lambda req: dict(content="candidate answer")
        reviewer_answer = lambda req: dict(content=encode(verdict))
        with (tempfile.TemporaryDirectory() as tmp,
              listen(Stub, answer=primary_answer, pause=0.06, seen=primary_calls) as primary,
              listen(Stub, answer=candidate_answer, pause=0, seen=candidate_calls) as candidate,
              listen(Stub, answer=reviewer_answer, pause=0, seen=reviewer_calls) as reviewer):
            root = Path(tmp)
            config = root / "config.toml"
            config.write_text(
                f'default="inkling-light"\nverifier="reviewer"\n'
                f'[backends.inkling-light]\nurl="{primary}"\nmodel="inkling-light"\n'
                f'[backends.special]\nurl="{candidate}"\nmodel="trained"\nversion="artifact"\n'
                f'[backends.reviewer]\nurl="{reviewer}"\nmodel="reviewer"\nkey_env="TEST_LIGHT_REVIEW_KEY"\n'
            )
            training = root / "training.json"
            write(training, dict(format="light-learn-training-v1", domain="check", artifact="artifact",
                                 groups=["train"], prompts=[]))
            cases = root / "cases.json"
            rows = [dict(id=str(i), group=f"group-{i % 2}", request=body(prompt=f"Check task {i}"),
                         expected_text="candidate answer") for i in range(5)]
            write(cases, rows)
            args = Namespace(domain="check", backend="special", pattern="^Check", cases=cases, training=training,
                             report=root / "report.json")
            store = Store(root / "state")
            router = Router(config, store)
            with patch.dict(os.environ, {"TEST_LIGHT_REVIEW_KEY": "server-key"}):
                with redirect_stdout(io.StringIO()):
                    evaluate(args, router, store)
                report = json.loads(args.report.read_text())
                self.assertTrue(report["passed"])
                store.activate(report["evaluation"])

                with listen(QuietHandler, router=router) as endpoint, redirect_stdout(io.StringIO()) as output:
                    with request(endpoint, body(stream=True, stream_options={"include_usage": True})) as response:
                        data = response.read()
                    self.assertIn(b"candidate answer", data)
                    self.assertIn(b"total_tokens", data)
                    self.assertIn("backend='special' mode=buffered prompt_tokens=3 completion_tokens=1", output.getvalue())
                    with request(endpoint, body(store=True)) as response:
                        turn = response.headers["X-Learn-Turn"]
                        routed = json.load(response)
                    self.assertEqual(routed["id"], f"chatcmpl-{turn}")
                    self.assertEqual(store.pending(turn)["backend"], "special")
                    with request(endpoint, body(tools=[{"type": "function"}])) as response:
                        self.assertEqual(json.load(response)["model"], "inkling-light")
                    verdict["ok"] = 1  # A numeric vote must not pass.
                    with request(endpoint, body()) as response:
                        self.assertEqual(json.load(response)["model"], "inkling-light")
                    with request(endpoint, body("special")) as response:
                        self.assertEqual(json.load(response)["model"], "trained")
                    self.assertTrue(store.deactivate("check"))
                    with request(endpoint, body()) as response:
                        self.assertEqual(json.load(response)["model"], "inkling-light")

                self.assertTrue(all(token == "Bearer server-key" for _, token in reviewer_calls))
                self.assertTrue(all(token is None for _, token in primary_calls + candidate_calls))
                self.assertTrue(all("tools" not in payload for payload, _ in reviewer_calls))

                args.report = root / "rejected.json"
                with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                    evaluate(args, router, store)
                failed = json.loads(args.report.read_text())
                self.assertFalse(failed["passed"])
                with self.assertRaises(ValueError):
                    store.activate(failed["evaluation"])

                rows[0]["group"] = "train"
                args.cases = root / "overlap.json"
                args.report = root / "overlap-report.json"
                write(args.cases, rows)
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    evaluate(args, router, store)


if __name__ == "__main__":
    unittest.main()
