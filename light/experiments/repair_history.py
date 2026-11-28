"""Replay recorded reads through Pocket Mai, then serve its remaining turns from Light."""

import argparse
from http.server import HTTPServer
import json
from pathlib import Path
import subprocess
import threading
import time
import urllib.request

from check_pmai_working_directory import Capture
from pmai_benchmark import agent_config
from pmai_repo_benchmark import TOOLS, run_case


SOURCE = Path(__file__).parent / "results/native-code-prior-1024-patch.json"


class History(Capture):
    def reply(self, number):
        if number > len(self.server.history):
            if number == len(self.server.history) + 1 and self.server.capped_reply is not None:
                return dict(role="assistant", content=self.server.capped_reply), "length"
            return super().reply(number)
        item = self.server.history[number - 1]
        if isinstance(item, str):
            return dict(role="assistant", content=item), "stop"
        call = dict(index=0, id=item["call_id"], type="function",
                    function=dict(name=item["name"], arguments=json.dumps(item["read_arguments"])))
        return dict(role="assistant", tool_calls=[call]), "tool_calls"

    def do_POST(self):
        if len(self.server.captured) < len(self.server.history) or self.server.upstream is None:
            return super().do_POST()
        body = self.rfile.read(int(self.headers["Content-Length"]))
        payload = json.loads(body)
        first_live = len(self.server.captured) == len(self.server.history)
        self.server.captured.append(payload)
        if first_live and self.server.first_live_max_tokens is not None:
            override = dict(payload, max_tokens=self.server.first_live_max_tokens)
            if self.server.first_live_tool_soft_limit is not None:
                override["tool_soft_limit"] = self.server.first_live_tool_soft_limit
            body = json.dumps(override).encode()
        request = urllib.request.Request(self.server.upstream + "/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=300) as response:
            self.send_response(response.status)
            self.send_header("Content-Type", response.headers["Content-Type"])
            self.end_headers()
            identifier = None
            for line in response:
                if identifier is None and line.startswith(b"data: {"):
                    identifier = json.loads(line[6:]).get("id")
                self.wfile.write(line)
                self.wfile.flush()
        if identifier is None:
            raise ValueError("Live reply lacked a provider ID")
        self.server.live.append(dict(id=identifier, seconds=round(time.perf_counter() - started, 4)))


def run_history(args, *, upstream, save_request=None, first_live_max_tokens=None, first_live_tool_soft_limit=None,
                capped_reply=None):
    source = next(c for c in json.loads(SOURCE.read_text())["runs"] if c["task"] == "generated_escapes")
    first, repair = source["attempts"]
    reads = [*first["tool_records"], *repair["tool_records"][:3]]
    if (len(reads) != 9 or first["diff"] or any(t["name"] not in ("files_grep", "files_read_range")
                                               or t["error"] for t in reads)):
        raise ValueError("Expected nine successful reads and an unchanged starting checkout")
    with HTTPServer(("127.0.0.1", 0), History) as server:
        server.captured, server.live = [], []
        server.history = [*reads[:6], first["answer"], *reads[6:]]
        server.upstream = upstream
        server.first_live_max_tokens = first_live_max_tokens
        server.first_live_tool_soft_limit = first_live_tool_soft_limit
        server.capped_reply = capped_reply
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1"
            config = agent_config(url, "inkling-light", TOOLS, 2048, parallel_tool_calls=False)
            row = run_case(args, "generated_escapes", config)
        finally:
            server.shutdown()
            thread.join()
    if len(server.captured) <= len(server.history) or len(row["attempts"]) != 2:
        raise ValueError("Pocket Mai did not reach the end of the recorded history")
    baseline, continuation = row["attempts"]
    actual = [*baseline["tool_records"], *continuation["tool_records"][:3]]
    fields = ("name", "read_arguments", "result_sha256", "error")
    if (baseline["answer"] != first["answer"] or baseline["diff"] or len(actual) != len(reads)
            or any(a[k] != b[k] for a, b in zip(reads, actual) for k in fields)):
        raise ValueError("Replayed tool results or initial answer differ from the original")
    if save_request:
        save_request.write_text(json.dumps(server.captured[len(server.history)]) + "\n")
    info = dict(source=SOURCE.name, prior_provider_turns=len(server.history), replayed_reads=len(reads),
                first_live_max_tokens=first_live_max_tokens or 2048, live_calls=server.live)
    if first_live_tool_soft_limit is not None:
        info["first_live_tool_soft_limit"] = first_live_tool_soft_limit
    if capped_reply is not None:
        post = server.captured[len(server.history):]
        info["requests_from_cap"] = len(post)
        info["following_messages"] = post[1]["messages"][len(post[0]["messages"]):] if len(post) > 1 else []
    return row, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check how Pocket Mai handles the two observed capped sdb replies")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workspace-root", required=True, type=Path)
    parser.add_argument("--repo", type=Path, default=Path.home() / "prg/sdb")
    parser.set_defaults(model="inkling-light", pmai="pmai", timeout=60, diagnose_first=True,
                        patch_review="none", stop_blank_repair=False)
    args = parser.parse_args()
    source = SOURCE.with_name("shortlist-repair-first-replies.json")
    parsed = json.loads(source.read_text())
    cases = {}
    for rows in (1024, 4096):
        label = f"repair-history-{rows}-shared"
        observed = parsed[label]
        if observed["finish"] != "length" or observed["tools"]:
            raise ValueError(f"Expected a capped reply without a tool in {label}")
        reply = observed["visible_text"] or ""
        _, info = run_history(args, upstream=None, capped_reply=reply)
        cases[label] = dict(visible_reply=reply, requests_including_cap=info["requests_from_cap"],
                            added_messages=info["following_messages"])
    result = dict(source=source.name, pmai=subprocess.check_output([args.pmai, "--version"], text=True).strip(),
                  method="Reproduce the same reads, return the observed visible text and a length finish, then answer any further request with a fixed acknowledgement.",
                  cases=cases)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
