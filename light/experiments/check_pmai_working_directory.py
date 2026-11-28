"""Capture the first request of the same real Pocket Mai task at two checkout paths."""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import tempfile
import threading

from patch_benchmark import run_pmai, trial_directory
from pmai_benchmark import agent_config
from pmai_repo_benchmark import TOOLS


class Capture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.captured.append(request)
        delta, finish = self.reply(len(self.server.captured))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        header = dict(id="chatcmpl-probe", model="inkling-light", object="chat.completion.chunk", created=1)
        chunks = [
            dict(choices=[dict(index=0, delta=delta, finish_reason=None)]),
            dict(choices=[dict(index=0, delta={}, finish_reason=finish)]),
            dict(choices=[], usage=dict(prompt_tokens=1, completion_tokens=1, total_tokens=2)),
        ]
        for chunk in chunks:
            self.wfile.write(("data: " + json.dumps(dict(header, **chunk)) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def reply(self, number):
        return dict(role="assistant", content="recorded"), "stop"


def capture(args, server, folder, case, config):
    work = folder / "workspace"
    target = work / case["target"]
    target.parent.mkdir(parents=True)
    target.write_bytes(subprocess.check_output(["git", "-C", args.repo, "show", case["parent"] + ":" + case["target"]]))
    (folder / "config.json").write_text(json.dumps(config))
    server.captured.clear()
    reply = run_pmai(args, folder, case["attempts"][0]["prompt"], turns=7, tool_calls=6)
    if reply["returncode"] or len(server.captured) != 1:
        raise RuntimeError(f"Unexpected request capture: {reply['returncode']}, {len(server.captured)} requests")
    request = server.captured[0]
    payload = json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    cwd = str(work.resolve())
    roles = [m["role"] for m in request["messages"] if cwd in json.dumps(m, ensure_ascii=False)]
    return dict(request_sha256=hashlib.sha256(payload.encode()).hexdigest(),
                normalized_sha256=hashlib.sha256(payload.replace(cwd, "<same-workspace>").encode()).hexdigest(),
                path_occurrences=payload.count(cwd), roles=roles, messages=len(request["messages"]),
                tool_count=len(request.get("tools", [])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repo", type=Path, default=Path.home() / "prg/sdb")
    p.add_argument("--pmai", default="pmai")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--timeout", type=int, default=20)
    args = p.parse_args()
    source = Path(__file__).parent / "results/native-rolling64-repeat-patch.json"
    case = next(r for r in json.loads(source.read_text())["runs"] if r["task"] == "recursive_output")
    results = []
    with HTTPServer(("127.0.0.1", 0), Capture) as server:
        server.captured = []
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1"
            config = agent_config(url, args.model, TOOLS, 2048, parallel_tool_calls=False)
            with tempfile.TemporaryDirectory(prefix="light-pmai-path-study-") as tmp:
                for lane in ("lane-a", "lane-b", "lane-a"):
                    with trial_directory(Path(tmp) / lane, "light-sdb-", case["task"]) as folder:
                        results.append(dict(lane=lane, **capture(args, server, folder, case, config)))
        finally:
            server.shutdown()
            thread.join()
    report = dict(pmai=subprocess.check_output([args.pmai, "--version"], text=True).strip(), case=case["task"],
                  parent=case["parent"], prompt_source=source.name, route="local request recorder", runs=results)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
