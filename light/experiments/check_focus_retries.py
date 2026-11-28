"""Replay a real pinned-source read and measure Pocket Mai's retries after a focus-budget rejection."""

import argparse
from http.server import HTTPServer
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic

from check_pmai_tool_budget import Replay
from check_proxy_dispatch import digest
from patch_benchmark import run_pmai, trial_directory
from pmai_benchmark import agent_config
from pmai_claim_benchmark import TOOLS, sources_for


class RejectAfterRead(Replay):
    def do_POST(self):
        s = self.server
        s.times.append(monotonic())
        number = len(s.times)
        if number == 1 or (s.status == 503 and number > 2):
            return super().do_POST()
        s.captured.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        response = s.focus_error if s.status == 400 else {"detail": "temporarily unavailable"}
        body = json.dumps(response).encode()
        self.send_response(s.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def probe(args, server, root, case, report, status, retries):
    with trial_directory(root, "replay-", case["case"]) as folder:
        documents = []
        for path in case["paths"]:
            data = subprocess.check_output(["git", "-C", args.repo, "show", case["revision"] + ":" + path])
            target = folder / "workspace" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            documents.append((path, data.decode()))
        config = agent_config(f"http://127.0.0.1:{server.server_port}/v1", args.model, TOOLS, report["max_tokens"],
                              parallel_tool_calls=False, context_mode="symbols", focus_tokens=report["focus_tokens"],
                              sources=sources_for("symbols", case["case"], case["revision"], documents, None))
        if retries == 0:
            config["agents"][0]["retry"] = {"attempts": 0}
        (folder / "config.json").write_text(json.dumps(config))
        server.captured, server.times, server.status = [], [], status
        run = run_pmai(args, folder, case["prompt"])
    if len(run["tool_records"]) != 1 or run["tool_records"][0]["result_sha256"] != case["tool_records"][0]["result_sha256"]:
        raise ValueError("The CLI did not reproduce the pinned file read")
    hashes = [digest(body) for body in server.captured]
    if len(hashes) < 2:
        raise ValueError("Missing post-read provider request")
    success = status == 503 and retries != 0
    if (run["returncode"] == 0) != success or (success and run["answer"] != "recorded"):
        raise ValueError(f"Unexpected outcome on HTTP {status} with {retries} retries: {run}")
    return dict(status=status, retries=retries, returncode=run["returncode"], cli_s=run["cli_s"],
                read_sha256=run["tool_records"][0]["result_sha256"], requests=hashes,
                gaps_s=[round(b - a, 4) for a, b in zip(server.times, server.times[1:])],
                identical_post_read_requests=len(set(hashes[1:])) == 1, final_reply=run["answer"], error=run["error"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--source", type=Path, default=Path(__file__).parent / "results/symbol-cap-tight.json")
    p.add_argument("--repo", type=Path, default=Path.home() / "prg/radare2")
    p.add_argument("--pmai", default="pmai")
    p.add_argument("--error-body", type=Path, help="Replay this captured focus-budget rejection")
    p.add_argument("--save-request", type=Path, help="Save the real post-read payload for a renderer replay")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--timeout", type=int, default=40)
    args = p.parse_args()
    report = json.loads(args.source.read_text())
    case = next(c for c in report["runs"] if c["case"] == "r2-move")
    if case["returncode"] != 1 or case["calls"] != ["files_read_range"] or "retry 2/2" not in case["error"]:
        p.error("Expected the live rejected request following a single successful source read")
    with HTTPServer(("127.0.0.1", 0), RejectAfterRead) as server, TemporaryDirectory() as tmp:
        server.calls = case["tool_records"]
        server.focus_error = (json.loads(args.error_body.read_bytes()) if args.error_body
                              else json.loads(case["error"].rsplit("HTTP 400: ", 1)[1]))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            runs = [probe(args, server, Path(tmp), case, report, status, policy)
                    for status, policy in ((400, "default"), (400, 0), (503, 0), (503, "default"))]
            if args.save_request:
                args.save_request.write_text(json.dumps(server.captured[1]) + "\n")
        finally:
            server.shutdown()
            thread.join()
    if len({tuple(r["requests"][:2]) for r in runs}) != 1:
        raise ValueError("Client configuration changed the initial read or the failed model request")
    args.output.write_text(json.dumps(dict(source=args.source.name, case=case["case"], error=server.focus_error,
                                           runs=runs), indent=2) + "\n")
