"""Recover the tool evidence for the list-index question in the symbol-budget transfer."""

import argparse
from http.server import HTTPServer
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

from check_pmai_tool_budget import Replay
from grade_evidence_coverage import intervals
from patch_benchmark import run_pmai
from pmai_benchmark import agent_config
from pmai_claim_benchmark import sources_for, TOOLS


def replay(args, arm, coverage, server):
    report = json.loads((args.results / arm).read_text())
    if report["health"]["model"] != args.model:
        raise ValueError("Replay model name must match the original client ledger")
    case = next(r for r in report["runs"] if r["case"] == "r2-list")
    trace = next(r for r in coverage["runs"] if r["case"] == "r2-list")
    if not trace["matched"] or trace["request"] != case["last_completion_id"]:
        raise ValueError("Final request is missing its source selection")
    trace = trace["trace"]
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        docs = []
        for path in case["paths"]:
            body = subprocess.check_output(["git", "-C", args.repo, "show", case["revision"] + ":" + path])
            file = folder / "workspace" / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(body)
            docs.append((path, body.decode()))
        config = agent_config(f"http://127.0.0.1:{server.server_port}/v1", report["health"]["model"], TOOLS,
                              report["max_tokens"], parallel_tool_calls=False, context_mode="symbols",
                              sources=sources_for("symbols", case["case"], case["revision"], docs, "r_list_at_index"),
                              focus_tokens=report["focus_tokens"])
        config["agents"][0]["options"]["reasoningEffort"] = report["effort"]
        (folder / "config.json").write_text(json.dumps(config))
        server.captured, server.calls = [], case["tool_records"]
        run = run_pmai(args, folder, case["prompt"], turns=5, tool_calls=4)
    if run["returncode"] or len(server.captured) != len(server.calls) + 1:
        raise ValueError("Unexpected replay length or client failure")
    tools = {}
    for old, new in zip(case["tool_records"], run["tool_records"], strict=True):
        if any(old[k] != new[k] for k in ("name", "read_arguments", "error", "result_sha256")):
            raise ValueError(f"Different historical tool result for {arm}: {old['name']}")
        tools[old["call_id"]] = dict(arguments=old["read_arguments"], error=old["error"], sha256=old["result_sha256"])
    messages = server.captured[-1]["messages"]
    rows = []
    for i, msg in enumerate(messages):
        if msg["role"] != "tool":
            continue
        label = f"message-{i}"
        body = msg["content"]
        if isinstance(body, list):
            body = "".join(part["text"] for part in body)
        bounds = [(s["start"], s["end"]) for s in trace["selected"] if s["source"] == label]
        if label in trace["pinned"]:
            bounds = [(0, len(body))]
        elif i == len(messages)-1:
            bounds.extend([(0, min(640, len(body))), (max(0, len(body)-1800), len(body))])
        coverage = intervals(bounds)
        symbols = {}
        for name in ("r_list_get_n", "r_list_get_nth", "r_list_iter_get_data"):
            matches = list(re.finditer(r"\b" + name + r"\(", body))
            symbols[name] = dict(returned=len(matches),
                                 retained=sum(any(a <= m.start() and m.end() <= b for a, b in coverage) for m in matches))
        rows.append(dict(message=i, **tools[msg["tool_call_id"]], symbols=symbols))
    if len(rows) != len(tools):
        raise ValueError("A replayed tool result is missing from the final client request")
    return dict(revision=case["revision"], final_completion_id=case["last_completion_id"], tools=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repo", type=Path, default=Path.home() / "prg/radare2")
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--pmai", default="pmai")
    p.add_argument("--timeout", type=int, default=30)
    args = p.parse_args()
    cases = json.loads((args.results / "symbol-cap-transfer-coverage.json").read_text())
    with HTTPServer(("127.0.0.1", 0), Replay) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            result = {arm: replay(args, arm, coverage, server) for arm, coverage in cases.items()}
        finally:
            server.shutdown()
            thread.join()
    args.output.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
