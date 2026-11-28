"""Replay five recorded read-only tool calls and capture Pocket Mai's advertised editing tools."""

import argparse
from http.server import HTTPServer
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import threading

from check_pmai_working_directory import Capture
from patch_benchmark import PATCH_REVIEW, run_pmai
from pmai_benchmark import agent_config


class Replay(Capture):
    def reply(self, number):
        if number > len(self.server.calls):
            return super().reply(number)
        tool = self.server.calls[number - 1]
        call = dict(index=0, id=tool["call_id"], type="function",
                    function=dict(name=tool["name"], arguments=json.dumps(tool["read_arguments"])))
        return dict(role="assistant", tool_calls=[call]), "tool_calls"


def probe(args, server, archive, config, attempt, turns, budget):
    with tempfile.TemporaryDirectory(prefix="light-pmai-budget-") as tmp:
        folder = Path(tmp)
        workspace = folder / "workspace"
        workspace.mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(workspace, filter="data")
        (folder / "config.json").write_text(json.dumps(config))
        server.captured = []
        run = run_pmai(args, folder, attempt["prompt"], turns=turns, tool_calls=budget)
    if run["returncode"] or run["calls"] != attempt["calls"] or len(server.captured) != 6:
        raise RuntimeError(f"Replay diverged at limits {turns}/{budget}: {run['calls']}, {run['error']}")
    menus = [sorted(t["function"]["name"] for t in r.get("tools", [])) for r in server.captured]
    return dict(max_turns=turns, max_tool_calls=budget, menus=menus, executed_tools=run["calls"],
                tool_results_match=[a["result_sha256"] == b["result_sha256"]
                                    for a, b in zip(run["tool_records"], attempt["tool_records"], strict=True)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--test-reminders", action="store_true", help="Check the cap and edit reminders on all six real client requests")
    p.add_argument("--source", type=Path, default=Path(__file__).parent / "results/native-tiles-tuned-repeat-acr.json")
    p.add_argument("--repo", type=Path, default=Path.home() / "prg/acr")
    p.add_argument("--pmai", default="pmai")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--timeout", type=int, default=30)
    args = p.parse_args()
    report = json.loads(args.source.read_text())
    case = next(c for c in report["runs"] if c["case"] == "reuse_pin")
    attempt = case["attempts"][0]
    if len(attempt["tool_records"]) != 5 or any(c["name"] not in {"files_read", "files_read_range", "files_grep"}
                                                for c in attempt["tool_records"]):
        p.error("Expected five recorded file reads or searches")
    archive = subprocess.check_output(["git", "-C", args.repo, "archive", case["parent"]])
    with HTTPServer(("127.0.0.1", 0), Replay) as server:
        server.calls = attempt["tool_records"]
        tools = ["files_read", "files_read_range", "files_grep", "files_patch"]
        config = agent_config(f"http://127.0.0.1:{server.server_port}/v1", args.model, tools,
                              report["tokens"], parallel_tool_calls=False)
        config["agents"][0]["options"]["reasoningEffort"] = report["effort"]
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            if args.test_reminders:
                rows = {}
                for mode in ("none", "call-limit", "reserve-call"):
                    reminder = PATCH_REVIEW[mode].format(tool_calls=5)
                    prompt = attempt["prompt"] + reminder
                    row = probe(args, server, archive, config, dict(attempt, prompt=prompt), 6, 5)
                    if not all(any(m["role"] == "user" and m["content"] == prompt for m in req["messages"])
                               for req in server.captured):
                        raise ValueError(f"The {mode} request lost its original instructions")
                    if not all(row["tool_results_match"]) or row["menus"][-1]:
                        raise ValueError(f"Different tool results or a tool offered after exhaustion in {mode}")
                    rows[mode] = dict(reminder=reminder, **row)
                if any(row["menus"] != rows["none"]["menus"] for row in rows.values()):
                    raise ValueError("Giving budget guidance changed the tool schemas")
            else:
                rows = [probe(args, server, archive, config, attempt, turns, budget)
                        for turns in (6, 7) for budget in (5, 6)]
        finally:
            server.shutdown()
            thread.join()
    result = dict(pmai=subprocess.check_output([args.pmai, "--version"], text=True).strip(),
                  source=args.source.name, parent=case["parent"], case=case["case"], runs=rows)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
