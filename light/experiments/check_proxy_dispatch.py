"""Measure Pocket Mai's advertised and executable tools in the pinned acr workspace."""

import argparse
from collections import Counter
from hashlib import sha256
from http.server import HTTPServer
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

from check_pmai_tool_budget import Replay
from compare_agent_replays import compare, server_calls
from compare_native_trials import graded_times
from patch_benchmark import run_pmai, trial_directory
from pmai_benchmark import agent_config
from pmai_edit_benchmark import TARGET, git


TOOLS = ["files_read", "files_read_range", "files_grep", "files_patch"]
CALLS = {
    "list": ("list_tools", {}),
    "wrapped_read": ("call_tool", {"name": "files_read", "arguments": {"path": TARGET}}),
    "read": ("files_read", {"path": TARGET}),
    "unconfigured": ("call_tool", {"name": "files_list", "arguments": {"path": "."}}),
}


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def probe(args, server, parent, case, mode, name):
    provider_name, arguments = CALLS[name]
    server.calls = [dict(call_id="probe-1", name=provider_name, read_arguments=arguments)]
    server.captured = []
    with trial_directory(parent, "probe-", "acr") as folder:
        source = folder / "workspace" / TARGET
        source.parent.mkdir(parents=True)
        source.write_bytes(git(args.repo, "show", case["parent"] + ":" + TARGET))
        url = f"http://127.0.0.1:{server.server_port}/v1"
        config = agent_config(url, args.model, TOOLS, 2048, tool_proxy=mode, parallel_tool_calls=False)
        (folder / "config.json").write_text(json.dumps(config))
        run = run_pmai(args, folder, case["attempts"][0]["prompt"], turns=6, tool_calls=5)
    if run["returncode"] or len(server.captured) != 2 or len(run["tool_records"]) != 1:
        raise ValueError(f"Unexpected replay: {mode}, {name}, {run['error']}")
    initial, followup = server.captured
    tool = run["tool_records"][0]
    result, = [m["content"] for m in followup["messages"] if m["role"] == "tool"]
    menu = [t["function"]["name"] for t in initial.get("tools", [])]
    if provider_name not in menu or tool["error"] is None:
        raise ValueError(f"Missing schema or tool result for {name}")
    return dict(probe=name, provider_name=provider_name, arguments=arguments,
                first_request_sha256=digest(initial), menu=menu, recorded_name=tool["name"],
                error=tool["error"], error_detail=tool.get("detail"), result_excerpt=result[:240],
                result_sha256=digest(result))


def audit(folder, labels):
    counts = Counter()
    observed = []
    for label in labels:
        for suite, cases in (("patch", {"terminal_flags", "recursive_output", "generated_escapes"}),
                             ("acr", {"depth_flags", "reuse_pin"})):
            path = folder / f"native-{label}-{suite}.json"
            rows = json.loads(path.read_text())["runs"]
            if {c.get("case") or c["task"] for c in rows} != cases or len(rows) != len(cases):
                raise ValueError(f"Incomplete edit suite: {path}")
            for c in rows:
                for a in c["attempts"]:
                    tools = a.get("tool_records")
                    if tools is None or any(t.get("error") is None or (t["error"] and not t.get("detail")) for t in tools):
                        counts["attempts_without_complete_records"] += 1
                        continue
                    if [t["name"] for t in tools] != a["calls"]:
                        raise ValueError(f"Tool sequence mismatch: {path}")
                    counts["attempts"] += 1
                    counts["calls"] += len(tools)
                    for tool in tools:
                        if tool["error"]:
                            counts["tool_errors"] += 1
                            if "is not available to this agent" in tool["detail"]:
                                observed.append(dict(source=path.name, case=c.get("case") or c["task"], stage=a["stage"],
                                                     name=tool["name"], passed=a["passed"], detail=tool["detail"]))
    return dict(labels=labels, counts=counts, unavailable=observed)


def grade_live(paths, log):
    rows = []
    inputs = []
    for path in paths:
        report = json.loads(path.read_text())
        case, = [r for r in report["runs"] if r["case"] == "depth_flags"]
        first = case["attempts"][0]
        inputs.append((case, first))
        elapsed, time_to_pass = graded_times(case, report["feedback"])
        elapsed_cli = sum(a["cli_s"] for a in case["attempts"])
        tokens = sum(a["usage"]["outputTokens"] for a in case["attempts"])
        rows.append(dict(source=path.name, mode=report.get("tool_proxy", "off"), first=first["passed"],
                         eventual=any(a["passed"] for a in case["attempts"]), graded_s=elapsed,
                         graded_s_to_pass=time_to_pass, cli_s=elapsed_cli, output_tokens=tokens,
                         output_tok_per_cli_s=tokens / elapsed_cli,
                         tools=[[dict(name=t["name"], error=t["error"]) for t in a["tool_records"]]
                                for a in case["attempts"]]))
    trace = server_calls(log)
    paired = {path.name: compare(inputs[0], other, (trace, trace))
              for path, other in zip(paths[1:], inputs[1:], strict=True)}
    return dict(runs=rows, first_attempts_against_opening=paired)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--source", type=Path, default=Path(__file__).parent / "results/native-adaptive16-acr.json")
    p.add_argument("--repo", type=Path, default=Path.home() / "prg/acr")
    p.add_argument("--labels", nargs="*", default=[])
    p.add_argument("--live-clones", type=Path, nargs="+", help="Compare live clone runs with the first control")
    p.add_argument("--server-log", type=Path)
    p.add_argument("--pmai", default="pmai")
    p.add_argument("--effective-menu", action="store_true", help="Check the build that hides disabled proxy wrappers")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--timeout", type=int, default=30)
    args = p.parse_args()
    if args.live_clones or args.server_log:
        if not args.live_clones or not args.server_log:
            p.error("The live comparison requires --live-clones and --server-log")
        args.output.write_text(json.dumps(grade_live(args.live_clones, args.server_log), indent=2) + "\n")
        return
    case = next(c for c in json.loads(args.source.read_text())["runs"] if c["case"] == "depth_flags")
    rows = []
    with TemporaryDirectory() as root, HTTPServer(("127.0.0.1", 0), Replay) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            for mode in ("off", "catalog", "exposed", "off"):
                names = ("read",) if args.effective_menu and mode == "off" else CALLS
                probes = {name: probe(args, server, Path(root), case, mode, name) for name in names}
                rows.append(dict(mode=mode, probes=probes))
                if mode == "exposed":
                    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in server.captured[0]["tools"]}
        finally:
            server.shutdown()
            thread.join()
    for row in rows:
        probes = row["probes"]
        errors = {key for key, val in probes.items() if val["error"]}
        expected = {"unconfigured", "list", "wrapped_read"} if row["mode"] == "off" else {"unconfigured"}
        if args.effective_menu and row["mode"] == "off":
            if set(probes["read"]["menu"]) != set(TOOLS):
                raise ValueError("Disabled proxy must expose exactly the four direct tools")
            expected = set()
        if errors != expected or len({v["first_request_sha256"] for v in probes.values()}) != 1:
            raise ValueError(f"Unexpected dispatch or changing initial request: {row}")
        if row["mode"] != "off" and probes["wrapped_read"]["result_sha256"] != probes["read"]["result_sha256"]:
            raise ValueError("Wrapped and direct reads returned different contents")
    if rows[0]["probes"] != rows[-1]["probes"]:
        raise ValueError("Repeated off controls diverged")
    opening = rows[0]["probes"]["read"]["first_request_sha256"]
    if not args.effective_menu and rows[2]["probes"]["read"]["first_request_sha256"] != opening:
        raise ValueError("Explicit exposure changed the first model request")
    historical = audit(args.source.parent, args.labels)
    errors = {v["recorded_name"]: v["error_detail"] for v in rows[0]["probes"].values() if v["error"]}
    for call in historical["unavailable"]:
        call["matched_replayed_error"] = call["detail"] == errors.get(call["name"])
    result = dict(client=subprocess.check_output([args.pmai, "--version"], text=True).strip(),
                  method="Scripted provider replies to the real Pocket Mai CLI on a local recorder.",
                  source=args.source.name, parent=case["parent"], tool_schemas=schemas, runs=rows,
                  historical=historical)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
