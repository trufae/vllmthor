"""Recover the header declaration and schema in Pocket Mai's actual grammar regression."""

import argparse
from http.server import HTTPServer
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

from check_pmai_tool_budget import Replay
from compare_agent_replays import requests_for_attempt, server_calls
from patch_benchmark import run_pmai
from pmai_benchmark import agent_config
from pmai_claim_benchmark import answer_contract, TOOLS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--server-log", required=True, type=Path)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--repo", type=Path, default=Path.home() / "prg/radare2")
    p.add_argument("--pmai", default="pmai")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--timeout", type=int, default=30)
    p.add_argument("--required-order", action="store_true", help="Capture the live trial's ordering and timing options")
    args = p.parse_args()
    log = server_calls(args.server_log)
    rows = {}
    for name in ("answers", "both", "none-close"):
        report = json.loads((args.results / f"grammar-{name}.json").read_text())
        case = next(c for c in report["runs"] if c["case"] == "r2-append-present")
        read, = case["tool_records"]
        if read["name"] != "files_read_range" or read["error"]:
            raise ValueError("The single public-header read did not occur")
        first, last = requests_for_attempt(log, case)
        rows[name] = dict(answer=case["answer"], result_hash=read["result_sha256"],
                          first_output=first["output_sha256"], final_prompt=last["prompt_sha256"],
                          final_output=last["output_sha256"], final_cached=int(last["cached_tokens"]))
    for key in ("result_hash", "first_output", "final_prompt", "final_cached"):
        if len({row[key] for row in rows.values()}) != 1:
            raise ValueError(f"Arms did not share the recorded {key}")
    path = read["read_arguments"]["path"]
    src = subprocess.check_output(["git", "-C", args.repo, "show", case["revision"]+":"+path], text=True)
    with TemporaryDirectory(prefix="light-grammar-header-") as tmp, HTTPServer(("127.0.0.1", 0), Replay) as server:
        folder = Path(tmp)
        target = folder / "workspace" / path
        target.parent.mkdir(parents=True)
        target.write_text(src)
        schema = answer_contract(case["expected"])
        options = dict(answer_required_order=True, trace_grammar_timing=True) if args.required_order else {}
        config = agent_config(f"http://127.0.0.1:{server.server_port}/v1", args.model, TOOLS, report["max_tokens"],
                              answer_schema=schema, parallel_tool_calls=False, **options)
        (folder / "config.json").write_text(json.dumps(config))
        server.captured, server.calls = [], [read]
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            replay = run_pmai(args, folder, case["prompt"], turns=6, tool_calls=4)
        finally:
            server.shutdown()
            thread.join()
        if replay["returncode"] or replay["tool_records"][0]["result_sha256"] != read["result_sha256"]:
            raise ValueError("Pocket Mai returned different header evidence")
        opening, followup = server.captured
        wire = opening["answer_schema"]
        tools = {t["function"]["name"]: t["function"]["parameters"] for t in opening["tools"]}
        if args.required_order and any(req.get(k) is not True for req in server.captured
                                       for k in ("answer_required_order", "trace_grammar_timing")):
            raise ValueError("The real client dropped a tuned grammar option")
        if wire != schema or followup["answer_schema"] != wire:
            raise ValueError("Host and wire grammar contracts differ")
        reply, = [m["content"] for m in followup["messages"] if m.get("tool_call_id") == read["call_id"]]
        declaration, = [line for line in src.splitlines() if line.startswith("R_API") and "r_list_prepend(" in line]
        number = src.splitlines().index(declaration) + 1
        if f"{number}: {declaration}" not in reply:
            raise ValueError("The returned header did not show the checked declaration")
    result = dict(case=case["case"], revision=case["revision"], path=path, line=number, declaration=declaration,
                  wire_properties=list(wire["properties"]), wire_required=wire["required"], tool_schemas=tools, runs=rows)
    if args.required_order:
        result["forwarded_options"] = {k: opening[k] for k in ("answer_required_order", "trace_grammar_timing")}
    args.output.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
