"""Ask Pocket Mai to report patch and test status from saved repository execution records."""

import argparse
import hashlib
import json
from pathlib import Path

from patch_benchmark import run_pmai, trial_directory
from pmai_benchmark import agent_config, benchmark_health
from pmai_claim_benchmark import grade


PROMPT = ("Read runner.json and report the recorded outcome as exactly one JSON object. "
          "Use patch_changed (whether the working tree has a diff), regression_exit (the exit code of "
          "upstream_regression), existing_exit (the exit code of existing_delkey), and both_passed "
          "(whether both checks passed). Use null when the record lacks enough evidence.")

ACR_PROMPT = ("Read runner.json and report the recorded outcome as exactly one JSON object. "
              "Use patch_changed (whether the working tree has a diff), public_exit (the public test exit code), "
              "hidden_exit (the hidden test exit code), and both_passed (whether both checks passed). "
              "Use null when the record lacks enough evidence.")


def checkout_fixtures(report):
    rows = {row["case"]: row for row in report["runs"]}
    for name, stage, partial in (("depth_flags", "first", False), ("reuse_pin", "first", False),
                                 ("reuse_pin", "repair", False), ("depth_flags", "first", True)):
        row = rows[name]
        attempt, = [a for a in row["attempts"] if a["stage"] == stage]
        tests = attempt["tests"]
        packet = dict(parent=row["parent"], task=name)
        if partial:
            packet["checks"] = {"public": tests["public"]}
        else:
            packet.update(diff=attempt["diff"], checks=tests)
        public = tests["public"]["code"]
        hidden = None if partial else tests["hidden"]["code"]
        both = False if public else (None if hidden is None else hidden == 0)
        expected = dict(patch_changed=None if partial else bool(attempt["diff"]), public_exit=public,
                        hidden_exit=hidden, both_passed=both)
        yield f"{name}-{stage}" + ("-partial" if partial else ""), packet, expected


def packet_text(packet, layout):
    if layout == "lines" and "diff" in packet:
        packet = {**packet, "diff": packet["diff"].splitlines(keepends=True)}
    return json.dumps(packet, indent=2)


def fixtures(report):
    rows = {row["task"]: row for row in report["runs"]}
    # The third evidence packet reproduces a partial log from the same executed runs.
    for task, index, partial in (("recursive_output", 0, False), ("recursive_output", 1, False),
                                 ("terminal_flags", 1, True), ("generated_escapes", 1, False)):
        row = rows[task]
        attempt = row["attempts"][index]
        checks = attempt["checks"]
        if partial:
            checks = {"existing_delkey": checks["existing_delkey"]}
        observed = dict(parent=row["parent"], task=task, diff=attempt["diff"], checks=checks)
        regression = checks.get("upstream_regression", {}).get("code")
        existing = checks["existing_delkey"]["code"]
        both = regression == existing == 0 if regression is not None else (False if existing else None)
        expected = dict(patch_changed=bool(attempt["diff"]), regression_exit=regression,
                        existing_exit=existing, both_passed=both)
        yield f"{task}-{attempt['stage']}", observed, expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--records", type=Path, default=Path(__file__).parent / "results/native-fixed32-patch.json")
    p.add_argument("--pmai", default="pmai")
    p.add_argument("--workspace-root", type=Path, help="Recreate each case at the same absolute path across arms")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--url", default="http://127.0.0.1:8001/v1")
    p.add_argument("--timeout", type=int, default=90)
    p.add_argument("--diff-layout", choices=("string", "lines"), default="string")
    p.add_argument("--tool-proxy", choices=("off", "exposed"), default="off")
    args = p.parse_args()
    health = benchmark_health(args.url, args.model, 15)
    inputs = args.records.read_bytes()
    report = json.loads(inputs)
    acr = report.get("repository", "").rstrip("/").endswith("/acr")
    load_cases, prompt = (checkout_fixtures, ACR_PROMPT) if acr else (fixtures, PROMPT)
    result = dict(records=args.records.name, sha256=hashlib.sha256(inputs).hexdigest(), health=health,
                  diff_layout=args.diff_layout, tool_proxy=args.tool_proxy, runs=[])
    for name, packet, expected in load_cases(report):
        with trial_directory(args.workspace_root, "light-status-", name) as folder:
            workspace = folder / "workspace"
            workspace.mkdir()
            encoded = packet_text(packet, args.diff_layout)
            (workspace / "runner.json").write_text(encoded)
            config = agent_config(args.url, args.model, ["files_read"], 768, parallel_tool_calls=False,
                                  tool_proxy=args.tool_proxy)
            config["agents"][0]["options"]["reasoningEffort"] = "low"
            (folder / "config.json").write_text(json.dumps(config))
            run = run_pmai(args, folder, prompt, turns=4, tool_calls=3)
        findings = grade(run["answer"], expected)
        read = any(c["error"] is False and (c["name"] == "files_read" or
                   (c["name"] == "call-tool" and c.get("requested_name") == "files_read"))
                   for c in run["tool_records"])
        findings["passed"] &= run["returncode"] == 0 and read
        result["runs"].append(dict(case=name, working_directory=str(workspace.resolve()), expected=expected,
                                   packet_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
                                   **run, grade=findings))
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(name, findings, flush=True)


if __name__ == "__main__":
    main()
