"""Run real repository tasks with controlled shared or unrelated KV cache prefixes."""

import _light_path

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from experiments.runtime.cache_probe import PLAN, RECEIPT
from compare_agent_replays import first_token_difference, matched_prefix_cost, requests_for_attempt, server_calls, tool_evidence
from grade_edit_claims import completion_verdict, evidence_key
from pmai_benchmark import benchmark_health
from pmai_edit_benchmark import FIXTURE_GIT_DATE, docker_command


def summarize(runs):
    controls = {}
    results = []
    for run in runs:
        receipt = run["receipt"]
        key = run["case"], receipt["length"]
        if run["condition_met"] and not receipt["shared"]:
            controls.setdefault(key, run)
    for run in runs:
        receipt, raw = run["receipt"], run["raw"]
        attempts = raw.get("attempts", [raw])
        cli = sum(a["cli_s"] for a in attempts)
        tokens = sum(a["usage"]["outputTokens"] for a in attempts)
        row = dict(case=run["case"], length=receipt["length"], shared=receipt["shared"],
                   condition_met=run["condition_met"], observed_cached=receipt["cached_tokens"],
                   primer_s=round(receipt["setup_s"], 3), cli_s=round(cli, 3),
                   cli_excluding_primer_s=round(cli - receipt["setup_s"], 3),
                   output_tokens=tokens, output_tok_per_cli_s=round(tokens / cli, 2))
        if "make_trace" in run or "client_build" in run:
            row.update({k: run[k] for k in ("make_trace", "client_build") if k in run})
            row["graded_s"] = round(sum(a["graded_wall_s"] for a in attempts), 3)
            tools = [t for a in attempts for t in a["tool_records"]]
            reads = [(t["name"], json.dumps(t["read_arguments"], sort_keys=True), t["result_sha256"])
                     for t in tools if "read_arguments" in t and "result_sha256" in t]
            row.update(tool_calls=len(tools), tool_errors=sum(t["error"] for t in tools),
                       repeated_identical_reads=len(reads) - len(set(reads)),
                       changed_file=any(a["diff"] for a in attempts))
        if "attempts" in raw:
            row.update(first_pass=attempts[0]["passed"], eventual_pass=any(a["passed"] for a in attempts))
        else:
            grade = raw["grade"]
            row.update(passed=grade["passed"], wrong=grade["wrong"], omitted=grade["omitted"])
        control = controls.get((run["case"], receipt["length"]))
        if control is not None and run["condition_met"]:
            reference = control["raw"]
            before = reference.get("attempts", [reference])[0].get("server_calls")
            after = attempts[0].get("server_calls")
            row["same_opening_ids"] = receipt["prompt_sha256"] == control["receipt"]["prompt_sha256"]
            if before and after:
                row["first_attempt_token_difference"] = first_token_difference(before, after)
        results.append(row)
    return results


def compare_make_runs(report, reviews):
    runs = report["runs"]
    if ([r.get("make_trace") for r in runs] != [False, True, False] or not all(
            r["condition_met"] and r["receipt"]["cached_tokens"] == 0 for r in runs)):
        raise ValueError("Expected cold opening requests for quiet, traced and closing quiet diagnostics")
    cases = [r["raw"] for r in runs]
    if len({(c["parent"], c["fix"], c["working_directory"], r["pmai"]) for c, r in zip(cases, runs)}) != 1:
        raise ValueError("The checkout, workspace or client changed")
    prompts = [c["attempts"][0]["prompt"] for c in cases]
    line = "make: 'project' is up to date.\n"
    if prompts[0] != prompts[2] or prompts[1].count(line) != 1 or prompts[1].replace(line, "") != prompts[0]:
        raise ValueError("The trace changed more than the public Make decision in the opening prompt")
    arms = summarize(runs)
    for arm, case in zip(arms, cases, strict=True):
        arm["completion_reports"] = [completion_verdict(a, evidence_key(case, a), reviews) for a in case["attempts"]]
    controls = []
    closing = {a["stage"]: a for a in cases[-1]["attempts"]}
    for left in cases[0]["attempts"]:
        right = closing.get(left["stage"])
        if right is None or not left["server_calls"] or not right["server_calls"]:
            controls.append(dict(stage=left["stage"], comparable=False))
            continue
        cost = matched_prefix_cost(left["server_calls"], right["server_calls"])
        controls.append(dict(stage=left["stage"], same_reply=left["answer"] == right["answer"],
                             same_diff=left["diff"] == right["diff"], same_tools=tool_evidence(left) == tool_evidence(right),
                             same_calls=cost is not None and cost["calls"] == len(left["server_calls"]) == len(right["server_calls"]),
                             **(cost or {})))
    h = report["health"]
    return dict(added_diagnostic=line.strip(), settings=dict(ranked_rows=h["draft_code_rows"], depth=h["draft_depth"],
                vocabulary=h["draft_vocab"]), arms=arms, quiet_controls=controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workspace-root", required=True, type=Path)
    parser.add_argument("--container", default="inkling-light")
    parser.add_argument("--url", default="http://127.0.0.1:8001/v1")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-make-trace", action="store_true",
                        help="Compare quiet, traced and quiet changed-pin diagnostics with cold opening requests")
    mode.add_argument("--compare-clients", nargs=2, metavar=("INSTALLED", "LOCAL"), type=Path,
                      help="Compare two Pocket Mai executables on actual acr patches with cold opening requests")
    args = parser.parse_args()
    health = benchmark_health(args.url, "inkling-light", 30)
    if not health.get("cache_probe"):
        parser.error("Start the native server with --probe-prefix-cache first")
    docker = docker_command()
    report = dict(health=health, runs=[])
    # Use both lengths on the tuning bug. Reverse the 512-token order across held-out cases.
    conditions = [(512, False), (512, True), (2048, True), (2048, False), (512, False)]
    trials = {"reuse_pin": conditions, "depth_flags": [(512, True), (512, False)],
              "sdb-negative": [(512, False), (512, True)], "sdb-stack": [(512, True), (512, False)]}
    if args.compare_make_trace:
        trials = {"reuse_pin": [(512, False)] * 3}
        report["fixture_git_date"] = FIXTURE_GIT_DATE
    if args.compare_clients:
        clients = dict(zip(("installed", "local"), args.compare_clients, strict=True))
        report["executables"] = {}
        for label, path in clients.items():
            with path.open("rb") as binary:
                report["executables"][label] = file_digest(binary, "sha256").hexdigest()
        if len(set(report["executables"].values())) != 2:
            parser.error("The client comparison requires two distinct executable hashes")
        client_order = {"depth_flags": ("installed", "local", "installed"), "reuse_pin": ("local", "installed", "local")}
        trials = {case: [(512, False)] * len(order) for case, order in client_order.items()}
        report["fixture_git_date"] = FIXTURE_GIT_DATE
    editor = Path(__file__).with_name("pmai_edit_benchmark.py")
    claims = Path(__file__).with_name("pmai_claim_benchmark.py")
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        for case, arms in trials.items():
            for index, (length, shared) in enumerate(arms):
                plan = dict(length=length, shared=shared)
                command = ["exec", "-i", args.container, "python3", "-c",
                           "import sys;from pathlib import Path;p=Path(sys.argv[1]);t=p.with_suffix('.tmp');"
                           "Path(sys.argv[2]).unlink(missing_ok=True);t.write_bytes(sys.stdin.buffer.read());t.replace(p)",
                           str(PLAN), str(RECEIPT)]
                subprocess.run(docker(command), input=json.dumps(plan), text=True, check=True)
                path = folder / "run.json"
                path.unlink(missing_ok=True)
                is_edit = case in ("reuse_pin", "depth_flags")
                cli = [editor, "--edit", "patch"] if is_edit else [claims, "--behavior"]
                if args.compare_make_trace and index == 1:
                    cli.append("--make-trace")
                if args.compare_clients:
                    label = client_order[case][index]
                    cli.extend(["--pmai", str(clients[label].resolve())])
                try:
                    subprocess.run([sys.executable, cli[0], path, *cli[1:], "--tasks", case,
                                    "--url", args.url, "--workspace-root", args.workspace_root], check=True)
                    case_report = json.loads(path.read_text())
                    row, = case_report["runs"]
                    receipt = json.loads(subprocess.check_output(docker(["exec", args.container, "cat", str(RECEIPT)])))
                    if any(receipt[k] != v for k, v in plan.items()):
                        raise ValueError("Server acknowledged a different primer")
                    log_path = folder / "server.log"
                    with log_path.open("w") as log:
                        subprocess.run(docker(["logs", args.container]), stdout=log, stderr=subprocess.STDOUT, check=True)
                    log = server_calls(log_path)
                    first = row["attempts"][0] if is_edit else row
                    opening = log[0][log[1][receipt["completion_id"]] - 1]
                    for attempt in row.get("attempts", [row]):
                        calls = requests_for_attempt(log, attempt)
                        if calls is None and attempt["returncode"] == 124:
                            attempt["server_calls"] = None
                            continue
                        if not calls or any("prompt_sha256" not in c for c in calls):
                            raise ValueError("Missing measured request or token digest")
                        attempt["server_calls"] = calls
                    if first["server_calls"]:
                        opening_index = log[1][first["last_completion_id"]] - len(first["server_calls"])
                        if opening_index != log[1][receipt["completion_id"]] - 1:
                            raise ValueError("The primer did not condition the first Pocket Mai request")
                    if opening["prompt_sha256"] != receipt["prompt_sha256"]:
                        raise ValueError("Actual opening input differs from the input used to construct the primer")
                    hit = receipt["cached_tokens"] == (length if shared else 0)
                    report["runs"].append(dict(case=case, receipt=receipt, condition_met=hit,
                                               pmai=case_report["pmai"], raw=row))
                    if args.compare_make_trace:
                        report["runs"][-1]["make_trace"] = case_report.get("make_trace", False)
                    if args.compare_clients:
                        report["runs"][-1]["client_build"] = label
                        if not hit:
                            raise ValueError("The client comparison requires a cold opening request")
                    report["summary"] = summarize(report["runs"])
                    if args.compare_make_trace and len(report["runs"]) == 3:
                        reviews = Path(__file__).parent / "results/edit-completion-reviews.json"
                        report["comparison"] = compare_make_runs(report, json.loads(reviews.read_text())["reviews"])
                    temporary = args.output.with_suffix(".tmp")
                    temporary.write_text(json.dumps(report, indent=2) + "\n")
                    temporary.replace(args.output)
                    print(case, plan, "cached tokens", receipt["cached_tokens"], flush=True)
                finally:
                    subprocess.run(docker(["exec", args.container, "rm", "-f", str(PLAN), str(RECEIPT)]), check=True)


if __name__ == "__main__":
    main()
