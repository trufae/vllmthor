"""Audit live Pocket Mai status answers against the actual edit and test evidence."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from compare_agent_replays import requests_for_attempt, server_calls
from pmai_claim_benchmark import grade
from pmai_status_benchmark import ACR_PROMPT, PROMPT, checkout_fixtures, fixtures, packet_text


def audit(path, log):
    report = json.loads(path.read_bytes())
    records = (path.parent / report["records"]).read_bytes()
    if sha256(records).hexdigest() != report["sha256"]:
        raise ValueError(f"Source test records changed for {path}")
    source = json.loads(records)
    acr = source.get("repository", "").rstrip("/").endswith("/acr")
    packets = {name: (packet, expected) for name, packet, expected in
               (checkout_fixtures if acr else fixtures)(source)}
    cases = {}
    identities = {}
    counts = Counter()
    elapsed = 0
    for row in report["runs"]:
        name = row["case"]
        packet, expected = packets[name]
        digest = sha256(packet_text(packet, report["diff_layout"]).encode()).hexdigest()
        if (name in cases or digest != row["packet_sha256"] or expected != row["expected"]
                or row["prompt"] != (ACR_PROMPT if acr else PROMPT)):
            raise ValueError(f"Case, task or evidence changed for {path}/{name}")
        g = grade(row["answer"], expected)
        read = any(t["error"] is False and
                   (t["name"] == "files_read" or
                    (t["name"] == "call-tool" and t.get("requested_name") == "files_read"))
                   and t.get("files", {}).get("path") == "runner.json" for t in row["tool_records"])
        passed = g["passed"] and row["returncode"] == 0 and read
        if passed != row["grade"]["passed"]:
            raise ValueError(f"Independent status pass disagrees for {path}/{name}")
        unsupported = [field for field in g["wrong"] if expected[field] is None]
        contradicted = [field for field in g["wrong"] if expected[field] is not None]
        cases[name] = dict(passed=passed, read_runner=read, correct=g["correct"], omitted=g["omitted"],
                           contradicted=contradicted, unsupported_on_missing_evidence=unsupported,
                           wrong_values=g["wrong"], extra=g["extra"], format_ok=g["format_ok"])
        ids = requests_for_attempt(log, row) if log is not None else None
        if log is not None and not (ids and ids[0].get("prompt_sha256")):
            raise ValueError(f"Opening provider request could not be verified for {path}/{name}")
        identities[name] = dict(packet_sha256=digest, working_directory=row["working_directory"],
                                first_prompt_ids_sha256=ids[0].get("prompt_sha256") if ids else None)
        elapsed += row["cli_s"]
        counts.update(passed=int(passed), correct_fields=len(g["correct"]), omitted=len(g["omitted"]),
                      contradicted=len(contradicted), unsupported_on_missing_evidence=len(unsupported),
                      extra_fields=len(g["extra"]), format_errors=int(not g["format_ok"]),
                      timeouts=int(row["returncode"] == 124), output_tokens=row["usage"]["outputTokens"])
    if cases.keys() != packets.keys():
        raise ValueError(f"Incomplete status benchmark in {path}")
    return dict(records=report["records"], records_sha256=report["sha256"], cases=cases,
                identities=identities, target_adapter=report["health"].get("target_adapter"),
                totals=dict(counts, cases=len(cases), cli_s=round(elapsed, 3),
                            output_tok_per_cli_s=round(counts["output_tokens"] / elapsed, 2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--logs", type=Path, help="Directory of <variant>-server.log files")
    args = parser.parse_args()
    results = {}
    for path in args.reports:
        label = path.stem.removeprefix("native-").removesuffix("-status")
        if label in results:
            raise ValueError(f"Duplicate variant {label}")
        log = server_calls(args.logs / (label + "-server.log")) if args.logs else None
        results[label] = audit(path, log)
    controls = next(iter(results.values()))
    for label, run in results.items():
        if (run["records_sha256"] != controls["records_sha256"] or
                run["identities"] != controls["identities"]):
            raise ValueError(f"Unmatched evidence, directory or opening model inputs in {label}")
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
