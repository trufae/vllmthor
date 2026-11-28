"""Compare empty Pocket Mai stdout with model stop reasons and independently tested edits."""

import argparse
from collections import Counter
import json
from pathlib import Path

from compare_agent_replays import requests_for_attempt, server_calls
from compare_native_trials import after_source_review, terminal_returns_review


def audit(results, logs):
    panel = json.loads((results / "matched-coding-outcomes.json").read_bytes())["compared"]
    filenames = json.loads((results / "recursive-filename-capacity-review.json").read_bytes())
    returns = terminal_returns_review(results)
    exits, stops, empty = Counter(), Counter(), []
    seen = set()
    for label in panel:
        calls = server_calls(logs / (label + "-server.log"))
        for suite in ("patch", "acr"):
            report = results / f"native-{label}-{suite}.json"
            for case in json.loads(report.read_bytes())["runs"]:
                previous_diff = ""
                for attempt in case["attempts"]:
                    diff = attempt["diff"]
                    changed = previous_diff != diff
                    previous_diff = diff
                    exits[attempt["returncode"]] += 1
                    if attempt["returncode"] or attempt["answer"].strip():
                        continue
                    completion = attempt["last_completion_id"]
                    if completion in seen or not completion:
                        raise ValueError(f"Missing or repeated final call in {report}")
                    seen.add(completion)
                    requests = requests_for_attempt(calls, attempt)
                    stops[requests[-1]["finish_reason"]] += 1
                    passed = int(attempt["passed"])
                    reviewed = (after_source_review([{**case, "attempts": [attempt]}], filenames, passed, returns)
                                if suite == "patch" else passed)
                    empty.append(dict(source=report.name, case=case.get("case") or case["task"],
                                      stage=attempt["stage"], completion=completion, cli_s=attempt["cli_s"],
                                      output_tokens=attempt["usage"]["outputTokens"],
                                      stops=[r["finish_reason"] for r in requests], calls=attempt["calls"],
                                      diff_changed_this_attempt=changed, final_diff_bytes=len(diff.encode()),
                                      project_pass=bool(passed), reviewed_pass=reviewed))
    seconds = sum(a["cli_s"] for a in empty)
    tokens = sum(a["output_tokens"] for a in empty)
    return dict(engines=list(panel), exits=exits, empty_successful_exits=len(empty), last_stops=stops,
                changed_diff=sum(a["diff_changed_this_attempt"] for a in empty),
                project_passes=sum(a["project_pass"] for a in empty),
                reviewed_passes=sum(a["reviewed_pass"] == 1 for a in empty),
                unreviewed=sum(a["reviewed_pass"] is None for a in empty),
                cli_s=round(seconds, 3), output_tokens=tokens,
                output_tok_per_cli_s=round(tokens / seconds, 3) if seconds else None, attempts=empty)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--logs", required=True, type=Path)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.results, args.logs), indent=2) + "\n")
