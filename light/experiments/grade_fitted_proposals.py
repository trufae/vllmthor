"""Attribute prompt-fitted proposal acceptance and phase time to real Pocket Mai attempts."""

import argparse
from collections import Counter
import json
from pathlib import Path

from compare_agent_replays import requests_for_attempt, server_calls


def grade(reports, log):
    calls = server_calls(log)
    attempts = []
    for report in reports:
        for case in json.loads(report.read_bytes())["runs"]:
            for attempt in case.get("attempts", [case]):
                group = requests_for_attempt(calls, attempt) if attempt.get("last_completion_id") else None
                row = dict(report=report.name, case=case.get("case") or case["task"],
                           stage=attempt.get("stage", "answer"), cli_s=attempt["cli_s"], status=attempt["returncode"],
                           ledger_calls=attempt["usage"]["callCount"], output_tokens=attempt["usage"]["outputTokens"],
                           last_completion_id=attempt.get("last_completion_id"))
                attempts.append(row)
                if not group:
                    continue
                times, by_position = Counter(), Counter()
                reused = missing = 0
                widths = Counter()
                proposed = matched = passes = 0
                span = group[0]["fitted"]["fitted_span"]
                for call in group:
                    sample = call["fitted"]
                    counts = sample["accepted_by_position"]
                    if (len(counts) != span or sample["fitted_span"] != span or sum(counts) != sample["matched"]
                            or counts != sorted(counts, reverse=True) or sample["matched"] > sample["proposed"]):
                        raise ValueError(f"Inconsistent prefix acceptance in {row['case']}")
                    by_position.update(dict(enumerate(counts)))
                    if "proposal_width_counts" in sample:
                        sizes = sample["proposal_width_counts"]
                        if len(sizes) != span or sum(i*n for i,n in enumerate(sizes, 1)) != sample["proposed"]:
                            raise ValueError(f"Offered widths disagree with the token count in {row['case']}")
                        widths.update(dict(enumerate(sizes, 1)))
                    reused += sample.get("reused_anchors", 0)
                    missing += sample.get("missing_feature_tails", 0)
                    for key in ("target_s", "prepare_s", "draft_s", "check_s"):
                        times[key] += sample[key]
                    times["handler_s"] += float(call["handler_s"])
                    proposed += sample["proposed"]
                    matched += sample["matched"]
                    passes += sample["target_passes"]
                row.update(span=span, proposed=proposed, matched=matched, target_passes=passes,
                           accepted_by_position=[by_position[i] for i in range(span)],
                           seconds={k: round(v, 5) for k,v in times.items()})
                if widths:
                    row.update(scored_spans=widths.total(), anchor_passes=passes-widths.total(),
                               offered_by_position=[sum(widths[n] for n in range(i, span+1)) for i in range(1,span+1)])
                if "reused_anchors" in group[0]["fitted"]:
                    row.update(reused_anchors=reused, missing_feature_tails=missing)
    verified = [a for a in attempts if "span" in a]
    if not verified:
        raise ValueError("No fitted request with a matching client usage ledger")
    span = verified[0]["span"]
    if any(a["span"] != span for a in verified):
        raise ValueError("Different fitted configurations within one report")
    offered = sum(a["proposed"] for a in verified)
    kept = sum(a["matched"] for a in verified)
    return dict(span=span, attempts=attempts, attempts_with_request_counters=len(verified),
                ledger_calls_with_counters=sum(a["ledger_calls"] for a in verified),
                proposed=offered, matched=kept, accepted_fraction=kept / offered if offered else None,
                accepted_by_position=[sum(a["accepted_by_position"][i] for a in verified) for i in range(span)],
                seconds={k: round(sum(a["seconds"][k] for a in verified), 3) for k in verified[0]["seconds"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(grade(args.reports, args.log), indent=2) + "\n")
