"""Verify a complete training corpus against the real Pocket Mai ledger and server token digests."""

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path

from collect_proposal_trajectories import CASES, REVISIONS
from compare_agent_replays import requests_for_attempt, server_calls
from pmai_shortlist_repair_benchmark import digest


def check_trace(trace, receipt):
    for key, receipt_field in (("prompt_ids", "prompt_sha256"), ("tokens", "output_sha256")):
        if digest(trace[key]) != receipt[receipt_field]:
            raise ValueError(f"Stored {key} disagrees with the served request")
    if trace["unaligned"] or trace["first_mismatch"]:
        raise ValueError("Unaligned trajectory")
    last_pos = -1
    previous_row = None
    for row in trace["rows"]:
        pos, depth = row["position"], row["depth"]
        ids, scores = row["candidates"], row["scores"]
        if not (last_pos < pos < len(trace["tokens"]) and pos > 0 and 0 <= depth < 7
                and trace["tokens"][pos - 1:pos + 1] == [row["previous"], row["gold"]]
                and len(set(ids)) == len(ids) == len(scores) == 8 and all(map(math.isfinite, scores))
                and row["stock"] in ids and scores[ids.index(row["stock"])] == max(scores)):
            raise ValueError("Invalid recorded teacher or ranking")
        if depth and not (previous_row and pos == last_pos + 1 and depth == previous_row["depth"] + 1
                          and previous_row["gold"] == previous_row["stock"]):
            raise ValueError("Ranking depends on an unverified draft predecessor")
        previous_row, last_pos = row, pos


def audit(corpus, server):
    cases = sorted(corpus["cases"], key=lambda row: row["index"])
    if len(cases) != len(CASES) or corpus["revisions"] != REVISIONS:
        raise ValueError("The pinned corpus is incomplete or revisions changed")
    calls, ends = server
    seen = set()
    summary = {}
    for index, (case, fixture) in enumerate(zip(cases, CASES, strict=True)):
        repo, path, task = fixture
        if (case["index"], case["repo"], case["path"], case["task"], case["complete"]) != (index, repo, path, task, True):
            raise ValueError(f"Missing or incomplete case {index}")
        if case["split"] != ("tune" if repo == "mai" else "train"):
            raise ValueError("Corpus split changed")
        run = case["run"]
        group = requests_for_attempt(server, run)
        traces = case["traces"]
        if not group or len(group) != len(traces) or run["returncode"]:
            raise ValueError("Missing completed receipts")
        end = ends[run["last_completion_id"]]
        if sorted(ends[t["request_id"]] for t in traces) != list(range(end - len(group) + 1, end + 1)):
            raise ValueError("Traces do not cover the client's exact requests")
        counts = summary.setdefault(repo, Counter())
        counts["tasks"] += 1
        for t in traces:
            request = t["request_id"]
            if request in seen:
                raise ValueError("Request occurs in multiple conversations")
            seen.add(request)
            check_trace(t, calls[ends[request] - 1])
            counts.update(calls=1, input_tokens=len(t["prompt_ids"]), output_tokens=len(t["tokens"]),
                          rows=len(t["rows"]), worker_readbacks=t["worker_readbacks"], width_only=t["width_only_offers"],
                          stock_correct=sum(r["stock"] == r["gold"] for r in t["rows"]),
                          in_eight=sum(r["gold"] in r["candidates"] for r in t["rows"]))
    return dict(revisions=REVISIONS, model=corpus["health"]["revision"], cases=len(cases), summaries=summary,
                pmai_sha256=sorted({c["run"]["pmai_sha256"] for c in cases}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("server_log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.corpus, "rt") as stream:
        report = audit(json.load(stream), server_calls(args.server_log))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
