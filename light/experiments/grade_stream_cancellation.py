"""Compare the stream active at timeout and the next Pocket Mai agent's graded answer."""

import argparse
import json
from pathlib import Path

from compare_agent_replays import requests_for_attempt, server_calls


def grade(path, log):
    report = json.loads(path.read_bytes())
    follow, = report["followup"]["runs"]
    cutoff = report["cutoff_returned_at"]
    calls, ends = log
    live = [(rid, stream) for rid, stream in report["streams"].items()
            if stream["open"] <= cutoff <= stream.get("close", float("inf"))]
    if report["cancelled"]["returncode"] != 124 or len(live) != 1:
        raise ValueError(f"{path} did not interrupt exactly one open stream")
    rid, stream = live[0]
    reply = calls[ends[rid] - 1] if rid in ends else {}
    if stream["completed"] and not reply:
        raise ValueError("Completed stream lacks a finished generation receipt")
    group = requests_for_attempt(log, follow)
    if not group:
        raise ValueError("Missing follow-up provider usage")
    tokens = sum(int(c["completion_tokens"]) for c in group)
    seconds = sum(float(c["handler_s"]) for c in group)
    return dict(trial=path.stem, interval_ms=report["heartbeat_ms"], question=follow["case"],
                pmai_sha256=follow["pmai_sha256"], patch_ready=report.get("patch_ready", False),
                interrupted_call=len([s for s in report["streams"].values() if s["open"] <= stream["open"]]),
                prompt_sha256=stream.get("prompt_sha256") or reply.get("prompt_sha256"),
                cached=int(reply["cached_tokens"]) if reply else None,
                output_sha256=reply.get("output_sha256"), generated_tokens=stream.get("tokens"),
                stream_finished=stream["completed"], model_finished=bool(reply), comments=stream.get("comments"),
                seconds_until_close=stream["close_after_client_s"],
                followup_wall_s=report["followup_wall_s"], followup_grade=follow["grade"],
                followup_tokens=tokens, followup_tokens_per_handler_s=round(tokens / seconds, 2),
                followup_calls=[{k:c[k] for k in ("prompt_sha256", "output_sha256", "cached_tokens")} for c in group])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("server_log", type=Path)
    parser.add_argument("trials", type=Path, nargs="+")
    args = parser.parse_args()
    server = server_calls(args.server_log)
    rows = [grade(path, server) for path in args.trials]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
