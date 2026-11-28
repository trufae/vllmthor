"""Find finished server calls between two independently reconciled Pocket Mai usage ledgers."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re

from compare_agent_replays import requests_for_attempt, server_calls


def audit(reports, log, timestamped):
    calls, offsets = server_calls(log)
    ids = list(offsets)
    times = {}
    for line in timestamped.read_text().splitlines():
        match = re.search(r"^(\S+) .*Light (chatcmpl-\w+) method=", line)
        if match:
            times[match[2]] = datetime.fromisoformat(match[1])
    windows = []
    for report in reports:
        for case in json.loads(report.read_bytes())["runs"]:
            for attempt in case.get("attempts", [case]):
                counted = requests_for_attempt((calls, offsets), attempt)
                if not counted:
                    raise ValueError("A complete client usage ledger is required to bound each gap")
                end = offsets[attempt["last_completion_id"]]
                windows.append((end - len(counted), end, case.get("task") or case["case"], attempt))
    gaps = []
    for first, following in zip(windows, windows[1:]):
        start, end, case, attempt = first
        if end > following[0]:
            raise ValueError("Overlapping attempt ledgers")
        if end == following[0]:
            continue
        if attempt["returncode"] != 124:
            raise ValueError("Unassigned provider call after an attempt that did not time out")
        for i in range(end, following[0]):
            call = calls[i]
            upper = times[ids[start]].timestamp() + attempt["cli_s"]
            gaps.append(dict(case=case, stage=attempt.get("stage"), first_billed_id=ids[start],
                             last_billed_id=ids[end-1], extra_id=ids[i], next_billed_id=ids[following[0]],
                             first_billed_end=times[ids[start]].isoformat(), unbilled_end=times[ids[i]].isoformat(),
                             cli_s=attempt["cli_s"], handler_s=float(call["handler_s"]),
                             finish_reason=call["finish_reason"], completion_tokens=int(call["completion_tokens"]),
                             minimum_seconds_past_cli_exit=round(max(0, times[ids[i]].timestamp()-upper), 3)))
    return dict(sources=[p.name for p in reports], attempts=len(windows),
                unbilled_tokens=sum(a["completion_tokens"] for a in gaps),
                unbilled_handler_s=round(sum(a["handler_s"] for a in gaps), 4), gaps=gaps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--timestamped", type=Path, required=True)
    p.add_argument("reports", nargs="+", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(audit(args.reports, args.log, args.timestamped), indent=2) + "\n")
