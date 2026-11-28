"""Match Pocket Mai's final measured request to the source spans retained by Light."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from pmai_claim_benchmark import ORACLE


def intervals(chunks):
    merged = []
    for start, end in sorted(chunks):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def grade_case(case, trace, repo_root):
    prefix = f"{case['case']}@{case['revision'][:9]}/"
    if not trace["source"].startswith(prefix):
        raise ValueError(f"Source label disagrees with the matched request for {case['case']}")
    # The short-input path includes the whole input and omits the pinned/selected partition.
    whole = "pinned" not in trace
    if whole and (trace["original_tokens"] != trace["retained_tokens"] or trace["selected"]):
        raise ValueError("Inconsistent short-input metadata")
    documents = {}
    grades = []
    for index, first, last in ORACLE[case["case"].removesuffix("-present")]:
        path = case["paths"][index]
        if path not in documents:
            documents[path] = subprocess.check_output(["git", "-C", repo_root / case["repo"], "show",
                                                       f"{case['revision']}:{path}"]).decode().splitlines(keepends=True)
        lines = documents[path]
        if not 1 <= first <= last <= len(lines):
            raise ValueError(f"Invalid reference interval for {path}: {first}-{last}")
        start = sum(map(len, lines[:first - 1]))
        end = start + sum(map(len, lines[first - 1:last]))
        name = prefix + path
        excerpt = f"{name} lines {first}-{last}"
        coverage = []
        for span in trace["selected"]:
            if span["source"] not in (name, excerpt):
                continue
            offset = start if span["source"] == excerpt else 0
            left, right = max(start, offset + span["start"]), min(end, offset + span["end"])
            if left < right:
                coverage.append((left, right))
        if whole or name in trace["pinned"] or excerpt in trace["pinned"]:
            coverage = [(start, end)]
        covered = sum(b - a for a, b in intervals(coverage))
        grades.append(dict(path=path, first_line=first, last_line=last, characters=end - start, covered=covered,
                           complete=covered == end - start))
    return grades


def returned_functions(case, trace):
    """Measure complete definition text retrieved by the client in the final request."""
    reads = []
    for tool in case.get("tool_records", []):
        if tool["name"] != "files_get_function" or tool.get("error") is not False:
            continue
        content = tool.get("function_result", [])
        index = tool.get("result_message_index")
        if len(content) != 1:
            continue
        text = content[0].get("text", {}).get("_0", "")
        header, sep, body = text.partition("\n\n")
        if not header.startswith("Function ") or not sep or not body:
            continue
        result = dict(call=tool["call_id"], function=tool["read_arguments"].get("name"), characters=len(body))
        if index is None:
            reads.append(dict(**result, source=None, covered=None, complete=None))
            continue
        name = f"message-{index}"
        start, end = len(header) + len(sep), len(text)
        if "pinned" not in trace or name in trace["pinned"]:
            covered = end - start
        else:
            pieces = [(s["start"], s["end"]) for s in trace["selected"] if s["source"] == name]
            if tool.get("latest_result"):
                # The context packer also keeps both ends of an oversized latest tool result.
                pieces.extend([(0, 640), (max(0, end - 1800), end)])
            clipped = [(max(start, a), min(end, b)) for a, b in pieces if a < end and b > start]
            covered = sum(b - a for a, b in intervals(clipped))
        reads.append(dict(**result, source=name, covered=covered, complete=covered == len(body)))
    return reads


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--server-log", type=Path, required=True)
    p.add_argument("--reports", type=Path, required=True, nargs="+")
    p.add_argument("--repo-root", type=Path, default=Path.home() / "prg")
    args = p.parse_args()
    traces = {}
    with args.server_log.open() as log:
        for line in log:
            if "Light evidence " in line:
                request, payload = line.split("Light evidence ", 1)[1].split(" ", 1)
                if request in traces:
                    raise ValueError(f"Duplicate evidence for request {request}")
                traces[request] = json.loads(payload)
    reports = {}
    for path in args.reports:
        trial = json.loads(path.read_text())
        rows = []
        totals = Counter()
        for case in trial["runs"]:
            request = case.get("last_completion_id")
            trace = traces.get(request)
            row = dict(case=case["case"], request=request, matched=bool(trace), cli_returncode=case["returncode"],
                       answer_grade=case["grade"])
            if trace:
                selector = "symbols" if trial["evidence"] == "symbols" else "focused"
                if trace["selector"] != selector:
                    raise ValueError(f"Unexpected selector for {request}")
                row["trace"] = trace
                spans = row["reference_excerpts"] = grade_case(case, trace, args.repo_root)
                if trial.get("function_tool") in ("guided", "retained", "available"):
                    row["returned_functions"] = returned_functions(case, trace)
                totals.update(matched=1, references=len(spans), complete=sum(s["complete"] for s in spans),
                              characters=sum(s["characters"] for s in spans), covered=sum(s["covered"] for s in spans))
            rows.append(row)
        reports[path.name] = dict(cases=len(rows), totals=dict(totals), runs=rows)
    args.output.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
