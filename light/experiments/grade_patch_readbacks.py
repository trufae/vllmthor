"""Compare the actual rereads, edits, and time on the three matched Pocket Mai tasks."""

import argparse
import json
from pathlib import Path
import re

from compare_native_trials import after_source_review, filename_capacity


def added_lines(diff, default_path):
    path = default_path
    number = None
    changed = {}
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[4:].strip().removeprefix("b/") or default_path
            number = None
        elif line.startswith("@@ "):
            number = int(re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)[1])
        elif number is not None and line.startswith((" ", "+")):
            if line.startswith("+"):
                changed.setdefault(path, set()).add(number)
            number += 1
    return changed


def read_after_edit(attempt, target):
    records = attempt["tool_records"]
    edits = [(i, set(r.get("edit_paths", []))) for i, r in enumerate(records)
             if r["name"] == "files_patch" and r["error"] is False]
    if not edits:
        return None
    last, paths = edits[-1]
    reads = [r["read_arguments"] for r in records[last + 1:] if r["error"] is False
             and r["name"] in ("files_read", "files_read_range") and r.get("files", {}).get("path") in paths]
    changed = added_lines(attempt["diff"], target)
    overlap = any(args.get("start_line", 1) <= n <= args.get("end_line", n)
                  for args in reads for n in changed.get(args["path"], set()))
    return dict(paths=sorted(paths), reads=reads, requested_an_added_line=overlap)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--dir", type=Path, default=Path(__file__).parent / "results")
    args = p.parse_args()
    review = json.loads((args.dir / "recursive-filename-capacity-review.json").read_text())
    result = {}
    controls = {}
    for mode in ("open", "readback", "contracts", "close"):
        cases = []
        for suite, task_names in (("sdb", ("recursive_output", "generated_escapes")), ("acr", ("depth_flags",))):
            if mode == "open":
                kind = "patch" if suite == "sdb" else "acr"
                source = f"native-tiles-stock-open-{kind}.json"
            else:
                source = f"patch-review-{mode}-{suite}.json"
            trial = json.loads((args.dir / source).read_text())
            assert trial["patch_review"] == (mode if mode in ("readback", "contracts") else "none")
            by_task = {r.get("task", r.get("case")): r for r in trial["runs"]}
            for name in task_names:
                r = by_task[name]
                identity = (r["parent"], r["working_directory"], r["target"])
                if mode == "open":
                    controls[name] = identity
                elif identity != controls[name]:
                    raise ValueError(f"Unmatched task {name} in {source}")
                attempts = r["attempts"]
                passed = any(a["passed"] for a in attempts)
                reviewed = after_source_review([r], review, int(passed)) if name == "recursive_output" else int(passed)
                cli = sum(a["cli_s"] for a in attempts)
                edits = [v for a in attempts if (v := read_after_edit(a, r["target"])) is not None]
                cases.append(dict(report=source, case=name, first=attempts[0]["passed"], eventual=passed,
                                  after_source_review=reviewed, cli_s=round(cli, 4),
                                  measured_sdb_s=round(r["upfront_diagnostic_s"] + sum(a["wall_s"] for a in attempts), 4)
                                  if suite == "sdb" else None, output_tokens=sum(a["usage"]["outputTokens"] for a in attempts),
                                  attempts=len(attempts), final_edits=edits,
                                  filename_capacity=filename_capacity([r], review) if name == "recursive_output" else None))
        cli = sum(r["cli_s"] for r in cases)
        total_tokens = sum(r["output_tokens"] for r in cases)
        edits = [e for r in cases for e in r["final_edits"]]
        reviewed = [r["after_source_review"] for r in cases]
        result[mode] = dict(cases=cases, first=sum(r["first"] for r in cases), eventual=sum(r["eventual"] for r in cases),
                            reviewed=None if None in reviewed else sum(reviewed), cli_s=round(cli, 4),
                            provider_output_tokens=total_tokens, output_tok_per_cli_s=round(total_tokens / cli, 3),
                            attempts_with_edits=len(edits), rereads=sum(bool(e["reads"]) for e in edits),
                            reads_of_added_lines=sum(e["requested_an_added_line"] for e in edits))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
