"""Independently test single fenced scripts that Pocket Mai returned with surrounding prose."""

import argparse
import json
import hashlib
from pathlib import Path
from pmai_edit_benchmark import TARGET, check_script, docker_command, git, grade, shell_block
from pmai_benchmark import edit_source, middle_edit_expected, single_fenced_block


def audit(record, repo, image, docker):
    original = git(repo, "show", record["parent"] + ":" + TARGET)
    upstream = git(repo, "show", record["fix"] + ":tests/test-wrap.sh").decode() if record["case"] == "reuse_pin" else ""
    scripts = check_script(record["case"], upstream)
    attempts = []
    for attempt in record["attempts"]:
        code = shell_block(attempt["answer"])
        tests = None
        if code is not None:
            tests = grade(code.encode(), scripts, docker, image)
        passed = bool(tests and attempt["intact"] and attempt["returncode"] == 0 and code.encode() != original
                      and all(test["code"] == 0 for test in tests.values()))
        attempts.append(dict(stage=attempt["stage"], strict_applied=attempt["reply_applied"],
                             strict_passed=attempt["passed"], extracted=code is not None,
                             passes_independent_tests=passed, tests=tests))
    return dict(case=record["case"], parent=record["parent"], fix=record["fix"], attempts=attempts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", type=Path, default=Path.home() / "prg/acr")
    parser.add_argument("--image", default="vllm:r38.3.arm64-sbsa-cu130-24.04-build-essential")
    args = parser.parse_args()
    report = json.loads(args.input.read_text())
    if report.get("edit") == "output":
        docker = docker_command()
        result = dict(original=args.input.name, image=args.image,
                      cases=[audit(row, args.repo, args.image, docker) for row in report["runs"]])
    elif "edit_sections" in report and "Set workers to 9" in report["prompt"]:
        n = report["edit_sections"]
        source = edit_source(n)
        if hashlib.sha256(source.encode()).hexdigest() != report["fixture_sha256"]:
            raise ValueError("Archive fixture digest differs")
        expected = middle_edit_expected(source, n//2)
        runs = []
        for row in report["runs"]:
            extracted = single_fenced_block(row["answer"], ("","toml"))
            exact = extracted == expected
            passed = exact and row["saw_source"] and row["facts"]["source_unchanged"] and row["returncode"] == 0
            runs.append(dict(run=row["run"], strict_pass=row["passed"], exact_file_in_block=exact, passed=passed))
        result = dict(original=args.input.name, fixture_sha256=report["fixture_sha256"], runs=runs)
    else:
        parser.error("expected an acr complete-file or middle TOML edit benchmark")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
