#!/usr/bin/env python3
"""Compare complete-file writes and exact replacements on historical acr-wrap fixes."""

import argparse
import difflib
import io
import json
import re
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile
import time

from patch_benchmark import PATCH_REVIEW, messages, run_pmai, stop_blank_repair, trial_directory
from pmai_benchmark import agent_config, benchmark_health, single_fenced_block
from pmai_repo_benchmark import git, manifest


TARGET = "src/acr-wrap"
# Recreate the Git object IDs shown to the opening stock client on the reuse task.
FIXTURE_GIT_DATE = "1795842000 +0000"
CASES = {
    "depth_flags": ("048e1722d3c666123010fe0309435a9d9869de87",
                    "Fix shallow clone depth handling in the generated Makefile. If a git wrap has a depth, "
                    "pass it to clone and to any fetch. Keep both pinned and unpinned wraps working without a depth."),
    "reuse_pin": ("3898457e5ff818941a9ea03eb8477854128b3bf1",
                  "Fix pinned git subprojects. A second make with the same revision must reuse the existing "
                  "checkout even with the remote offline. Handle tags, full refs, hashes and branches, replace "
                  "a checkout on a changed pin, and propagate failure for missing revisions."),
}


def docker_command():
    if subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                      capture_output=True).returncode == 0:
        return lambda argv: ["docker", *argv]
    return lambda argv: ["sg", "docker", "-c", shlex.join(["docker", *argv])]


def check_script(mode, upstream, make_trace=False):
    if mode == "reuse_pin":
        # Change the pin in an existing checkout for the public reproduction.
        # The upstream test also covers offline reuse, branches and bad refs.
        make_output = "--trace" if make_trace else ">/dev/null"
        public = upstream.split("for revision in v1 v1-annotated", 1)[0] + f"""
generate v1
check_revision "$OLD_REVISION"
generate "$NEW_REVISION"
"$MAKE" {make_output}
actual=$(git -C project rev-parse HEAD)
if [ "$actual" != "$NEW_REVISION" ]; then
    echo "Changed pin was ignored: expected $NEW_REVISION, found $actual"
    exit 1
fi
"""
        return public, upstream
    preamble = """#!/bin/sh
set -eu
cd "$(mktemp -d)"
wrap() {
    printf '[wrap-git]\\nurl = file:///local/source\\ndirectory = project\\n' > project.wrap
    [ -z "$1" ] || echo "revision = $1" >> project.wrap
    [ -z "$2" ] || echo "depth = $2" >> project.wrap
    sh "$ACR_WRAP" project.wrap > Makefile
}
expect() {
    awk '{$1=$1; print}' Makefile | grep -Fx -- "$1" >/dev/null || {
        echo "missing recipe: $1"; cat Makefile; exit 1;
    }
}
"""
    public = preamble + """
wrap v1 3
expect "git clone --no-checkout --depth=3 file:///local/source project"
"""
    hidden = preamble + """
for depth in 7 ''; do
    flag=''
    [ -z "$depth" ] || flag="--depth=$depth "
    wrap '' "$depth"
    expect "git clone ${flag}file:///local/source project"
    wrap release "$depth"
    expect "git clone --no-checkout ${flag}file:///local/source project"
    expect "cd project && git fetch ${flag}origin release"
done
"""
    return public, hidden


def grade(source, scripts, docker, image, *, output_limit=1600):
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        root.chmod(0o755)
        (root / "acr-wrap").write_bytes(source)
        for key, script in zip(("public", "hidden"), scripts, strict=True):
            (root / (key + ".sh")).write_text(script)
        for key in ("public", "hidden"):
            command = docker(["run", "--rm", "--runtime=runc", "--network=none", "--read-only",
                              "--cap-drop=ALL", "--user=65534:65534", "--pids-limit=96",
                              "--tmpfs", "/tmp:exec,nosuid,mode=1777", "-e", "HOME=/tmp",
                              "-e", "GIT_AUTHOR_DATE=" + FIXTURE_GIT_DATE, "-e", "GIT_COMMITTER_DATE=" + FIXTURE_GIT_DATE,
                              "-e", "ACR_WRAP=/fixture/acr-wrap", "-v", str(root) + ":/fixture:ro",
                              "--entrypoint", "/usr/bin/timeout", image, "30", "sh", "/fixture/" + key + ".sh"])
            start = time.perf_counter()
            run = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=60)
            results[key] = dict(code=run.returncode, stdout=run.stdout[-output_limit:], stderr=run.stderr[-output_limit:],
                                seconds=round(time.perf_counter() - start, 4))
    return results


def public_feedback(check):
    # The raw observation keeps wall time and private scratch paths for later auditing.
    return {"code": check["code"], **{k: re.sub(r"/tmp/acr-wrap-test\.[a-zA-Z0-9]{6}\b",
                                                "/tmp/acr-wrap-test", check[k]) for k in ("stdout", "stderr")}}


def shell_block(reply, envelope="one-block"):
    if envelope == "strict":
        match = re.fullmatch(r"\s*```(?:sh|bash|shell)?[ \t]*\n(.*\n)```\s*", reply, re.S)
        if match and match[1].startswith("#!") and "\n```" not in match[1]:
            return match[1]
        return None
    source = single_fenced_block(reply, ("","sh","bash","shell"))
    return source if source and source.startswith("#!") else None


def run_case(args, name, docker):
    fix, question = CASES[name]
    parent = git(args.repo, "rev-parse", fix + "^").decode().strip()
    original = git(args.repo, "show", parent + ":" + TARGET)
    reference = git(args.repo, "show", fix + ":" + TARGET)
    upstream = git(args.repo, "show", fix + ":tests/test-wrap.sh").decode() if name == "reuse_pin" else ""
    scripts = check_script(name, upstream, args.make_trace)
    controls = {label: grade(source, scripts, docker, args.image)
                for label, source in (("parent", original), ("upstream", reference))}
    if (not all(v["code"] == 0 for v in controls["upstream"].values()) or
            not all(v["code"] == 1 for v in controls["parent"].values())):
        raise RuntimeError(f"Historical controls did not split: {controls}")
    row = dict(case=name, parent=parent, fix=fix, target=TARGET, controls=controls, attempts=[])
    if args.controls_only:
        return row
    tools = ["files_read", "files_read_range", "files_grep"]
    if args.edit != "output":
        tools.append("files_patch" if args.edit == "patch" else "files_write")
    with trial_directory(args.workspace_root, "light-acr-", name) as folder:
        workspace = folder / "workspace"
        workspace.mkdir()
        row["working_directory"] = str(workspace.resolve())
        with tarfile.open(fileobj=io.BytesIO(git(args.repo, "archive", parent))) as archive:
            archive.extractall(workspace, filter="data")
        path = workspace / TARGET
        before = manifest(workspace, (TARGET,))
        fields = {}
        if getattr(args, "tool_soft_limit", None) is not None:
            fields["tool_soft_limit"] = args.tool_soft_limit
        if args.copy_policy:
            fields.update(sampler="auto", copy_policy=args.copy_policy)
        if args.constrain_tools:
            fields["constrain_auto_tools"] = True
        if args.sampler:
            fields["sampler"] = args.sampler
        if args.evidence != "none":
            mode = "symbols" if args.evidence == "symbols" else "focused"
            fields.update(context_mode=mode, focus_tokens=args.focus_tokens,
                          sources=[dict(name=f"{name}@{parent[:9]}/{TARGET}", text=original.decode())])
        config = agent_config(args.url, args.model, tools, args.max_tokens,
                              tool_proxy=getattr(args, "tool_proxy", "off"), parallel_tool_calls=False, **fields)
        config["agents"][0]["options"]["reasoningEffort"] = args.effort
        (folder / "config.json").write_text(json.dumps(config))
        instruction = {
            "patch": "Apply exact unique text replacements with files_patch.",
            "whole": "Write the complete updated file using files_write in overwrite mode.",
            "output": "Return the complete updated shell script in one code block. The runner will apply it.",
        }[args.edit]
        prompt = f"{question} The file is {TARGET}. {instruction} The runner executes the shell tests."
        if args.feedback:
            prompt += "\nThe runner reproduced this failure:\n" + public_feedback(controls["parent"]["public"])["stdout"][-900:]
        for stage in ("first", "repair"):
            started = time.perf_counter()
            guidance = PATCH_REVIEW[args.patch_review].format(tool_calls=args.max_tool_calls)
            run = run_pmai(args, folder, prompt + guidance, resume=stage == "repair",
                           turns=args.max_turns, tool_calls=args.max_tool_calls)
            reply_applied = None
            if args.edit == "output":
                source = shell_block(run["answer"], args.output_envelope)
                reply_applied = source is not None
                if reply_applied:
                    path.write_text(source)
            current = path.read_bytes() if path.is_file() and not path.is_symlink() else b""
            intact = before == manifest(workspace, (TARGET,))
            tests = grade(current, scripts, docker, args.image)
            passed = run["returncode"] == 0 and intact and reply_applied is not False and current != original and all(
                v["code"] == 0 for v in tests.values())
            diff = difflib.unified_diff(original.decode().splitlines(True), current.decode(errors="replace").splitlines(True))
            row["attempts"].append(dict(stage=stage, **run, tests=tests, passed=passed, intact=intact, reply_applied=reply_applied,
                                        diff="".join(diff), graded_wall_s=round(time.perf_counter() - started, 4)))
            print(name, stage, passed, run["cli_s"], flush=True)
            if tests["public"]["code"] == 0 or not messages(folder / "state"):
                break
            if args.stop_blank_repair and stop_blank_repair(row["attempts"][-1]):
                row["repair_skipped"] = "blank answer and unchanged checkout"
                break
            prompt = "The previous attempt failed the public test. " + instruction
            if reply_applied is False and args.output_envelope == "one-block":
                prompt += " The runner could not extract a single complete shell script. The previous file is still on disk."
            if args.feedback:
                prompt += "\nThe runner got this diagnostic:\n" + json.dumps(public_feedback(tests["public"]))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", type=Path, default=Path.home() / "prg/acr")
    parser.add_argument("--workspace-root", type=Path, help="Reuse the same absolute case path across fresh trials")
    parser.add_argument("--patch-review", choices=PATCH_REVIEW, default="none")
    parser.add_argument("--stop-blank-repair", action="store_true", help="Stop on a blank first answer with no on-disk edit")
    parser.add_argument("--make-trace", action="store_true", help="Show GNU Make's decision on the public changed-pin reproduction")
    parser.add_argument("--edit", choices=("patch", "whole", "output"), default="patch")
    parser.add_argument("--output-envelope", choices=("strict", "one-block"), default="strict",
                        help="In output mode, allow surrounding explanation when set to one-block")
    parser.add_argument("--effort", choices=("minimal", "low", "medium"), default="low")
    parser.add_argument("--constrain-tools", action="store_true")
    parser.add_argument("--tool-proxy", choices=("off", "catalog", "exposed"), default="off")
    parser.add_argument("--sampler", choices=("native", "auto", "in_request"))
    parser.add_argument("--copy-policy", choices=("last", "suffix", "cost"))
    parser.add_argument("--feedback", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tasks", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--evidence", choices=("none", "lexical", "symbols"), default="none")
    parser.add_argument("--focus-tokens", type=int, default=4096)
    parser.add_argument("--controls-only", action="store_true")
    parser.add_argument("--image", default="vllm:r38.3.arm64-sbsa-cu130-24.04-build-essential")
    parser.add_argument("--pmai", default="pmai")
    parser.add_argument("--model", default="inkling-light")
    parser.add_argument("--url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--tool-soft-limit", type=int)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-tool-calls", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    if args.make_trace and ("reuse_pin" not in args.tasks or not args.feedback):
        parser.error("--make-trace requires checkout reuse and public test feedback")
    if args.tool_soft_limit is not None and not 1 <= args.tool_soft_limit <= args.max_tokens:
        parser.error("--tool-soft-limit must be positive and at most --max-tokens")
    if args.max_turns < 1 or args.max_tool_calls < 0:
        parser.error("Use a positive turn limit and a nonnegative tool-call limit")
    if args.edit == "output" and args.patch_review != "none":
        parser.error("Patch readback requires a tool that can edit the file on disk")
    docker = docker_command()
    report = dict(repository="https://github.com/radareorg/acr", edit=args.edit, feedback=args.feedback,
                  evidence=args.evidence, focus_tokens=args.focus_tokens, copy_policy=args.copy_policy, sampler=args.sampler, effort=args.effort, constrain_tools=args.constrain_tools, tokens=args.max_tokens,
                  timeout=args.timeout, max_turns=args.max_turns, max_tool_calls=args.max_tool_calls,
                  fixture_git_date=FIXTURE_GIT_DATE, runs=[])
    if args.tool_soft_limit is not None:
        report["tool_soft_limit"] = args.tool_soft_limit
    if args.make_trace:
        report["make_trace"] = True
    report["tool_proxy"] = args.tool_proxy
    if args.edit == "output":
        report["output_envelope"] = args.output_envelope
    report["patch_review"] = args.patch_review
    report["stop_blank_repair"] = args.stop_blank_repair
    if not args.controls_only:
        report["health"] = benchmark_health(args.url, args.model, args.timeout)
        report["pmai"] = subprocess.check_output([args.pmai, "--version"], text=True).strip()
    for case in args.tasks:
        report["runs"].append(run_case(args, case, docker))
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
