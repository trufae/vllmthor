#!/usr/bin/env python3
"""Run Pocket Mai patch/test/repair on pinned historical sdb bugs."""

import argparse
import difflib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import time

from patch_benchmark import PATCH_REVIEW, messages, run_pmai, stop_blank_repair, trial_directory
from pmai_benchmark import agent_config, benchmark_health


CASES = {
    "terminal_flags": (
        "070d0bd5e3f78a15535a9e0aa602c8ff34a4067e", ("src/main.c",), "cli.sh",
        "Fix the command-line handling of terminal options. Version, help, base64 encode/decode "
        "and stdin JSON formatting should finish with the correct output and success status. "
        "An invalid option or missing required argument should fail. Preserve ordinary database queries.",
    ),
    "recursive_output": (
        "105c54560e8a23b7699112fad5bc7416aa20fbe1", ("src/tool.c",), "recursive.sh",
        "Fix recursive C output filenames. Given a name.sdb.txt source, sdb -r -r must generate "
        "name.sdb and compilable name.c both alongside the input and when SDB_OUTPUT_DIR is set.",
    ),
    "generated_escapes": (
        "340cd2be0d1e973a9ca469bba29f4ff44ee50347", ("src/tool.c", "src/main.c"), "recursive.sh",
        "Fix truncated keys and values in generated C database lookups. Both recursive C generation and "
        "the CLI C exporter must preserve quotes, backslashes and escaped whitespace through compilation.",
    ),
}
TOOLS = ["files_read", "files_read_range", "files_grep", "files_patch"]


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


def command(argv, cwd, *, stdin="", timeout=45):
    env = {"PATH": os.defpath, "HOME": str(cwd), "LC_ALL": "C"}
    try:
        p = subprocess.run(argv, cwd=cwd, input=stdin, capture_output=True,
                           text=True, errors="replace", timeout=timeout, env=env)
        return dict(code=p.returncode, stdout=p.stdout[-1200:], stderr=p.stderr[-1200:])
    except subprocess.TimeoutExpired:
        return dict(code=124, stdout="", stderr=f"Timed out after {timeout} seconds")


def diagnostic(case, tree):
    binary = str(tree / "src/sdb")
    if case == "terminal_flags":
        r = command([binary, "-v"], tree)
        header = (tree / "include/sdb/version.h").read_text()
        expected = "sdb " + header.split('"')[1] + "\n"
        return dict(passed=r["code"] == 0 and r["stdout"] == expected, command="sdb -v",
                    expected={"code": 0, "stdout": expected}, actual=r)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        if case == "generated_escapes":
            expected = 'light"blue'
            (path / "palette.sdb.txt").write_text("foo=" + expected + "\n")
            generate = command([binary, "-r", "-r", "."], path)
            (path / "probe.c").write_text('#include <stdio.h>\nconst char *gperf_palette_get(const char *);\n'
                                          'int main(void) { const char *v = gperf_palette_get("foo"); '
                                          'if (!v) return 1; puts(v); return 0; }\n')
            build = command(["cc", "palette.c", "probe.c", "-o", "lookup"], path)
            actual = command(["./lookup"], path) if build["code"] == 0 else build
            return dict(passed=generate["code"] == 0 and actual["code"] == 0 and actual["stdout"] == expected + "\n",
                        command="generate palette.c from foo=light\"blue, compile and query foo",
                        expected=expected, actual=actual)
        (path / "palette.sdb.txt").write_text("key=green\n")
        r = command([binary, "-r", "-r", "."], path)
        files = sorted(p.name for p in path.iterdir())
        expected = ["palette.c", "palette.sdb", "palette.sdb.txt"]
        return dict(passed=r["code"] == 0 and files == expected, command="sdb -r -r .",
                    expected_files=expected, actual_files=files, actual=r)


def grade(tree, case, upstream_script):
    start = time.perf_counter()
    build = command(["make", "-j4"], tree, timeout=90)
    if build["code"]:
        return dict(diagnostic={"passed": False, "build_error": build}, heldout=False,
                    checks={}, visible_s=round(time.perf_counter() - start, 4))
    public = diagnostic(case, tree)
    visible_s = time.perf_counter() - start
    # Execute the historical regression script from the fixing revision outside the agent workspace.
    checks = {"upstream_regression": command(["sh", "-s"], tree / "test", stdin=upstream_script),
              "existing_delkey": command(["sh", "delkey.sh"], tree / "test")}
    return dict(diagnostic=public, heldout=all(r["code"] == 0 for r in checks.values()),
                checks=checks, visible_s=round(visible_s, 4))


def manifest(root, exclude):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).digest()
            for p in root.rglob("*") if p.is_file() and str(p.relative_to(root)) not in exclude}


def run_case(args, name, config):
    fix, targets, test, task = CASES[name]
    target = " and ".join(targets)
    file_label = "files" if len(targets) > 1 else "file"
    base = git(args.repo, "rev-parse", fix + "^").decode().strip()
    upstream_script = git(args.repo, "show", f"{fix}:test/{test}").decode()
    with trial_directory(args.workspace_root, "light-sdb-", name) as folder:
        workspace, build_tree = folder / "workspace", folder / "build"
        workspace.mkdir()
        with tarfile.open(fileobj=io.BytesIO(git(args.repo, "archive", base))) as archive:
            archive.extractall(workspace, filter="data")
        shutil.copytree(workspace, build_tree, symlinks=True)
        old = {f: (workspace / f).read_bytes() for f in targets}
        original = grade(build_tree, name, upstream_script)
        for f in targets:
            (build_tree / f).write_bytes(git(args.repo, "show", f"{fix}:{f}"))
        reference = grade(build_tree, name, upstream_script)
        controls = original["checks"]
        if (not controls or controls["existing_delkey"]["code"] != 0 or controls["upstream_regression"]["code"] == 0
                or original["diagnostic"]["passed"] or not reference["diagnostic"]["passed"] or not reference["heldout"]):
            raise RuntimeError(f"{name}: original/fixed checkout controls failed: {original}, {reference}")
        (folder / "config.json").write_text(json.dumps(config))
        before = manifest(workspace, targets)
        prompt = task + f" Edit {target} on disk. The external runner will build sdb and test it."
        row = dict(task=name, parent=base, fix=fix, target=target, upstream_test="test/" + test,
                   working_directory=str(workspace.resolve()),
                   upfront_diagnostic_s=original["visible_s"] if args.diagnose_first else 0,
                   controls={"parent": original, "upstream": reference}, attempts=[])
        if args.diagnose_first:
            prompt += (" The runner already reproduced the failure. Use files_grep and files_read_range "
                       f"in the named {file_label}, then apply a small files_patch as soon as you locate the cause. "
                       "The runner executes the build "
                       "and CLI checks for you.\nReproduction on the unmodified checkout:\n"
                       + json.dumps(original["diagnostic"]))
        for stage in ("first", "repair"):
            start = time.perf_counter()
            tool_calls = 6
            guidance = PATCH_REVIEW[args.patch_review].format(tool_calls=tool_calls)
            run = run_pmai(args, folder, prompt + guidance, resume=stage == "repair", turns=7, tool_calls=tool_calls)
            current = {f: (workspace / f).read_bytes() if (workspace / f).is_file() else b"" for f in targets}
            intact = before == manifest(workspace, targets)
            # Build the baseline with only the authorized edits. No future source or grader is visible to pmai.
            for f in targets:
                (build_tree / f).write_bytes(current[f])
            pregrade_s = time.perf_counter() - start
            result = grade(build_tree, name, upstream_script)
            graded_wall_s = time.perf_counter() - start
            diff = []
            for f in targets:
                diff.extend(difflib.unified_diff(old[f].decode().splitlines(True), current[f].decode().splitlines(True),
                                                 fromfile="a/" + f, tofile="b/" + f))
            passed = bool(run["returncode"] == 0 and current != old and intact and
                          result["diagnostic"]["passed"] and result["heldout"])
            row["attempts"].append(dict(stage=stage, **run, **result, passed=passed, scope_intact=intact,
                                        diff="".join(diff), wall_s=round(pregrade_s + result["visible_s"], 4),
                                        graded_wall_s=round(graded_wall_s, 4)))
            print(name, stage, "passed", passed, "diagnostic", result["diagnostic"]["passed"], flush=True)
            if result["diagnostic"]["passed"] or not messages(folder / "state"):
                break
            if args.stop_blank_repair and stop_blank_repair(row["attempts"][-1]):
                row["repair_skipped"] = "blank answer and unchanged checkout"
                break
            prompt = (f"The diagnostic failed. Apply one repair to the {file_label} using this build/test output. "
                      "Keep the original requested behavior.\n" + json.dumps(result["diagnostic"]))
        return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repo", required=True, type=Path, help="Local clone of radareorg/sdb containing the selected fixes")
    p.add_argument("--workspace-root", type=Path, help="Reuse the same absolute case path across fresh trials")
    p.add_argument("--patch-review", choices=PATCH_REVIEW, default="none")
    p.add_argument("--stop-blank-repair", action="store_true", help="Stop on a blank first answer with no on-disk edit")
    p.add_argument("--diagnose-first", action="store_true",
                   help="Give the initial diagnostic and name the available navigation and patch tools")
    p.add_argument("--tasks", nargs="+", choices=CASES, default=["terminal_flags", "recursive_output"])
    p.add_argument("--url", default="http://127.0.0.1:8001/v1")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--pmai", default="pmai")
    p.add_argument("--effort", choices=("minimal", "low", "medium"), default="low")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--timeout", type=int, default=180)
    args = p.parse_args()
    config = agent_config(args.url, args.model, TOOLS, args.max_tokens, parallel_tool_calls=False)
    config["agents"][0]["options"]["reasoningEffort"] = args.effort

    def get_health():
        # A timed-out CLI can leave its final decode running on the serial server.
        return benchmark_health(args.url, args.model, args.timeout)

    health = get_health()
    result = dict(repository="https://github.com/radareorg/sdb", diagnose_first=args.diagnose_first,
                  client=subprocess.check_output([args.pmai, "--version"], text=True).strip(),
                  health=health, max_tokens=args.max_tokens, effort=args.effort, timeout=args.timeout, turns=7, tool_calls=6, runs=[])
    result["patch_review"] = args.patch_review
    result["stop_blank_repair"] = args.stop_blank_repair
    for name in args.tasks:
        run = run_case(args, name, config)
        result["runs"].append(run)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        counters = [key for key in ("draft_counters", "draft_audit") if key in health]
        if counters:
            after = get_health()
            for key in counters:
                run[key + "_before"] = health[key]
                run[key + "_after"] = after[key]
            if "target_graph_ms" in after:
                result["target_graph_ms"] = after["target_graph_ms"]
            health = after
            args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
