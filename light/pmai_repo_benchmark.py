#!/usr/bin/env python3
"""Run Pocket Mai patch/test/repair on two pinned historical sdb bugs."""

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
import urllib.request

from patch_benchmark import messages, run_pmai
from pmai_benchmark import agent_config


CASES = {
    "terminal_flags": (
        "070d0bd5e3f78a15535a9e0aa602c8ff34a4067e", "src/main.c", "cli.sh",
        "Fix the command-line handling of terminal options. Version, help, base64 encode/decode "
        "and stdin JSON formatting should finish with the correct output and success status. "
        "An invalid option or missing required argument should fail. Preserve ordinary database queries.",
    ),
    "recursive_output": (
        "105c54560e8a23b7699112fad5bc7416aa20fbe1", "src/tool.c", "recursive.sh",
        "Fix recursive C output filenames. Given a name.sdb.txt source, sdb -r -r must generate "
        "name.sdb and compilable name.c both alongside the input and when SDB_OUTPUT_DIR is set.",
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
            for p in root.rglob("*") if p.is_file() and p.relative_to(root) != Path(exclude)}


def run_case(args, name, config):
    fix, target, test, task = CASES[name]
    base = git(args.repo, "rev-parse", fix + "^").decode().strip()
    upstream_script = git(args.repo, "show", f"{fix}:test/{test}").decode()
    with tempfile.TemporaryDirectory(prefix="light-sdb-") as tmp:
        folder = Path(tmp)
        workspace, build_tree = folder / "workspace", folder / "build"
        workspace.mkdir()
        with tarfile.open(fileobj=io.BytesIO(git(args.repo, "archive", base))) as archive:
            archive.extractall(workspace, filter="data")
        shutil.copytree(workspace, build_tree, symlinks=True)
        old = (workspace / target).read_bytes()
        original = grade(build_tree, name, upstream_script)
        (build_tree / target).write_bytes(git(args.repo, "show", f"{fix}:{target}"))
        reference = grade(build_tree, name, upstream_script)
        controls = original["checks"]
        if (not controls or controls["existing_delkey"]["code"] != 0 or controls["upstream_regression"]["code"] == 0
                or original["diagnostic"]["passed"] or not reference["diagnostic"]["passed"] or not reference["heldout"]):
            raise RuntimeError(f"{name}: original/fixed checkout controls failed: {original}, {reference}")
        (folder / "config.json").write_text(json.dumps(config))
        before = manifest(workspace, target)
        prompt = task + f" Edit {target} on disk. The external runner will build sdb and test it."
        row = dict(task=name, parent=base, fix=fix, target=target, upstream_test="test/" + test,
                   upfront_diagnostic_s=original["visible_s"] if args.diagnose_first else 0,
                   controls={"parent": original, "upstream": reference}, attempts=[])
        if args.diagnose_first:
            prompt += (" The runner already reproduced the failure. Use files_grep and files_read_range "
                       "in the named file, then apply a small files_patch as soon as you locate the cause. "
                       "The runner executes the build "
                       "and CLI checks for you.\nReproduction on the unmodified checkout:\n"
                       + json.dumps(original["diagnostic"]))
        for stage in ("first", "repair"):
            start = time.perf_counter()
            run = run_pmai(args, folder, prompt, resume=stage == "repair", turns=7, tool_calls=6)
            current = (workspace / target).read_bytes() if (workspace / target).is_file() else b""
            intact = before == manifest(workspace, target)
            # Build a clean baseline plus only the candidate file. No future source or grader is visible to pmai.
            (build_tree / target).write_bytes(current)
            pregrade_s = time.perf_counter() - start
            result = grade(build_tree, name, upstream_script)
            diff = difflib.unified_diff(old.decode().splitlines(True), current.decode().splitlines(True),
                                        fromfile="a/" + target, tofile="b/" + target)
            passed = bool(run["returncode"] == 0 and current != old and intact and
                          result["diagnostic"]["passed"] and result["heldout"])
            row["attempts"].append(dict(stage=stage, **run, **result, passed=passed, scope_intact=intact,
                                        diff="".join(diff), wall_s=round(pregrade_s + result["visible_s"], 4)))
            print(name, stage, "passed", passed, "diagnostic", result["diagnostic"]["passed"], flush=True)
            if result["diagnostic"]["passed"] or not messages(folder / "state"):
                break
            prompt = ("The diagnostic failed. Apply one repair to the file using this build/test output. "
                      "Keep the original requested behavior.\n" + json.dumps(result["diagnostic"]))
        return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repo", required=True, type=Path, help="Local clone of radareorg/sdb containing both fixes")
    p.add_argument("--diagnose-first", action="store_true",
                   help="Give the initial diagnostic and name the available navigation and patch tools")
    p.add_argument("--tasks", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--url", default="http://127.0.0.1:8001/v1")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--pmai", default="pmai")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--timeout", type=int, default=180)
    args = p.parse_args()
    config = agent_config(args.url, args.model, TOOLS, args.max_tokens, parallel_tool_calls=False)

    def get_health():
        with urllib.request.urlopen(args.url.removesuffix("/v1") + "/health", timeout=5) as response:
            return json.load(response)

    health = get_health()
    result = dict(repository="https://github.com/radareorg/sdb", diagnose_first=args.diagnose_first,
                  client=subprocess.check_output([args.pmai, "--version"], text=True).strip(),
                  health=health, max_tokens=args.max_tokens, timeout=args.timeout, turns=7, tool_calls=6, runs=[])
    for name in args.tasks:
        run = run_case(args, name, config)
        counters = [key for key in ("draft_counters", "draft_audit") if key in health]
        if counters:
            after = get_health()
            for key in counters:
                run[key + "_before"] = health[key]
                run[key + "_after"] = after[key]
            if "target_graph_ms" in after:
                result["target_graph_ms"] = after["target_graph_ms"]
            health = after
        result["runs"].append(run)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
