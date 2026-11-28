"""Check whether a test-passing Pocket Mai CLI edit returns control to an sdb library caller."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

from pmai_repo_benchmark import CASES, command, git


PROBE = """#include <stdio.h>
#include <sdb/sdb.h>
int main(int argc, const char **argv) {
    int status = sdb_main(argc, argv);
    fprintf(stderr, "library caller resumed with status %d\\n", status);
    return status;
}
"""
OPTIONS = {"version": (["-v"], ""), "help": (["-h"], ""), "encode": (["-e"], "hello"),
           "decode": (["-d"], "aGVsbG8="), "pretty_json": (["-j"], '{"a":1}'),
           "unknown": (["-z"], ""), "missing_grep": (["-g"], ""), "missing_count": (["-c"], ""),
           "missing_diff": (["-D"], ""), "ordinary_query": (["-", "key=value", "key"], "")}


def measure(tree, options):
    build = command(["make", "-j2"], tree, timeout=90)
    if build["code"]:
        raise RuntimeError(build["stderr"])
    subprocess.run(["cc", "-Iinclude", "caller.c", "src/libsdb.a", "-o", "caller"], cwd=tree, check=True)
    checks = {}
    for name, (args, stdin) in options.items():
        result = command([str(tree / "caller"), *args], tree, stdin=stdin)
        marker = f"library caller resumed with status {result['code']}"
        checks[name] = dict(**result, returned=marker in result["stderr"].splitlines())
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reports", nargs="+", type=Path)
    p.add_argument("--repo", type=Path, default=Path.home() / "prg/sdb")
    p.add_argument("--check-missing-output", action="store_true",
                   help="Also check the status of -o without a filename, a claim in the trained target's reply")
    args = p.parse_args()
    options = dict(OPTIONS)
    if args.check_missing_output:
        options["missing_output"] = (["-o"], "")
    fix = CASES["terminal_flags"][0]
    parent = git(args.repo, "rev-parse", fix + "^").decode().strip()
    variants = {}
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp)
        with tarfile.open(fileobj=io.BytesIO(git(args.repo, "archive", parent))) as archive:
            archive.extractall(tree, filter="data")
        (tree / "caller.c").write_text(PROBE)
        source = tree / "src/main.c"
        old = source.read_bytes()
        for label, content in (("parent", old), ("upstream", git(args.repo, "show", fix + ":src/main.c"))):
            source.write_bytes(content)
            variants[label] = dict(checks=measure(tree, options))
        for path in args.reports:
            row, = [r for r in json.loads(path.read_text())["runs"] if r["task"] == "terminal_flags"]
            if (row["parent"], row["fix"]) != (parent, fix):
                raise ValueError(f"Wrong terminal-flags fixture in {path}")
            for a in row["attempts"]:
                if not a["passed"]:
                    continue
                key = hashlib.sha256(a["diff"].encode()).hexdigest()
                if key not in variants:
                    source.write_bytes(old)
                    subprocess.run(["git", "apply", "-"], input=a["diff"], text=True, cwd=tree, check=True)
                    variants[key] = dict(checks=measure(tree, options), observed=[])
                variants[key]["observed"].append(dict(report=path.name, stage=a["stage"]))
    preserved = [k for k in options if all(variants[label]["checks"][k]["returned"] for label in ("parent", "upstream"))]
    if "version" not in preserved or variants["upstream"]["checks"]["version"]["code"] != 0:
        raise ValueError("Version control fixture failed")
    for variant in variants.values():
        variant["lost_returns"] = [k for k in preserved if not variant["checks"][k]["returned"]]
    args.output.write_text(json.dumps(dict(parent=parent, upstream=fix, caller=PROBE, options=options,
                                          preserved_by_both_controls=preserved, variants=variants), indent=2) + "\n")


if __name__ == "__main__":
    main()
