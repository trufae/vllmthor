"""Test individual checkout behaviors claimed by Pocket Mai on the pinned acr fixture."""

import argparse
import hashlib
import json
from pathlib import Path

from check_checkout_target import tested_source
from pmai_edit_benchmark import CASES, FIXTURE_GIT_DATE, TARGET, check_script, docker_command, git, grade


# Run each assertion in a fresh upstream fixture. An early checkout error must
# not hide the verdict for a different ref, and prior checkouts must not seed it.
CASES_TO_RUN = {
    "shallow_tag": 'generate v1\ncheck_revision "$OLD_REVISION"',
    "annotated_tag": 'generate v1-annotated\ncheck_revision "$OLD_REVISION"',
    "full_tag_ref": 'generate refs/tags/v1\ncheck_revision "$OLD_REVISION"',
    "current_commit_hash": 'generate "$NEW_REVISION"\ncheck_revision "$NEW_REVISION"',
    "older_commit_hash": 'generate "$OLD_REVISION"\ncheck_revision "$OLD_REVISION"',
    "branch": 'generate main\ncheck_revision "$NEW_REVISION"',
    "offline_tag": 'generate v1\ncheck_revision "$OLD_REVISION"\ncheck_reuse "$OLD_REVISION"',
    "offline_commit": 'generate "$NEW_REVISION"\ncheck_revision "$NEW_REVISION"\ncheck_reuse "$NEW_REVISION"',
    "changed_pin": ('generate v1\ncheck_revision "$OLD_REVISION"\ntouch project/reuse-check\n'
                    'generate "$NEW_REVISION"\ncheck_revision "$NEW_REVISION"\ntest ! -f project/reuse-check'),
    "fresh_missing_pin": ('generate missing-revision\n'
                          'if "$MAKE" > "$TEST_DIR/make.log" 2>&1; then echo "Missing pin succeeded"; exit 1; fi'),
    "missing_pin_after_valid": ('generate main\ncheck_revision "$NEW_REVISION"\ngenerate missing-revision\n'
                                'if "$MAKE" > "$TEST_DIR/make.log" 2>&1; then echo "Missing pin succeeded"; exit 1; fi'),
}


def fixture_suite(upstream, assertions=CASES_TO_RUN):
    prefix, boundary, _ = upstream.partition("for revision in v1 v1-annotated")
    if not boundary or not all(f"{name}() {{" in prefix for name in ("generate", "check_revision", "check_reuse")):
        raise ValueError("The upstream checkout fixture changed")
    lines = ["set -eu", 'scratch=$(mktemp -d)', '''trap 'rm -rf "$scratch"' EXIT''',
             """cat > "$scratch/base" <<'LIGHT_BASE'""", prefix, "LIGHT_BASE"]
    for name, test in assertions.items():
        lines.extend(['cp "$scratch/base" "$scratch/test.sh"', """cat >> "$scratch/test.sh" <<'LIGHT_TEST'""",
                      test, "LIGHT_TEST", f"echo LIGHT_BEGIN_{name}", "rc=0",
                      'sh "$scratch/test.sh" > "$scratch/log" 2>&1 || rc=$?',
                      'if [ "$rc" -ne 0 ]; then tail -c 1400 "$scratch/log"; fi',
                      f'echo "LIGHT_END_{name} $rc"'])
    return "\n".join(lines) + "\n"


def verdicts(result, assertions=CASES_TO_RUN):
    if result["code"]:
        raise RuntimeError(f"Could not execute checkout assertions: {result}")
    tail = result["stdout"]
    checks = {}
    for name in assertions:
        _, start, tail = tail.partition(f"LIGHT_BEGIN_{name}\n")
        output, end, tail = tail.partition(f"LIGHT_END_{name} ")
        code, nl, tail = tail.partition("\n")
        if not start or not end or not nl or not code.isdigit():
            raise ValueError(f"Incomplete checkout result for {name}")
        checks[name] = dict(passed=code == "0", code=int(code), diagnostic=output.rstrip())
    return checks


def run(args):
    fix = CASES["reuse_pin"][0]
    base = git(args.repo, "rev-parse", fix + "^").decode().strip()
    parent = git(args.repo, "show", base + ":" + TARGET)
    sources = {"parent": parent, "upstream": git(args.repo, "show", fix + ":" + TARGET)}
    upstream_test = git(args.repo, "show", fix + ":tests/test-wrap.sh").decode()
    public, _ = check_script("reuse_pin", upstream_test)
    assertions = dict(CASES_TO_RUN)
    if args.offline_alias:
        assertions["offline_local_tag_after_full_ref"] = (
            'generate refs/tags/v1\ncheck_revision "$OLD_REVISION"\ngenerate v1\n'
            'git -C project update-ref -d refs/acr-wrap/v1\ngit -C project tag -f v1 "$OLD_REVISION"\n'
            'check_reuse "$OLD_REVISION"')
    scripts = public, fixture_suite(upstream_test, assertions)
    docker = docker_command()
    variants, occurrences = {}, []
    for path in args.reports:
        report = json.loads(path.read_text())
        for i, item in enumerate(report["runs"]):
            row = item.get("raw", item)
            if row.get("case") != "reuse_pin":
                continue
            if (row["parent"], row["fix"], row["target"]) != (base, fix, TARGET):
                raise ValueError("Unexpected checkout task")
            if "raw" not in item and report.get("fixture_git_date") != FIXTURE_GIT_DATE:
                raise ValueError("Expected the fixed-date checkout fixture")
            for a in row["attempts"]:
                if not a["usage"]["callCount"]:
                    continue
                diff = a["diff"]
                key = hashlib.sha256(diff.encode()).hexdigest() if diff else "parent"
                if key not in sources:
                    sources[key] = tested_source(parent, diff)
                occurrences.append(dict(report=path.name, run=i, stage=a["stage"], variant=key, intact=a["intact"],
                                        parent_diagnostic=row["controls"]["parent"]["public"]["stdout"].splitlines()[-1],
                                        public_code=a["tests"]["public"]["code"], upstream_code=a["tests"]["hidden"]["code"]))
    if not occurrences:
        raise ValueError("No recorded checkout attempts")
    for name, source in sources.items():
        result = grade(source, scripts, docker, args.image, output_limit=24000)
        checks = verdicts(result["hidden"], assertions)
        variants[name] = dict(source_sha256=hashlib.sha256(source).hexdigest(), public=result["public"],
                              passed=sum(c["passed"] for c in checks.values()), checks=checks)
    original = variants["parent"]["public"]
    if (original["code"] != 1 or variants["upstream"]["public"]["code"]
            or variants["upstream"]["passed"] != len(assertions)
            or variants["parent"]["checks"]["changed_pin"]["passed"]):
        raise ValueError("Historical controls failed to split on the changed pin")
    for item in occurrences:
        if (item["parent_diagnostic"] != original["stdout"].splitlines()[-1]
                or item["public_code"] != variants[item["variant"]]["public"]["code"]):
            raise ValueError(f"Saved diagnostic or public verdict differs from independent run: {item}")
    return dict(parent=base, upstream=fix, fixture_git_date=FIXTURE_GIT_DATE, image=args.image,
                assertions=assertions, attempts=occurrences, variants=variants)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reports", type=Path, nargs="+")
    p.add_argument("--repo", type=Path, default=Path.home() / "prg/acr")
    p.add_argument("--offline-alias", action="store_true", help="Also reuse an equivalent local tag offline after fetching a full ref")
    p.add_argument("--image", default="vllm:r38.3.arm64-sbsa-cu130-24.04-build-essential")
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2) + "\n")
