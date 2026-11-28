"""Isolate Make target dispatch on the pinned acr checkout-reuse task and real Pocket Mai patches."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from pmai_edit_benchmark import CASES, FIXTURE_GIT_DATE, TARGET, check_script, docker_command, git, grade


def tested_source(parent, diff):
    if not diff:
        return parent
    with tempfile.TemporaryDirectory() as directory:
        src = Path(directory) / "acr-wrap"
        src.write_bytes(parent)
        subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", str(src)], input=diff.encode(),
                       cwd=directory, check=True, capture_output=True)
        return src.read_bytes()


def check(args):
    fix = CASES["reuse_pin"][0]
    base = git(args.repo, "rev-parse", fix + "^").decode().strip()
    parent = git(args.repo, "show", base + ":" + TARGET)
    upstream = git(args.repo, "show", fix + ":" + TARGET)
    public, hidden = check_script("reuse_pin", git(args.repo, "show", fix + ":tests/test-wrap.sh").decode())
    change = 'generate "$NEW_REVISION"\n'
    generate = 'sh "$ACR_WRAP" project.wrap > Makefile'
    assert public.count(change) == 1 and hidden.count(generate) == 1
    marker = "LIGHT_CHANGED_PIN_RECIPE_ENTERED"
    instrument = '''
awk '/^project:([[:space:]]|$)/ {found++; print; print "\\t@echo LIGHT_CHANGED_PIN_RECIPE_ENTERED >&2"; next}
     {print} END {if (found != 1) exit 2}' Makefile > Makefile.traced
mv Makefile.traced Makefile
'''
    reached = "LIGHT_CHANGED_PIN_GENERATED"
    public = public.replace(change, change + f'echo {reached} >&2\n' + instrument)
    extra = "printf '\\n.PHONY: project\\n' >> Makefile"
    forced = (public.replace(change, change + extra + "\n"), hidden.replace(generate, generate + "\n\t" + extra))
    sources = {"parent": parent, "upstream": upstream}
    occurrences = []
    observed = {}
    for path in args.reports:
        report = json.loads(path.read_text())
        if report.get("fixture_git_date") != FIXTURE_GIT_DATE:
            continue
        for row in report["runs"]:
            if row["case"] != "reuse_pin":
                continue
            if (row["parent"], row["fix"], row["target"]) != (base, fix, TARGET):
                raise ValueError("Checkout-reuse report uses a different task")
            for attempt in row["attempts"]:
                if not attempt.get("intact") or not attempt["usage"]["callCount"]:
                    continue
                patch = attempt["diff"]
                key = hashlib.sha256(patch.encode()).hexdigest() if patch else "parent"
                if key not in sources:
                    sources[key] = tested_source(parent, patch)
                observed.setdefault(key, set()).add(tuple(attempt["tests"][k]["code"] for k in ("public", "hidden")))
                occurrences.append(dict(report=path.name, stage=attempt["stage"], variant=key))
    interventions = {}
    if args.restore_pin_fetch:
        replacements = [(b'git fetch ${GIT_FLAGS}origin"', b'git fetch ${GIT_FLAGS}origin ${WRAP_revision}"'),
                        (b'git checkout ${WRAP_revision}"', b'git checkout FETCH_HEAD"')]
        for key in observed:
            source = sources[key]
            if all(source.count(old) == 1 for old, _ in replacements):
                for old, new in replacements:
                    source = source.replace(old, new)
                restored = key + "-restored-fetch"
                sources[restored] = source
                interventions[restored] = dict(submitted=key, replacements=[[old.decode(), new.decode()]
                                                                            for old, new in replacements])
        if not interventions:
            raise ValueError("No submitted patch replaced the pinned fetch and checkout commands")
    docker = docker_command()
    cases = {}
    for name, source in sources.items():
        result = {}
        for mode, scripts in (("as_generated", (public, hidden)), ("directory_phony", forced)):
            tests = grade(source, scripts, docker, args.image)
            result[mode] = dict(changed_pin_generated=reached in tests["public"]["stderr"],
                                recipe_entered=marker in tests["public"]["stderr"], tests=tests)
        status = tuple(result["as_generated"]["tests"][k]["code"] for k in ("public", "hidden"))
        if ((name == "upstream" and status != (0, 0)) or (name == "parent" and 0 in status)
                or (name in observed and observed[name] != {status})):
            raise ValueError(f"Instrumented fixture disagrees with independent grade for {name}: {status}")
        result["source_sha256"] = hashlib.sha256(source).hexdigest()
        cases[name] = result
    return dict(parent=base, fix=fix, git_date=FIXTURE_GIT_DATE, image=args.image, target=TARGET,
                changed_pin_probe=instrument.strip(), intervention=extra, fetch_interventions=interventions,
                variants=cases, attempts=occurrences)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reports", nargs="+", type=Path)
    p.add_argument("--restore-pin-fetch", action="store_true",
                   help="Also test restoring the parent pinned fetch and checkout in matching agent patches")
    p.add_argument("--repo", type=Path, default=Path.home() / "prg/acr")
    p.add_argument("--image", default="vllm:r38.3.arm64-sbsa-cu130-24.04-build-essential")
    args = p.parse_args()
    args.output.write_text(json.dumps(check(args), indent=2) + "\n")
