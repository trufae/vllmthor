"""Grade a build-system review through Pocket Mai across two real sdb revisions."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request

from long_benchmark import decode, encode
from patch_benchmark import ledger, run_pmai, trial_directory
from pmai_benchmark import agent_config
from pmai_claim_benchmark import grade, REPOS

PARENT = "1a6fe8e5a7973b5c3492c7751bea27a3ff185a33"
CHANGE = "0245bf42cffb8229bd1ef1a2814b26138c53dcd0"
PATHS = ("meson.build", "test/bench/meson.build")
QUESTION = ("Review the current sdb Meson build. With default_library=static, give the name of the "
            "Meson function constructing libsdb, the expression assigned to link_with in test/bench/meson.build, "
            "and the number of named C benchmarks in that file. Use the newest revision for each path. "
            "Return only one JSON object with keys constructor, bench_link, bench_count.")
EXPECTED = {PARENT: dict(constructor="both_libraries", bench_link="libsdb.get_static_lib()", bench_count=6),
            CHANGE: dict(constructor="static_library", bench_link="libsdb_static_link", bench_count=6)}


def documents(repo, revision):
    return {p: subprocess.check_output(["git", "-C", repo, "show", f"{revision}:{p}"], text=True) for p in PATHS}


def revision_text(revision, files):
    return "".join(f"\n### sdb/{p} at revision {revision}\n{text}" for p, text in files.items())


def distractors(tokenizer, root, count):
    parts = []
    left = count
    # Use a disjoint source tree. No copies of either version of the graded build files.
    revision = REPOS["radare2"][0]
    archive = subprocess.check_output(["git", "-C", root / "radare2", "archive", revision, "libr/util"])
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            if not member.isfile() or Path(member.name).suffix not in (".c", ".h"):
                continue
            source = tar.extractfile(member).read().decode(errors="replace")
            body = "\n### radare2/" + member.name + "\n" + source
            tokens = encode(tokenizer, body)
            if len(tokens) >= left:
                parts.append(decode(tokenizer, tokens[:left]))
                return "".join(parts)
            parts.append(body)
            left -= len(tokens)
    raise ValueError(f"Pinned distractor tree was {left} tokens short")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repo-root", type=Path, default=Path.home() / "prg")
    p.add_argument("--container", default="inkling-light")
    p.add_argument("--workspace-root", type=Path, help="Use the same per-size path across layouts and cache modes")
    p.add_argument("--pmai", default="pmai")
    p.add_argument("--url", default="http://127.0.0.1:8001/v1")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--output-tokens", type=int, default=384, help="Maximum output tokens per provider request")
    p.add_argument("--source-tokens", nargs="+", type=int, default=[7168, 126976, 256000])
    p.add_argument("--layout", choices=("rebuild", "append", "focused"), required=True)
    args = p.parse_args()
    if args.output_tokens < 1:
        p.error("--output-tokens must be positive")
    with urllib.request.urlopen(args.url.removesuffix("/v1") + "/health") as resp:
        health = json.load(resp)
    repo = args.repo_root / "sdb"
    changed = subprocess.check_output(["git", "-C", repo, "diff", "--name-only", PARENT, CHANGE], text=True)
    if set(changed.splitlines()) != set(PATHS):
        raise ValueError("Fixture must explicitly carry every changed file")
    snapshots = {rev: documents(repo, rev) for rev in (PARENT, CHANGE)}
    result = dict(health=health, pmai=subprocess.check_output([args.pmai, "--version"], text=True).strip(),
                  layout=args.layout, output_tokens_per_request=args.output_tokens,
                  revisions=[PARENT, CHANGE], radare2=REPOS["radare2"][0], runs=[])
    tokenizer = subprocess.Popen(["docker", "exec", "-i", "-e", "CUDA_VISIBLE_DEVICES=", args.container,
                                 "python3", "/work/light/experiments/corpus_tokenizer.py", health["revision"]],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        for size in args.source_tokens:
            prefix = {rev: revision_text(rev, files) for rev, files in snapshots.items()}
            remaining = size - len(encode(tokenizer, prefix[PARENT]))
            if remaining < 0:
                p.error("--source-tokens must leave room for the graded files")
            filler = distractors(tokenizer, args.repo_root, remaining)
            parent = prefix[PARENT] + filler
            updated = parent + "\nUpdated files replace the copies above.\n" + prefix[CHANGE] if args.layout == "append" else prefix[CHANGE] + filler
            with trial_directory(args.workspace_root, "light-snapshot-", str(size)) as folder:
                work = folder / "workspace"
                work.mkdir()
                for stage, revision, source in (("cold", PARENT, parent), ("warm", PARENT, parent),
                                                ("edited", CHANGE, updated), ("edited-warm", CHANGE, updated)):
                    for path, body in snapshots[revision].items():
                        local = work / path
                        local.parent.mkdir(exist_ok=True, parents=True)
                        local.write_text(body)
                    # Same workspace path, a new conversation and an empty CLI ledger each time.
                    for name in ("home", "state"):
                        if (folder / name).is_dir():
                            shutil.rmtree(folder / name)
                    fields = dict(context_mode="focused" if args.layout == "focused" else "native",
                                  sources=[dict(name="repository", text=source)])
                    if args.layout == "focused":
                        fields["focus_tokens"] = 4096
                    config = agent_config(args.url, args.model, ["files_read_range"], args.output_tokens,
                                          parallel_tool_calls=False, **fields)
                    (folder / "config.json").write_text(json.dumps(config))
                    run = run_pmai(args, folder, QUESTION, turns=3, tool_calls=2)
                    stats = ledger(folder / "home", args.model)
                    finding = grade(run["answer"], EXPECTED[revision])
                    finding["passed"] &= run["returncode"] == 0
                    wrong = finding["wrong"]
                    stale = [k for k in wrong if revision == CHANGE and EXPECTED[PARENT][k] != EXPECTED[CHANGE][k]
                             and wrong[k]["observed"] == EXPECTED[PARENT][k]]
                    result["runs"].append(dict(size=size, stage=stage, revision=revision, working_directory=str(work.resolve()), source_sha256=hashlib.sha256(
                        source.encode()).hexdigest(), source_tokens=len(encode(tokenizer, source)),
                        grade=finding, stale=stale, last_request=stats.get("lastRequest"), **run))
                    args.output.write_text(json.dumps(result, indent=2) + "\n")
                    print(size, stage, finding["passed"], "stale", stale, "seconds", run["cli_s"], flush=True)
    finally:
        tokenizer.stdin.close()
        tokenizer.stdout.close()
        tokenizer.wait()


if __name__ == "__main__":
    main()
