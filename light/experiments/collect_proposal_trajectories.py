"""Collect teacher-verified proposal rankings from real Pocket Mai coding conversations."""

import argparse
import gzip
import json
from pathlib import Path
import subprocess
import tempfile
import time
from uuid import uuid4

from patch_benchmark import run_pmai
from pmai_benchmark import agent_config
from pmai_batch_benchmark import health


REVISIONS = {"v": "a60d3b316eec833ae3587d16be1b08fc5567465e",
             "pmai": "e34c50d7f499763b1cd2a229dd1f0af7589d13f2",
             "mai": "2d451f29c8138840378c7edb393bcdf696f5a794"}
CASES = [
    ("v", "vlib/strings/cut.v", "Write a table-driven V test for cut, cut_prefix and cut_suffix with missing, empty and repeated separators."),
    ("v", "vlib/strings/indent.v", "Give a minimal unified diff adding tests for empty lines and skip_first. Preserve the existing behavior."),
    ("v", "vlib/strings/tabwriter.v", "Write a runnable example that writes two rows, renders the table and resets the writer."),
    ("v", "vlib/strings/close_matches.v", "Write tests for exact matches, ties and candidates below the cutoff. Use the exported signature."),
    ("v", "vlib/time/duration_parse.v", "Return a table of test inputs and expected parse_duration results for mixed units and an invalid suffix."),
    ("pmai", "MaiCore/Sources/MaiMarkdown/MarkdownLines.swift", "Write Swift unit tests to distinguish a heading from a list item and a blank line. Use the actual API."),
    ("pmai", "MaiCore/Sources/MaiMarkdown/MarkdownTable.swift", "Propose a patch for a regression test exercising table alignment with empty cells."),
    ("pmai", "MaiCore/Sources/MaiMarkdown/MarkdownInline.swift", "Write three unit tests for an inline Markdown construct split across chunks. Use the types in this file."),
    ("pmai", "MaiCore/Sources/MaiMarkdown/MarkdownMath.swift", "Read the renderer and give a Swift example testing both a recognized and an unsupported math command."),
    ("mai", "src/vdb/vectordb/utils.go", "Write a Go table-driven test of normalizeVector including a zero vector and a unit vector."),
    ("mai", "src/vdb/vectordb/kdtree.go", "Show Go tests that insert several 2D points and query their nearest neighbors. Use the actual helper signatures."),
    ("mai", "src/vdb/vectordb/utils.go", "Explain squaredDistance and write a small test showing its numeric result on two vectors."),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path.home() / "prg")
    parser.add_argument("--url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--container", default="inkling-light")
    parser.add_argument("--pmai", default="pmai")
    parser.add_argument("--model", default="inkling-light")
    parser.add_argument("--timeout", type=int, default=150)
    args = parser.parse_args()
    started = time.perf_counter()
    current = health(args.url.removesuffix("/v1"))
    if current.get("proposal_head") != "collect":
        parser.error("expected --proposal-head collect")
    if args.output.exists():
        with gzip.open(args.output, "rt") as file:
            report = json.load(file)
        if report["health"]["revision"] != current["revision"] or report["revisions"] != REVISIONS:
            parser.error("existing corpus belongs to different model or fixture revisions")
    else:
        report = dict(health=current, revisions=REVISIONS, cases=[])
    previous_seconds = report.get("collection_s_before_last_save", 0.)
    for index, (repo, path, task) in enumerate(CASES):
        if any(case["index"] == index and case["complete"] for case in report["cases"]):
            continue
        group = uuid4().hex
        with tempfile.TemporaryDirectory(prefix="light-teacher-") as temp:
            root = Path(temp)
            target = root / "workspace" / path
            target.parent.mkdir(parents=True)
            target.write_bytes(subprocess.check_output(["git","-C",args.repo_root/repo,"show",REVISIONS[repo]+":"+path]))
            config = agent_config(args.url, args.model, ["files_read", "files_read_range", "files_grep"], 640,
                                  parallel_tool_calls=False, sampler="native", proposal_trace_group=group)
            config["agents"][0]["options"]["reasoningEffort"] = "low"
            (root/"config.json").write_text(json.dumps(config))
            run = run_pmai(args, root, "Inspect " + path + ". " + task, turns=4, tool_calls=3)
            dest = root / "traces"
            copied = subprocess.run(["docker","cp",args.container+":/tmp/light-proposal-traces/"+group,str(dest)],
                                    capture_output=True, text=True)
            traces = []
            for saved in sorted(dest.glob("*.json.gz")):
                with gzip.open(saved, "rt") as file:
                    traces.append(json.load(file))
            count = sum(len(t["rows"]) for t in traces)
            unaligned = sum(t["unaligned"] for t in traces)
            complete = (copied.returncode == 0 and len(traces) == run["usage"]["callCount"] and count > 0
                        and unaligned == 0 and run["returncode"] == 0)
            row = dict(index=index, repo=repo, path=path, task=task, split="tune" if repo=="mai" else "train",
                       run=run, traces=traces, complete=complete, traced_rows=count, unaligned=unaligned,
                       copy_error=copied.stderr if copied.returncode else "")
            report["cases"] = [c for c in report["cases"] if c["index"] != index] + [row]
            report["collection_s_before_last_save"] = round(previous_seconds + time.perf_counter() - started, 3)
            staged = args.output.with_suffix(".tmp")
            with gzip.open(staged, "wt", encoding="utf-8") as file:
                json.dump(report, file, separators=(",",":"))
            staged.replace(args.output)
            print(index, repo, count, "aligned", not unaligned, "complete", complete, flush=True)
            if index == 0 and not complete:
                raise SystemExit("First real training trace did not pass the causal and provider checks")
    print("Collection including final save, seconds:", round(previous_seconds + time.perf_counter() - started, 3), flush=True)


if __name__ == "__main__":
    main()
