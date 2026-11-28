"""Cancel a real Pocket Mai coding run and time the next independently graded repository answer."""

import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from patch_benchmark import run_pmai, trial_directory
from pmai_benchmark import agent_config


def capture_lifecycle(container, since, tag):
    raw = subprocess.check_output(["docker", "logs", "--timestamps", "--since", since, container],
                                  stderr=subprocess.STDOUT, text=True)
    rows = {}
    for line in raw.splitlines():
        match = re.search(r"^(\S+).*Light stream_(open|close) (chatcmpl-\w+) trial=" + tag
                          + r"(?: prompt_sha256=([0-9a-f]{64}))?(?: completed=(True|False))?(?: comments=(\d+))?$", line)
        if match:
            stamp, event, identifier, prompt_digest, completed, comments = match.groups()
            row = rows.setdefault(identifier, {})
            row[event] = datetime.fromisoformat(stamp).timestamp()
            if prompt_digest:
                row["prompt_sha256"] = prompt_digest
            if completed is not None:
                row["completed"] = completed == "True"
            if comments is not None:
                row["comments"] = int(comments)
    for line in raw.splitlines():
        match = re.search(r"^(\S+).*Light (chatcmpl-\w+) method=\S+ (.+)", line)
        if match and match[2] in rows:
            fields = dict(item.split("=", 1) for item in match[3].split())
            rows[match[2]].update(model_reply_end=datetime.fromisoformat(match[1]).timestamp(),
                                  tokens=int(fields["completion_tokens"]), finish=fields["finish_reason"],
                                  cached_tokens=int(fields["cached_tokens"]), handler_s=float(fields["handler_s"]))
    return rows


def benchmark(args):
    report = json.loads(args.source.read_bytes())
    case = next(c for c in report["runs"] if c["task"] == "generated_escapes")
    tag = uuid4().hex
    since = datetime.now(timezone.utc).isoformat()
    settings = dict(parallel_tool_calls=False, stream_trial=tag)
    if args.heartbeat:
        settings["stream_heartbeat_ms"] = args.heartbeat
    with trial_directory(args.workspace_root, "light-cancel-", "sdb") as root:
        workspace = root / "workspace"
        workspace.mkdir()
        snapshot = subprocess.check_output(["git", "-C", args.repo_root / "sdb", "archive", "--format=tar", case["parent"]])
        with tarfile.open(fileobj=io.BytesIO(snapshot)) as archive:
            archive.extractall(workspace, filter="data")
        tool_names = ["files_read", "files_read_range", "files_grep", "files_patch"]
        prompt = case["attempts"][0]["prompt"]
        if args.patch_ready:
            tool_names = ["files_patch"]
            snippet = []
            for path in ("src/main.c", "src/tool.c"):
                source = (workspace / path).read_text()
                start = source.index("static char *escape(const char *b, int ch) {")
                snippet.append(path + "\n" + source[start:source.index("\n}", start) + 2])
            prompt = (prompt.split("Use files_grep", 1)[0] + "The two current definitions are shown below. "
                      "Apply the fix to both files with files_patch.\n\n" + "\n\n".join(snippet))
        config = agent_config(args.url, args.model, tool_names, 2048, **settings)
        (root / "config.json").write_text(json.dumps(config))
        cancelled = run_pmai(args, root, prompt, turns=7, tool_calls=6)
        returned_at = time.time()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "answer.json"
        heartbeat_options = ["--stream-heartbeat-ms", str(args.heartbeat)] if args.heartbeat else []
        start = time.perf_counter()
        subprocess.run([sys.executable, str(Path(__file__).with_name("pmai_claim_benchmark.py")), str(path),
                        "--workspace-root", str(args.workspace_root), "--pmai", args.pmai, "--repo-root", str(args.repo_root),
                        "--url", args.url, "--model", args.model, "--tasks", args.question, *heartbeat_options], check=True)
        follow_s = time.perf_counter() - start
        follow = json.loads(path.read_bytes())
    observed = capture_lifecycle(args.container, since, tag)
    for row in observed.values():
        if "close" in row:
            row["close_after_client_s"] = round(row["close"] - returned_at, 4)
    return dict(heartbeat_ms=args.heartbeat, patch_ready=args.patch_ready, timeout_s=args.timeout, cutoff_returned_at=returned_at,
                cancelled=cancelled, opened_before_cutoff=any(r.get("open", float("inf")) <= returned_at for r in observed.values()),
                streams=observed, followup_wall_s=round(follow_s, 4), followup=follow)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--source", type=Path, default=Path(__file__).parent / "results/native-fitted-seven-patch.json")
    p.add_argument("--workspace-root", type=Path, required=True)
    p.add_argument("--repo-root", type=Path, default=Path.home() / "prg")
    p.add_argument("--question", choices=("sdb-count", "r2-list"), default="sdb-count")
    p.add_argument("--heartbeat", type=int, default=0)
    p.add_argument("--timeout", type=float, default=1.3)
    p.add_argument("--patch-ready", action="store_true", help="Supply both pinned functions and advertise only the editing tool")
    p.add_argument("--container", default="inkling-light")
    p.add_argument("--url", default="http://127.0.0.1:8001/v1")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--pmai", default="pmai")
    args = p.parse_args()
    args.output.write_text(json.dumps(benchmark(args), indent=2) + "\n")
