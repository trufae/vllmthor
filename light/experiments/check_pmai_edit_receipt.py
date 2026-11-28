"""Compare what two real Pocket Mai builds forward after reading, patching and checking a pinned acr file."""

import argparse
from hashlib import file_digest, sha256
from http.server import HTTPServer
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Thread

from check_pmai_tool_budget import Replay
from patch_benchmark import run_pmai, trial_directory
from pmai_benchmark import agent_config
from pmai_edit_benchmark import TARGET, git


def tool_results(request):
    results = {}
    for message in request["messages"]:
        if message["role"] == "tool":
            body = message["content"]
            results[message["tool_call_id"]] = body if isinstance(body, str) else "\n".join(p["text"] for p in body if "text" in p)
    return results


def capture(args, server, root, case, binary):
    args.pmai = binary
    with open(shutil.which(binary), "rb") as client:
        digest = file_digest(client, "sha256").hexdigest()
    before, after = [git(args.repo, "show", case[k] + ":" + TARGET).decode() for k in ("parent", "fix")]
    read = dict(path=TARGET)
    shell = "sh src/acr-wrap project.wrap | grep -F -- 'git fetch --depth="
    calls = [("read-1", "files_read", read), ("read-2", "files_read", read),
             ("patch", "files_patch", dict(path=TARGET, find=before, replace=after)),
             ("read-3", "files_read", read), ("expected", "run_shell", dict(script=shell + "3'")),
             ("negative-control", "run_shell", dict(script=shell + "9'"))]
    server.calls = [dict(call_id=i, name=n, read_arguments=a) for i, n, a in calls]
    server.captured = []
    with trial_directory(root, "receipt-", "acr") as folder:
        workspace = folder / "workspace"
        target = workspace / TARGET
        target.parent.mkdir(parents=True)
        target.write_text(before)
        (workspace / "project.wrap").write_text("[wrap-git]\nurl = file:///local/source\ndirectory = project\nrevision = release\ndepth = 3\n")
        config = agent_config(f"http://127.0.0.1:{server.server_port}/v1", args.model,
                              ["files_read", "files_patch", "run_shell"], 2048, parallel_tool_calls=False)
        (folder / "config.json").write_text(json.dumps(config))
        run = run_pmai(args, folder, case["attempts"][0]["prompt"], turns=8, tool_calls=7)
        if target.read_text() != after or run["returncode"] or len(server.captured) != 7:
            raise ValueError(f"Unexpected edit or call sequence in {binary}: {run['calls']}, {run['error']}")
    messages = tool_results(server.captured[-1])
    reads = tool_results(server.captured[2])
    repeated, original = reads["read-2"], reads["read-1"]
    if [r["call_id"] for r in run["tool_records"]] != [i for i, _, _ in calls]:
        raise ValueError("The client did not execute the expected calls")
    receipt = None
    for body in messages.values():
        if "Edit receipt for this run." in body:
            receipt = json.loads(body.rstrip().splitlines()[-1])
    read_hashes = [r["result_sha256"] for r in run["tool_records"] if r["name"] == "files_read"]
    if len(read_hashes) != 3 or read_hashes[0] != read_hashes[1] or read_hashes[1] == read_hashes[2]:
        raise ValueError("Expected a repeated read followed by a different file after the verified edit")
    return dict(binary_sha256=digest, calls=run["tool_records"], initial_read_bytes=len(original.encode()),
                second_read_bytes=len(repeated.encode()), repeat_reference=repeated if repeated != original else None,
                final_sha256=sha256(after.encode()).hexdigest(), command_outputs={k: messages[k].split("Edit receipt for this run.")[0].strip()
                for k in ("expected", "negative-control")}, receipt=receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--control", default="pmai")
    parser.add_argument("--repo", type=Path, default=Path.home() / "prg/acr")
    parser.add_argument("--model", default="inkling-light")
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()
    source = Path(__file__).parent / "results/budget-edit-heldout-selected.json"
    case = next(c for c in json.loads(source.read_text())["runs"] if c["case"] == "depth_flags")
    with TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), Replay) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            results = {k: capture(args, server, Path(tmp), case, b) for k, b in
                       (("opening", args.control), ("candidate", args.candidate), ("closing", args.control))}
        finally:
            server.shutdown()
            thread.join()
    receipt = results["candidate"]["receipt"]
    if (not receipt or receipt["patches"][0]["changed_paths"] != [TARGET]
            or [r["exit_code"] for r in receipt["commands"]] != [0, 1] or receipt["other_checks_exit_code"] is not None):
        raise ValueError(f"Receipt disagrees with the checked file or commands: {receipt}")
    if any(results[lane]["receipt"] or results[lane]["repeat_reference"] for lane in ("opening", "closing")):
        raise ValueError("The controls unexpectedly produced a receipt or a read reference")
    if "read-1" not in (results["candidate"]["repeat_reference"] or ""):
        raise ValueError("The second candidate read did not reference its matching original")
    args.output.write_text(json.dumps(dict(source=source.name, parent=case["parent"], fix=case["fix"], runs=results), indent=2) + "\n")
