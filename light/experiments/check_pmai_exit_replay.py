"""Replay a limited coding turn and its completed control on two Pocket Mai clients."""

import argparse
from hashlib import file_digest
from http.server import HTTPServer
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

from check_pmai_tool_budget import Replay
from patch_benchmark import run_pmai, trial_directory
from pmai_benchmark import agent_config


class EndTurn(Replay):
    def reply(self, number):
        if self.server.mode == "length":
            return dict(role="assistant", reasoning_content="Checking the declaration."), "length"
        return super().reply(number)


def capture(args, server, root, case, binary):
    args.pmai = shutil.which(binary)
    with open(args.pmai, "rb") as exe:
        digest = file_digest(exe, "sha256").hexdigest()
    original = subprocess.check_output(["git", "-C", args.repo, "show", case["parent"] + ":" + case["target"]])
    source = case["attempts"][0]
    tool = source["tool_records"][0]
    outcomes = []
    for mode, turns in (("text", 1), ("length", 1), ("read", 1), ("read", 2)):
        with trial_directory(root, "exit-", "acr") as folder:
            target = folder / "workspace" / case["target"]
            target.parent.mkdir(parents=True)
            target.write_bytes(original)
            config = agent_config(f"http://127.0.0.1:{server.server_port}/v1", args.model,
                                  ["files_read"], 2048, parallel_tool_calls=False)
            (folder / "config.json").write_text(json.dumps(config))
            server.mode, server.captured, server.calls = mode, [], [tool] if mode == "read" else []
            run = run_pmai(args, folder, source["prompt"], turns=turns, tool_calls=5, capture_stderr=True)
            if len(server.captured) != turns:
                raise ValueError(f"Unexpected number of provider requests for {mode}/{turns}")
            reads = [t["result_sha256"] for t in run["tool_records"]]
            if reads != ([tool["result_sha256"]] if mode == "read" else []):
                raise ValueError("Read disagrees with the original model-driven acr edit")
            outcomes.append(dict(mode=mode, max_turns=turns, requests=len(server.captured), read_hashes=reads,
                                 status=run["returncode"], stdout=run["answer"], stderr=run["error"]))
    return dict(digest=digest, outcomes=outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--control", default="pmai")
    parser.add_argument("--repo", type=Path, default=Path.home() / "prg/acr")
    parser.add_argument("--model", default="inkling-light")
    parser.add_argument("--timeout", default=20, type=int)
    args = parser.parse_args()
    source = Path(__file__).parent / "results/native-target-initial-acr.json"
    case = next(c for c in json.loads(source.read_bytes())["runs"] if c["case"] == "depth_flags")
    with TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), EndTurn) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            builds = {name: capture(args, server, Path(tmp), case, binary)
                      for name, binary in (("installed", args.control), ("local", args.candidate))}
        finally:
            server.shutdown()
            thread.join()
    args.output.write_text(json.dumps(dict(source=source.name, revision=case["parent"], builds=builds), indent=2) + "\n")
