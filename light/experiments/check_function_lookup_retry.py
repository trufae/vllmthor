"""Replay failed Pocket Mai function reads with and without their optional declaration line."""

import argparse
from hashlib import sha256
from http.server import HTTPServer
import json
from pathlib import Path
from shutil import which
import re
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

from check_pmai_tool_budget import Replay
from patch_benchmark import run_pmai
from pmai_benchmark import agent_config


def probe(args, server, case, call):
    given = call["read_arguments"]
    retry = {key: value for key, value in given.items() if key != "line"}
    path = given["path"]
    data = subprocess.check_output(["git", "-C", args.repo_root / case["repo"], "show", case["revision"] + ":" + path])
    server.calls = [call, dict(name=call["name"], call_id=call["call_id"] + "-retry", read_arguments=retry)]
    server.captured = []
    with TemporaryDirectory(prefix="light-function-retry-") as temp:
        root = Path(temp)
        target = root / "workspace" / path
        target.parent.mkdir(parents=True)
        target.write_bytes(data)
        config = agent_config(f"http://127.0.0.1:{server.server_port}/v1", args.model,
                              ["files_get_function"], 768, parallel_tool_calls=False)
        (root / "config.json").write_text(json.dumps(config))
        run = run_pmai(args, root, case["prompt"], turns=4, tool_calls=3)
    if run["returncode"] or len(server.captured) != 3:
        raise ValueError(f"Incomplete Pocket Mai replay on {given}")
    failed, found = run["tool_records"]
    if args.expect_direct:
        if failed["error"] or found["error"] or failed["function_result"] != found["function_result"]:
            raise ValueError(f"Read with an incorrect line hint differs from the name-only lookup on {given}")
    elif failed["result_sha256"] != call["result_sha256"] or not failed["error"] or found["error"]:
        raise ValueError(f"Could not reproduce the original error and name-only recovery on {given}")
    result = found["function_result"][0]["text"]["_0"]
    header, body = result.split("\n\n", 1)
    span = re.search(r"^Lines: (\d+)-(\d+); UTF-8 bytes: (\d+)-(\d+)", header, re.MULTILINE)
    if not span:
        raise ValueError("Pocket Mai returned an unfamiliar function range")
    first, last, start, end = map(int, span.groups())
    if start != given["line"] or data[start:end] != body.encode() or first != data[:start].count(b"\n") + 1:
        raise ValueError(f"Function offsets or bytes disagree with the pinned file for {given}")
    return dict(case=case["case"], repo=case["repo"], revision=case["revision"], call=call["call_id"],
                arguments=given, reproduced_error=failed["result_sha256"] if failed["error"] else None,
                resolved_on_first_call=not failed["error"], retry_arguments=retry,
                declaration_line=first, end_line=last, start_byte=start, end_byte=end,
                body_sha256=sha256(data[start:end]).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--repo-root", type=Path, default=Path.home() / "prg")
    p.add_argument("--pmai", default="pmai")
    p.add_argument("--expect-direct", action="store_true", help="Check that the first read already returned the verified body")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--timeout", type=int, default=30)
    args = p.parse_args()
    rows = []
    with HTTPServer(("127.0.0.1", 0), Replay) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            sources = [f"function-read-{suite}-{mode}.json" for suite in ("behavior", "boundary")
                       for mode in ("available", "guided")]
            for name in sources:
                path = args.results / name
                for case in json.loads(path.read_text())["runs"]:
                    for call in case["tool_records"]:
                        if call["name"] == "files_get_function" and call["error"] and "line" in call["read_arguments"]:
                            rows.append(dict(source=path.name, **probe(args, server, case, call)))
        finally:
            server.shutdown()
            thread.join()
    if not rows:
        raise ValueError("No recorded failed function reads with declaration lines")
    version = subprocess.check_output([args.pmai, "--version"], text=True).strip()
    executable = Path(which(args.pmai)).resolve()
    result = dict(pmai=version, executable_sha256=sha256(executable.read_bytes()).hexdigest(),
                  prescribed_tool_calls=True, runs=rows)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
