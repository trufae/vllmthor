"""Check what Pocket Mai actually tells the provider about a complete and a partial file read."""

import argparse
from copy import deepcopy
from hashlib import file_digest, sha256
from http.server import HTTPServer
import json
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

from check_pmai_tool_budget import Replay
from pmai_benchmark import READ_TOOLS, agent_config, benchmark, edit_source, middle_edit_expected
from pmai_read_receipt_benchmark import annotate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, required=True, help="Real 84-section edit report with the pinned fixture path")
    parser.add_argument("--clients", type=Path, nargs=2, required=True, metavar=("INSTALLED", "LOCAL"))
    args = parser.parse_args()
    original = json.loads(args.source.read_text())
    src = edit_source(original["edit_sections"])
    workspace = Path(original["working_directory"])
    if (workspace / "workers.toml").read_bytes() != src.encode() or sha256(src.encode()).hexdigest() != original["fixture_sha256"]:
        raise ValueError("The original file must be present at its recorded absolute path")
    rows = {}
    with HTTPServer(("127.0.0.1", 0), Replay) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            config = agent_config(f"http://127.0.0.1:{server.server_port}/v1", original["model"], READ_TOOLS,
                                  original["max_tokens"], parallel_tool_calls=False, sampler="auto", copy_policy="last")
            for label, binary in zip(("installed", "local"), args.clients, strict=True):
                cli = SimpleNamespace(pmai=str(binary.resolve()), timeout=30, single_agent=True,
                                      model=original["model"], task="edit-middle")
                with binary.open("rb") as executable:
                    digest = file_digest(executable, "sha256").hexdigest()
                for limit in (32768, 1024):
                    server.captured = []
                    server.calls = [dict(call_id="inspect-read", name="files_read",
                                         read_arguments=dict(path="workers.toml", max_bytes=limit))]
                    run = benchmark(cli, workspace, config, 1, src.encode(), original["prompt"],
                                    middle_edit_expected(src, original["edit_sections"] // 2))
                    if run["returncode"] or len(server.captured) != 2 or run["calls"] != ["files_read"]:
                        raise ValueError("Pocket Mai did not complete the prescribed read")
                    body, = [m["content"] for m in server.captured[-1]["messages"] if m["role"] == "tool"]
                    if isinstance(body, list):
                        body = "".join(part["text"] for part in body if part["type"] == "text")
                    marked = {}
                    for mode in ("stock", "eof", "bytes"):
                        request = deepcopy(server.captured[-1])
                        matches = annotate(request, src, mode)
                        if bool(matches) != (src in body):
                            raise ValueError("The receipt relay misclassified the actual file response")
                        marked[mode] = request != server.captured[-1]
                    rows[f"{label}-{limit}"] = dict(max_bytes=limit, fixture_bytes=len(src.encode()),
                        full_exact_content=src in body, bytes_received=len(body.encode()), start=body[:100], end=body[-210:],
                        tool_body_sha256=sha256(body.encode()).hexdigest(), mentions_truncation="truncat" in body.lower(),
                        relay_added_marker=marked, binary_sha256=digest)
        finally:
            server.shutdown()
            thread.join()
    report = dict(fixture_sha256=original["fixture_sha256"], prompt=original["prompt"], replays=rows)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
