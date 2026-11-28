"""Test an explicit EOF receipt on complete Pocket Mai reads through the real Light server."""

import argparse
from hashlib import sha256
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread
from urllib.request import urlopen

from pmai_benchmark import edit_source
from pmai_edit_benchmark import CASES, TARGET
from pmai_repo_benchmark import git
from session_evidence import Provider


def annotate(payload, reference, mode):
    """Recognize only full files actually returned by files_read, using the known fixture bytes."""
    read_ids = {c["id"] for m in payload["messages"] for c in m.get("tool_calls") or []
                if c.get("function", {}).get("name") == "files_read"}
    matches = []
    for m in payload["messages"]:
        if m["role"] != "tool" or m.get("tool_call_id") not in read_ids:
            continue
        content = m["content"]
        parts = [m] if isinstance(content, str) else [p for p in content if p.get("type") == "text"]
        for part in parts:
            key = "content" if isinstance(content, str) else "text"
            opening, _, rest = part[key].partition("\n")
            if not (opening.startswith('<file name="') and opening.endswith('">') and rest == reference + "\n</file>"):
                continue
            matches.append(m["tool_call_id"])
            if mode == "eof":
                part[key] += "\n[Complete file. End of file reached.]"
            elif mode == "bytes":
                size = len(reference.encode())
                part[key] += f"\n[Complete file. Returned all {size} of {size} UTF-8 bytes. End of file reached.]"
    return matches


class ReceiptProvider(Provider):
    def do_GET(self):
        if self.path == "/health":
            with urlopen(self.server.upstream.removesuffix("/v1") + "/health", timeout=30) as response:
                self.send_payload(response.read())
        else:
            self.forward()

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        payload = json.loads(body)
        matches = annotate(payload, self.server.reference, self.server.mode)
        consumed = {m.get("tool_call_id") for m in payload["messages"] if m["role"] == "tool"}
        reads = [dict(id=c["id"], arguments=c["function"]["arguments"]) for m in payload["messages"]
                 for c in m.get("tool_calls") or [] if c.get("id") in consumed and c["function"]["name"] == "files_read"]
        self.server.observed.append(dict(completed_reads=reads, complete_read_ids=matches,
                                        annotated=bool(matches and self.server.mode != "stock")))
        if matches and self.server.mode != "stock":
            body = json.dumps(payload, ensure_ascii=False).encode()
        self.forward(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("stock", "eof", "bytes"), required=True)
    parser.add_argument("--case", choices=("toml", "acr"), required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path.home() / "prg/acr")
    parser.add_argument("--url", default="http://127.0.0.1:8001/v1")
    args = parser.parse_args()
    bench = Path(__file__).parent
    if args.case == "toml":
        reference = edit_source(84)
        args.workspace.mkdir(parents=True, exist_ok=True)
        try:
            with (args.workspace / "workers.toml").open("x") as fixture:
                fixture.write(reference)
        except FileExistsError:
            if (args.workspace / "workers.toml").read_bytes() != reference.encode():
                parser.error("The existing workers.toml differs from the pinned 84-section fixture")
        run = [bench/"pmai_benchmark.py", "--task", "edit-middle", "--edit-sections", "84", "--single-read",
               "--single-agent", "--serial-tools", "--max-tokens", "4096", "--repeats", "2", "--workspace", args.workspace]
    else:
        reference = git(args.repo, "show", CASES["depth_flags"][0] + "^:" + TARGET).decode()
        run = [bench/"pmai_edit_benchmark.py", "--edit", "output", "--tasks", "depth_flags",
               "--workspace-root", args.workspace, "--repo", args.repo]
    with ThreadingHTTPServer(("127.0.0.1", 0), ReceiptProvider) as server:
        server.upstream, server.reference, server.mode = args.url.rstrip("/"), reference, args.mode
        server.observed = []
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            subprocess.run([sys.executable, run[0], args.output, *run[1:], "--sampler", "auto", "--copy-policy", "last",
                            "--url", f"http://127.0.0.1:{server.server_port}/v1"], check=True)
        finally:
            server.shutdown()
            thread.join()
    result = json.loads(args.output.read_text())
    result["read_receipt"] = dict(mode=args.mode, reference_sha256=sha256(reference.encode()).hexdigest(),
                                  reference_bytes=len(reference.encode()), requests=server.observed)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
