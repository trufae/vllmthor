"""Check which runner records reach Pocket Mai's provider after a read and a tool-discovery call."""

import argparse
from collections import Counter
from hashlib import sha256
from http.server import HTTPServer
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

from check_pmai_tool_budget import Replay
from patch_benchmark import run_pmai, trial_directory
from pmai_benchmark import agent_config
from pmai_status_benchmark import PROMPT, fixtures, packet_text


def probe(args, server, root, case, packet, layout, proxy):
    encoded = packet_text(packet, layout)
    server.calls = [dict(call_id="read-packet", name="files_read", read_arguments={"path": "runner.json"}),
                    dict(call_id="discover", name="list_tools", read_arguments={})]
    server.captured = []
    with trial_directory(root, "light-status-", case) as folder:
        workspace = folder / "workspace"
        workspace.mkdir()
        (workspace / "runner.json").write_text(encoded)
        config = agent_config(f"http://127.0.0.1:{server.server_port}/v1", args.model, ["files_read"],
                              768, parallel_tool_calls=False, tool_proxy=proxy)
        (folder / "config.json").write_text(json.dumps(config))
        run = run_pmai(args, folder, PROMPT, turns=4, tool_calls=3)
    if run["returncode"] or len(server.captured) != 3 or run["calls"] != ["files_read", "list-tools"]:
        raise ValueError(f"Unexpected tool trajectory for {case}/{layout}/{proxy}")
    read, discovery = run["tool_records"]
    if read["error"] or discovery["error"] != (proxy == "off"):
        raise ValueError(f"Unexpected tool result for {case}/{layout}/{proxy}")
    packets = []
    for req in server.captured[1:]:
        contents = [m["content"] for m in req["messages"] if m.get("tool_call_id") == "read-packet"]
        text = [part["text"] for content in contents for part in
                ([{"text": content}] if isinstance(content, str) else content) if "text" in part]
        packets.append(any(encoded in part for part in text))
    return dict(layout=layout, proxy=proxy, file_bytes=len(encoded.encode()),
                packet_sha256=sha256(encoded.encode()).hexdigest(), read_result=read["result_sha256"],
                discovery_error=discovery["error"], discovery_detail=discovery.get("detail"),
                complete_file_after_read=packets[0], complete_file_after_discovery=packets[1],
                first_request=sha256(json.dumps(server.captured[0], sort_keys=True).encode()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reports", type=Path, nargs="*")
    p.add_argument("--cohort", type=Path, help="Reuse the report names from a saved status-packet evidence file")
    p.add_argument("--records", type=Path, default=Path(__file__).parent / "results/native-fixed32-patch.json")
    p.add_argument("--pmai", default="pmai")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--timeout", type=int, default=30)
    args = p.parse_args()
    if bool(args.reports) == bool(args.cohort):
        p.error("Supply either the input reports or --cohort")
    reports = args.reports or [args.cohort.parent / name for name in json.loads(args.cohort.read_text())["recorded"]]
    raw = args.records.read_bytes()
    cohort = sha256(raw).hexdigest()
    packets = {}
    with TemporaryDirectory() as root, HTTPServer(("127.0.0.1", 0), Replay) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            for case, packet, _ in fixtures(json.loads(raw)):
                packets[case] = [probe(args, server, Path(root), case, packet, layout, proxy)
                                 for layout, proxy in (("string", "off"), ("string", "exposed"), ("lines", "off"))]
        finally:
            server.shutdown()
            thread.join()
    history, counts = {}, Counter()
    for path in reports:
        data = json.loads(path.read_text())
        if (data["sha256"] != cohort or len(data["runs"]) != 4 or data.get("diff_layout", "string") != "string"
                or data.get("tool_proxy", "off") != "off"):
            raise ValueError(f"Unmatched status packet suite in {path}")
        row, = [r for r in data["runs"] if r["case"] == "recursive_output-repair"]
        reads = [r.get("result_sha256") for r in row["tool_records"] if r["name"] == "files_read" and r["error"] is False]
        if not reads or any(digest != packets[row["case"]][0]["read_result"] for digest in reads if digest is not None):
            raise ValueError(f"Historical read differs from replay in {path}")
        state, = [k for k in ("correct", "wrong", "omitted") if "patch_changed" in row["grade"][k]]
        counts[state] += 1
        history[path.name] = dict(patch_changed=state, calls=row["calls"], cli_s=row["cli_s"],
                                  answer=row["answer"], read_results=reads)
    result = dict(client=subprocess.check_output([args.pmai, "--version"], text=True).strip(),
                  source_sha256=cohort, recorded=history, patch_changed=dict(counts), probes=packets)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
