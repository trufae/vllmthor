"""Render actual Pocket Mai snapshot requests on CPU to measure prefix reuse and retained evidence."""

import _light_path

import argparse
import hashlib
from http.server import HTTPServer
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
from urllib.request import urlopen


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def render(capture, revision, capacity):
    from transformers import AutoTokenizer
    from vllm.renderers.inkling import _HfBackedTmlTokenizer
    from chat import ChatRequest, prepare_reply, token_digest

    model = Path("/root/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots") / revision
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    engine = SimpleNamespace(renderer=_HfBackedTmlTokenizer(tokenizer, split_special_tokens=True), limit=capacity)
    facts = dict(new_static_branch="if default_library_type == 'static'\n  libsdb = static_library(",
                 shared_constructor="libsdb = both_libraries(", old_link="link_with: libsdb.get_static_lib()",
                 new_link="link_with: libsdb_static_link",
                 benchmark_list="tests = [\n  'array',\n  'new',\n  'reset',\n  'set',\n  'stack',\n  'sync'\n]")
    rows = []
    for line in capture:
        entry = json.loads(line)
        payload = entry.pop("request")
        req = ChatRequest.model_validate(payload)
        if len(req.sources) != 1 or digest(req.sources[0].text) != entry["source_sha256"]:
            raise ValueError("Provider source differs from the benchmark fixture")
        request_hash = digest(json.dumps(payload, sort_keys=True))
        if entry["stage"] in ("warm", "edited-warm"):
            if rows[-1]["request_sha256"] != request_hash:
                raise ValueError("Fresh repeat sent a different provider request")
            rows.append({**rows[-1], **entry})
            continue
        try:
            _, _, _, _, ids, context = prepare_reply(engine, req)
        except ValueError as error:
            needed = re.match(r"Rendered prompt needs (\d+) input tokens", str(error))
            if not needed:
                raise
            original_tokens = int(needed[1])
            rows.append(dict(**entry, request_sha256=request_hash, mode=req.context_mode, error=str(error),
                             original_tokens=original_tokens, retained_tokens=None,
                             tokens_with_reply_reserved=original_tokens + req.max_tokens,
                             unchanged_prefix_tokens=None, evidence=None))
            if entry["stage"] == "cold":
                original = None
            continue
        body = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        common = None
        if entry["stage"] == "cold":
            original = ids
        elif original is not None:
            common = next((i for i, pair in enumerate(zip(original, ids)) if pair[0] != pair[1]),
                          min(len(original), len(ids)))
        rows.append(dict(**entry, request_sha256=request_hash, prompt_ids_sha256=token_digest(ids), mode=context["mode"],
                         original_tokens=context["original_tokens"], retained_tokens=len(ids),
                         tokens_with_reply_reserved=len(ids) + req.max_tokens, unchanged_prefix_tokens=common,
                         evidence={key: value in body for key, value in facts.items()}))
    return rows


def collect(args):
    from check_pmai_working_directory import Capture

    with urlopen(args.url.rstrip("/") + "/health", timeout=10) as reply:
        health = json.load(reply)

    class Recorder(Capture):
        def do_GET(self):
            if self.path != "/health":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(health).encode())

    with TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), Recorder) as server:
        path = Path(tmp) / "capture.jsonl"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with path.open("w") as stream:
                for layout in ("rebuild", "append", "focused"):
                    server.captured = []
                    report = Path(tmp) / (layout + ".json")
                    subprocess.run([sys.executable, str(Path(__file__).with_name("pmai_snapshot_benchmark.py")),
                                    str(report), "--container", args.container, "--layout", layout,
                                    "--pmai", args.pmai, "--url", f"http://127.0.0.1:{server.server_port}/v1",
                                    "--workspace-root", str(args.workspace_root), "--source-tokens",
                                    *map(str, args.source_tokens)], stdout=subprocess.DEVNULL, check=True)
                    recorded = json.loads(report.read_bytes())
                    expected = [(size, stage) for size in args.source_tokens
                                for stage in ("cold", "warm", "edited", "edited-warm")]
                    if [(r["size"], r["stage"]) for r in recorded["runs"]] != expected:
                        raise ValueError(f"Incomplete or reordered {layout} snapshot captures")
                    for row, body in zip(recorded["runs"], server.captured, strict=True):
                        if row["returncode"] or row["answer"] != "recorded" or row["calls"]:
                            raise ValueError("Unexpected tool use or extra provider turn in capture")
                        entry = {key: row[key] for key in ("size", "stage", "revision", "source_sha256", "source_tokens")}
                        stream.write(json.dumps(dict(**entry, layout=layout, request=body)) + "\n")
        finally:
            server.shutdown()
            thread.join()
        with path.open() as stream:
            cmd = ["docker", "exec", "-i", "-e", "CUDA_VISIBLE_DEVICES=", "-e", "OMP_NUM_THREADS=1",
                   args.container, "python3", "/work/light/experiments/check_snapshot_inputs.py",
                   "--render", health["revision"], str(health["context"])]
            proc = subprocess.run(cmd, stdin=stream, stdout=subprocess.PIPE, text=True, check=True)
    rows = json.loads(proc.stdout.splitlines()[-1])
    by_case = {(r["layout"], r["size"], r["stage"]): r for r in rows}
    for size, stage in expected:
        native, append, focused = (by_case[layout, size, stage] for layout in ("rebuild", "append", "focused"))
        if any(native[k] != focused[k] for k in ("source_sha256", "original_tokens")):
            raise ValueError("Focused and native rendering started from different source inputs")
        if stage in ("cold", "warm") and native["request_sha256"] != append["request_sha256"]:
            raise ValueError("Parent inputs differ between the append and rebuild controls")
    args.output.write_text(json.dumps(dict(pmai=recorded["pmai"], model_revision=health["revision"],
                                          context=health["context"], runs=rows), indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--render"]:
        print(json.dumps(render(sys.stdin, sys.argv[2], int(sys.argv[3]))))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("output", type=Path)
        parser.add_argument("--workspace-root", type=Path, required=True)
        parser.add_argument("--container", default="inkling-light")
        parser.add_argument("--pmai", default="pmai")
        parser.add_argument("--url", default="http://127.0.0.1:8001")
        parser.add_argument("--source-tokens", nargs="+", type=int, default=[7168, 126976, 256000])
        collect(parser.parse_args())
