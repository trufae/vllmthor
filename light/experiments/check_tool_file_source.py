"""Measure reusable patch tokens in actual whole-file reads on aHolyC and Parla."""

import _light_path

import argparse
import gzip
import hashlib
from http.server import HTTPServer
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

from benchmark import post
from check_pmai_tool_budget import Replay
from check_tool_source_spans import TOOL, check_probe_health, replay
from compare_agent_replays import requests_for_attempt, server_calls
from patch_benchmark import run_pmai
from pmai_benchmark import agent_config
from pmai_shortlist_repair_benchmark import benchmark_payloads, digest, first_difference, recorded_trace
from experiments.runtime.tool_read_source import encoded_ranges, recent_ranges


def capture_file(args, server, case, record):
    repo = {"initializer": "aholyc", "markdown_fence": "parla"}[case["case"]]
    path = record["read_arguments"]["path"]
    if record["name"] != "files_read" or record["read_arguments"] != {"path": case["target"]}:
        raise ValueError("Expected the original direct whole-file read as the first action")
    data = subprocess.check_output(["git", "-C", args.repo_root / repo, "show", case["parent"] + ":" + path])
    server.calls, server.captured = [record], []
    with TemporaryDirectory(prefix="light-copy-file-") as temp:
        folder = Path(temp)
        target = folder / "workspace" / path
        target.parent.mkdir(parents=True)
        target.write_bytes(data)
        cfg = agent_config(f"http://127.0.0.1:{server.server_port}/v1", args.model, ["files_read", "files_patch"],
                           4096, parallel_tool_calls=False)
        (folder / "config.json").write_text(json.dumps(cfg))
        run = run_pmai(args, folder, case["attempts"][0]["prompt"], turns=3, tool_calls=2)
    if run["returncode"] or len(run["tool_records"]) != 1 or len(server.captured) != 2:
        raise ValueError("The Pocket Mai read did not complete")
    observed = run["tool_records"][0]
    if any(observed[k] != record[k] for k in ("call_id", "name", "error", "read_arguments", "result_sha256")):
        raise ValueError("The reproduced Pocket Mai tool result differs from the original")
    call, message = server.captured[-1]["messages"][-2:]
    # Light's ChatRequest normalizes text parts to one string before rendering.
    content, = message["content"]
    if content["type"] != "text":
        raise ValueError("Expected the text file representation")
    message = dict(message, content=content["text"])
    text = data.decode()
    if recent_ranges([call, message]) or recent_ranges([call, message], include_files=True) != [text]:
        raise ValueError("The candidate did not recover the exact pinned source")
    for changed in (dict(message, tool_call_id="other-call"), dict(message, content=message["content"]+"[Partial file]"),
                    dict(message, content=message["content"].replace('<file name="', '<file name="other-', 1))):
        if recent_ranges([call, changed], include_files=True):
            raise ValueError("A mismatched or partial file was indexed")
    return [call, message], text, dict(repo=repo, parent=case["parent"], path=path, bytes=len(data),
                                      file_sha256=hashlib.sha256(data).hexdigest(), tool_hash=record["result_sha256"])


def saved_requests(args, arms=("64-control", "64-copy-close")):
    path = args.results / "tool-file-source-traces.json.gz"
    if not args.logs:
        return json.loads(gzip.decompress(path.read_bytes()))
    corpus = dict(prompts={}, runs={})
    for arm in arms:
        name = "tool-spans-" + arm
        log_path = args.logs / (name + "-server.log")
        log = server_calls(log_path)
        cases = corpus["runs"][arm] = {}
        report = json.loads((args.results / ("native-" + name + "-edits.json")).read_text())
        for case in report["runs"]:
            attempt = case["attempts"][0]
            calls = requests_for_attempt(log, attempt)
            names = [t["name"] for t in attempt["tool_records"][:2]]
            if (names != ["files_read", "files_patch"] or len(calls or []) < 2
                    or any(c["finish_reason"] != "tool_calls" for c in calls[:2])):
                raise ValueError(f"Expected a whole-file read followed by a patch in {name}/{case['case']}")
            start = log[1][attempt["last_completion_id"]] - len(calls)
            rid = list(log[1])[start + 1]
            payload = benchmark_payloads(log_path, [rid])[rid]
            call = calls[1]
            trace = recorded_trace(payload, call, 2)
            corpus["prompts"][trace["prompt_sha256"]] = payload["prompt"]
            fields = ("prompt_tokens", "completion_tokens", "prompt_sha256", "output_sha256",
                      "handler_s", "max_tokens", "cached_tokens")
            cases[case["case"]] = dict(completion_id=rid, last_completion_id=attempt["last_completion_id"],
                request={k: call[k] for k in fields}, output=payload["output"], block_ends=payload["block_ends"])
    if args.save_traces:
        path.write_bytes(gzip.compress(json.dumps(corpus, separators=(",", ":")).encode(), mtime=0))
    return corpus


def probe_differences(args):
    expected = json.loads((args.results / "tool-spans-reads-close-after.json").read_text())
    check_probe_health(args.probe_url, expected)
    corpus = saved_requests(args, ("reads-open", "reads-files"))
    results = {}
    for name, a in corpus["runs"]["reads-open"].items():
        b = corpus["runs"]["reads-files"][name]
        key = a["request"]["prompt_sha256"]
        if key != b["request"]["prompt_sha256"] or a["request"]["cached_tokens"] != b["request"]["cached_tokens"]:
            raise ValueError("The original patches used different inputs or cache counts")
        diff = first_difference(a, b)
        probes = []
        if diff and all(v is not None for v in diff["next"]):
            pos = diff["common_tokens"]
            prefix = corpus["prompts"][key] + a["output"][:pos]
            for _ in range(2):
                token = post(args.probe_url + "/generate", dict(prompt=prefix, sampler="native", max_tokens=1,
                                                                 unchecked=0, ignore_eos=True))
                actual, = token["token_ids"]
                probes.append(dict(native=actual, cached=token["cached_prompt_tokens"],
                                   matches_open=actual == a["output"][pos], matches_files=actual == b["output"][pos],
                                   prefix_tokens=len(prefix), prefix_sha256=digest(prefix)))
        results[name] = dict(prompt=key, original_cache_hits=int(a["request"]["cached_tokens"]),
                             first_difference=diff, native_probes=probes)
    return dict(engine="tool-spans-reads-close-after.json", revision=expected["revision"], cases=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--logs", type=Path, help="Read raw launch logs instead of the archived token traces")
    p.add_argument("--save-traces", action="store_true", help="Archive the four verified calls from --logs")
    p.add_argument("--probe-url", help="After the closing control, probe the first differing live patch ID twice")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--repo-root", type=Path, default=Path.home() / "prg")
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--pmai", default="pmai")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--timeout", type=int, default=30)
    args = p.parse_args()
    if args.save_traces and not args.logs:
        p.error("--save-traces requires --logs")
    if args.probe_url:
        if not args.logs or args.save_traces:
            p.error("--probe-url requires --logs and uses the live patch requests")
        args.output.write_text(json.dumps(probe_differences(args), indent=2) + "\n")
        return
    if not args.tokenizer:
        p.error("The file-read replay requires --tokenizer")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer))
    corpus = saved_requests(args)
    result = dict(pmai=subprocess.check_output([args.pmai, "--version"], text=True).strip(), runs={})
    graph_source = "tool-spans-comparison.json"
    graphs = json.loads((args.results / graph_source).read_text())["64-copy-close"]["target_graphs"]
    result["graph_control"] = dict(source=graph_source, arm="64-copy-close", shape_ms=graphs)
    with HTTPServer(("127.0.0.1", 0), Replay) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            for arm in ("64-control", "64-copy-close"):
                name = "tool-spans-" + arm
                source = args.results / ("native-" + name + "-edits.json")
                cases = result["runs"][source.name] = {}
                for case in json.loads(source.read_text())["runs"]:
                    attempt = case["attempts"][0]
                    messages, text, details = capture_file(args, server, case, attempt["tool_records"][0])
                    seed, count = encoded_ranges(messages, lambda s: tok.encode(s, add_special_tokens=False).ids,
                                                 TOOL, include_files=True)
                    sample = corpus["runs"][arm][case["case"]]
                    if sample["last_completion_id"] != attempt["last_completion_id"]:
                        raise ValueError("The archived model call belongs to a different Pocket Mai edit")
                    call = sample["request"]
                    payload = dict(prompt=corpus["prompts"][call["prompt_sha256"]],
                                   output=sample["output"], block_ends=sample["block_ends"])
                    trace = recorded_trace(payload, call, 2)
                    if text not in tok.decode(payload["prompt"], skip_special_tokens=False) or count != 1:
                        raise ValueError("The live model prompt did not include the reproduced file")
                    limit = int(call["max_tokens"])
                    widths = {}
                    for width in (32, 64):
                        widths[width] = dict(current_tool=replay(payload["prompt"], trace, limit, width, "mixed"),
                            file_and_current_tool=replay(payload["prompt"], trace, limit, width, "reads",
                                                         read_seed=lambda: (seed, count)))
                    cases[case["case"]] = dict(**details, provider_call=2, prompt=trace["prompt_sha256"],
                        output=trace["output_sha256"], output_tokens=len(trace["output"]),
                        input_cache_hits=trace["cached_tokens"], seed_tokens=len(seed)-count, widths=widths)
                    if arm == "64-control":
                        # Original tool blocks in this capture used the eight-row graph.
                        base, trial = widths[64]["current_tool"], widths[64]["file_and_current_tool"]
                        covered = trial["recorded_blocks_fully_covered"] - base["recorded_blocks_fully_covered"]
                        short = trial["offers_16"] - base["offers_16"]
                        wide = trial["offers"] - base["offers"] - short
                        saved = covered*graphs["8"]["median_ms"] - short*graphs["17"]["median_ms"] - wide*graphs["65"]["median_ms"]
                        cases[case["case"]]["graph_estimate"] = dict(additional_original_blocks_covered=covered,
                            additional_17_row_offers=short, additional_65_row_offers=wide,
                            projected_reduction_ms=round(saved, 2))
        finally:
            server.shutdown()
            thread.join()
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
