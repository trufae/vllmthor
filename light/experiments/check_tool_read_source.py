"""Replay patch copying from the exact file ranges previously seen by Pocket Mai."""

import _light_path

import argparse
import hashlib
import json
from pathlib import Path

from check_tool_source_spans import CASES, TEXT, THINKING, TOOL, controller, digest, replay
from experiments.runtime.tool_read_source import MAX_READ_CHARS, encoded_ranges, recent_ranges, unnumbered


def check_read_boundaries(call, response):
    text = "File: test.c, lines 1-1 of 1\n1: first"
    first = {**response, "content": text}
    second = {**response, "content": text.replace("first", "second")}
    other_tool = {**call, "tool_calls": [{**call["tool_calls"][0],
                  "function": {"name": "files_grep"}}]}
    assert recent_ranges([other_tool, first]) == []
    assert recent_ranges([call, {**first, "tool_call_id": "another-call"}]) == []
    assert recent_ranges([call, {"role": "user", "content": text}, first]) == []
    assert recent_ranges([call, first, second]) == ["first"]
    assert recent_ranges([call, first, call, second]) == ["first", "second"]
    large = {**first, "content": text + "x" * (MAX_READ_CHARS - len(text))}
    assert recent_ranges([call, large, call, second]) == ["second"]
    assert recent_ranges([call, first, call, {**large, "content": large["content"] + "x"}]) == ["first"]

    ids = list(range(100, 180))
    source = controller([], 32, "reads")
    source.read_seed = lambda: ([*ids[:40], TOOL, *ids[40:], TOOL], 2)
    source.observe([THINKING, *ids[:16]])
    assert not source.offer(100) and source.metrics["source_read_ranges"] == 0
    source.observe([TOOL, *ids[8:24]])
    assert not source.offer(16) and source.metrics["source_read_ranges"] == 0
    assert source.offer(100) == ids[24:40]  # Stops at the boundary between reads.
    source.observe([*ids[24:40], 999])
    assert source.metrics["source_read_offers"] == 1 and source.metrics["source_read_matched"] == 16
    source.observe([TEXT, *ids[:16]])
    assert not source.offer(100)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--tokenizer", type=Path, required=True)
    args = p.parse_args()
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    def encode_text(value):
        return tokenizer.encode(value, add_special_tokens=False).ids

    fixture = json.loads((args.results / "sdb-repair-read-ranges.json").read_text())
    messages = fixture["messages"]
    check_read_boundaries(*messages[:2])
    raw = [m["content"] for m in messages if m["role"] == "tool"]
    hashes = [hashlib.sha256(json.dumps([{"text": {"_0": s}}], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
              for s in raw]
    if hashes != fixture["read_result_sha256"] or len(raw) != 5:
        raise ValueError("Range results differ from the recorded Pocket Mai reads")
    source = json.loads((args.results / fixture["source"]).read_text())
    case, = [c for c in source["runs"] if c["task"] == fixture["task"] and c["parent"] == fixture["parent"]]
    recorded = {r["call_id"]: r["result_sha256"] for a in case["attempts"] for r in a["tool_records"]
                if r["name"] == "files_read_range" and r["error"] is False}
    if [recorded[m["tool_call_id"]] for m in messages if m["role"] == "tool"] != hashes:
        raise ValueError("Recorded file tool result IDs or hashes differ")
    clean = recent_ranges(messages)
    if clean != [unnumbered(s) for s in raw] or recent_ranges(messages[1:2]):
        raise ValueError("Tool-call attribution or parsing failed")
    assert unnumbered("File: x, lines 2-3 of 7\n2: x\n4: y") is None
    assert unnumbered("File: x, lines 1-3 of 3\n1: 9: keep\n2: \tline\n3: ") == "9: keep\n\tline\n"
    prompt = json.loads((args.results / "sdb-repair-prompt-ids.json").read_text())["prompt"]
    if digest(prompt) != fixture["prompt_sha256"]:
        raise ValueError("Rendered repair prompt differs")
    seeds = {}
    for name, texts in (("numbered", raw), ("unnumbered", clean),
                        ("numbered_json", [json.dumps(s, ensure_ascii=False)[1:-1] for s in raw])):
        ids = []
        for value in texts:
            ids.extend(encode_text(value))
            ids.append(TOOL)
        seeds[name] = ids
    seed, count = encoded_ranges(messages, encode_text, TOOL)
    seeds["unnumbered_json"] = seed
    result = dict(prompt_sha256=fixture["prompt_sha256"], read_results=hashes, read_ranges=count,
                  seed_tokens=len(seed)-count, cases={})
    files = [f"repair-history-{case}.json" for case in CASES]
    files.extend(f"tool-spans-32-open-{condition}-sdb.json" for condition in ("shared", "cold"))
    for name in files:
        run = json.loads((args.results / name).read_text())
        trace = run["trace"]
        if not run["condition_met"] or trace["prompt_sha256"] != digest(prompt) or digest(trace["output"]) != trace["output_sha256"]:
            raise ValueError(f"Invalid trace for {name}")
        limit = run["history"]["live_calls"][0]["max_tokens"]
        modes = {}
        for width in (32, 64):
            rows = {key: replay(ids, trace, limit, width, True, prompt_only=True) for key, ids in seeds.items()}
            rows["current_tool"] = replay(prompt, trace, limit, width, True)
            rows["reads_and_current_tool"] = replay(prompt, trace, limit, width, "reads", read_seed=lambda: (seed, count))
            modes[width] = rows
        result["cases"][name] = dict(output=trace["output_sha256"], cached=trace["cached_tokens"], widths=modes)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
