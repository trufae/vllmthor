"""Replay real edit-shaped input and independently check greedy tokens at source boundaries."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

from benchmark import post
from long_benchmark import tokenize
from pmai_benchmark import edit_source


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:8001")
    p.add_argument("--container", default="inkling-light")
    args = p.parse_args()
    with urllib.request.urlopen(args.url + "/health") as response:
        health = json.load(response)
    report = dict(health=health, cases=[])
    source = edit_source(16)
    fixture = ('Return only the complete TOML file, preserving formatting, with port = 9059 in '
               'relay.node_08. Leave every other setting unchanged.\n\n' + source)
    tokenizer = subprocess.Popen(["docker", "exec", "-i", "-e", "CUDA_VISIBLE_DEVICES=", args.container,
                                  "python3", "/work/light/experiments/corpus_tokenizer.py", health["revision"]],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        for name, prompt, cap in (("middle-edit", fixture, 512), ("short-cap", fixture, 39),
                                  ("no-source", "Name the capital of Japan in one word.", 24)):
            ids = tokenize(tokenizer, messages=[dict(role="user", content=prompt)])
            settings = dict(prompt=ids, unchecked=0, max_tokens=cap, chat=False)
            native = post(args.url + "/generate", dict(settings, sampler="native"))
            trial = post(args.url + "/generate", dict(settings, sampler="in_request"))
            tokens = trial["token_ids"]
            trace = trial["adaptive"]["source_trace"]
            positions = {0, len(tokens) - 1}
            for span in trace:
                start, matched = span["start"], span["matched"]
                positions.update([start, start + max(0, matched - 1)])
                if matched < span["proposed"]:
                    positions.update([start + matched, start + matched + 1])
                    break
                if len(positions) > 6:
                    break
            checks = []
            for i in sorted(positions):
                if 0 <= i < len(tokens):
                    one = post(args.url + "/generate", dict(prompt=ids + tokens[:i], unchecked=0, chat=False,
                                                           sampler="native", max_tokens=1))
                    checks.append(dict(position=i, emitted=tokens[i], fresh=one["token_ids"], same=one["token_ids"] == [tokens[i]]))
            row = dict(case=name, prompt_tokens=len(ids), prompt_digest=digest(ids), budget=cap,
                       native_digest=digest(native["token_ids"]), digest=digest(tokens), tokens=tokens,
                       native_finish=native["finish_reason"], finish=trial["finish_reason"],
                       same_output=tokens == native["token_ids"], within_budget=len(tokens) <= cap,
                       counters=trial["adaptive"], probes=checks)
            report["cases"].append(row)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(name, len(tokens), len(trace), sum(x["same"] for x in checks), "/", len(checks), flush=True)
    finally:
        tokenizer.stdin.close()
        tokenizer.stdout.close()
        tokenizer.wait()


if __name__ == "__main__":
    main()
