"""Ask each sampler for eight tokens from its first recorded disagreement with stock."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from benchmark import post


def compare(url, stock, fitted):
    with urlopen(url + "/health", timeout=10) as stream:
        health = json.load(stream)
    span = fitted["light"]["fitted_span"]
    revision = health["revision"]
    if (health.get("fitted_span") != span or health.get("target_adapter") or
            stock["light"]["revision"] != revision or fitted["light"]["revision"] != revision):
        raise ValueError("Expected the measured fitted engine and the same frozen target")
    result = {}
    for name, prompt in stock["prompts"].items():
        ids = prompt["ids"]
        if ids != fitted["prompts"][name]["ids"]:
            raise ValueError("Fixed input token IDs differ")
        first = [next(r["token_ids"] for r in trial["records"] if r["prompt"] == name and r["repeat"] == 1)
                 for trial in (stock, fitted)]
        offset = next((i for i, (left, right) in enumerate(zip(*first, strict=True)) if left != right), None)
        if offset is None:
            result[name] = dict(identical=True)
            continue
        prefix = ids + first[0][:offset]
        rows = []
        for mode in ("native", "fitted", "fitted", "native"):
            reply = post(url + "/generate", dict(prompt=prefix, sampler=mode, max_tokens=8,
                                                 check_tokens=None, unchecked=0, ignore_eos=True))
            if reply["prompt_tokens"] != len(prefix) or len(reply["token_ids"]) != 8:
                raise ValueError("Incomplete same-prefix probe")
            rows.append(dict(sampler=mode, output_ids=reply["token_ids"], cached=reply["cached_prompt_tokens"],
                             elapsed_s=reply["elapsed_s"], fitted=reply.get("adaptive")))
        result[name] = dict(offset=offset, prefix_tokens=len(prefix),
                            prefix_sha256=hashlib.sha256(json.dumps(prefix).encode()).hexdigest(),
                            original_stock=first[0][offset:offset + 8], original_fitted=first[1][offset:offset + 8],
                            samples=rows)
    return dict(revision=revision, fitted_span=span, workloads=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("stock", type=Path)
    parser.add_argument("fitted", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    args = parser.parse_args()
    report = compare(args.url, json.loads(args.stock.read_bytes()), json.loads(args.fitted.read_bytes()))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
