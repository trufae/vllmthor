"""Compare complete bench_code.py runs with the same prefix and output budget."""

import argparse
import json
from pathlib import Path
from statistics import median


def summarize(run, clients):
    group = [r for r in run["rows"] if r["clients"] == clients]
    if not group or any(len(r["samples"]) != clients for r in group):
        raise ValueError(f"Missing or incomplete batches at {clients} clients")
    samples = [s for row in group for s in row["samples"]]
    seconds = sum(r["elapsed"] for r in group)
    drafts = sum(r["drafts"] for r in group)
    accepted = sum(r["accepted"] for r in group)
    cached = sum(r.get("cached_tokens", 0) for r in group)
    return {
        "n": len(samples),
        "decode": median(s["tps"] for s in samples),
        "wall": run["tokens"] * len(samples) / seconds,
        "bytes": sum(s["output_bytes"] for s in samples) / seconds,
        "ttft": 1000 * median(s["ttft"] for s in samples),
        "accepted": accepted / drafts if drafts else 0,
        "cached": cached / len(samples) if "cached_tokens" in group[0] else None,
    }


def compare(paths):
    reference = None
    for path in paths:
        run = json.loads(path.read_bytes())
        key = (run["tokens"], run.get("prefix_tokens"), run.get("prefix_sha256"))
        if reference is None:
            reference = key
        if key != reference:
            raise ValueError(f"{path} has a different prefix or output token count")
        single, batch = (summarize(run, c) for c in (1, 4))
        if single["n"] != batch["n"] or single["n"] % 8:
            raise ValueError(
                f"{path} needs all eight coding tasks at both client counts"
            )
        yield path.name, single, batch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    print(
        "run clients n decode_tok/s wall_tok/s wall_B/s ttft_ms accepted/draft cached/request"
    )
    for name, single, batch in compare(args.files):
        for clients, row in ((1, single), (4, batch)):
            cached = "-" if row["cached"] is None else f"{row['cached']:.0f}"
            print(
                f"{name} {clients} {row['n']} {row['decode']:.1f} {row['wall']:.1f}"
                f" {row['bytes']:.0f} {row['ttft']:.1f} {row['accepted']:.2f} {cached}"
            )
