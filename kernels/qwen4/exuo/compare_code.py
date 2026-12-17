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


def compare(paths, *, workload=None):
    reference = None
    for path in paths:
        run = json.loads(path.read_bytes())
        key = (run["tokens"], run.get("prefix_tokens"), run.get("prefix_sha256"))
        if workload:
            prefix = 102400 if workload == "context" else 0
            if run["tokens"] != 192 or run.get("prefix_tokens", 0) != prefix:
                raise ValueError(f"{path} needs 192 outputs and {prefix} prefix tokens")
            if prefix and not run.get("prefix_sha256"):
                raise ValueError(f"{path} is missing the prefix hash")
        if reference is None:
            reference = key
        if key != reference:
            raise ValueError(f"{path} has a different prefix or output token count")
        single, batch = (summarize(run, c) for c in (1, 4))
        if single["n"] != batch["n"] or single["n"] % 8:
            raise ValueError(
                f"{path} needs all eight coding tasks at both client counts"
            )
        if workload == "context" and any(
            (stats["cached"] or 0) < 100000 for stats in (single, batch)
        ):
            raise ValueError(f"{path} has insufficient prefix reuse")
        yield path.name, single, batch


def workloads(directories):
    """Compare one full pass of each coding load plus 64 serial chat turns."""
    short = compare([d / "code.json" for d in directories], workload="code")
    long = compare([d / "context.json" for d in directories], workload="context")
    for directory, (_, s1, s4), (_, l1, l4) in zip(
        directories, short, long, strict=True
    ):
        # Wall throughput includes TTFT and batch overlap. Scale repeated
        # passes back to eight completions per setting so chat has equal weight
        # in a one-pass and a two-pass trial.
        fixed = sum(8 * 192 / row["wall"] for row in (s1, s4, l1, l4))
        exact = clipped = 0
        answers = 0.0
        for suite, count, mode in (
            ("coding", 16, "default"),
            ("qa", 16, "default"),
            ("extra", 32, "off"),
        ):
            path = directory / f"{suite}.json"
            rows = json.loads(path.read_bytes())
            if [r["case"] for r in rows] != list(range(count)) or any(
                r["mode"] != mode for r in rows
            ):
                raise ValueError(f"{path} needs {count} ordered cases in {mode} mode")
            exact += sum(r["exact"] for r in rows)
            clipped += sum(r["finish"] == "length" for r in rows)
            answers += sum(r["seconds"] for r in rows)
        yield dict(
            run=str(directory),
            short=s1["decode"],
            short4=s4["wall"],
            cached=l1["decode"],
            cached4=l4["wall"],
            exact=exact,
            clipped=clipped,
            answers_s=answers,
            mixed_s=fixed + answers,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument(
        "--workload",
        action="store_true",
        help="Rank run directories with code, context, coding, qa and extra JSON reports",
    )
    args = parser.parse_args()
    if args.workload:
        ranking = sorted(workloads(args.files), key=lambda r: r["mixed_s"])
        print("run short short4 cached cached4 exact/64 clipped answers_s mixed_s")
        for r in ranking:
            print(
                "{run} {short:.1f} {short4:.1f} {cached:.1f} {cached4:.1f} "
                "{exact} {clipped} {answers_s:.3f} {mixed_s:.3f}".format(**r)
            )
        raise SystemExit(0)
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
