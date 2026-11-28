"""Recover ordered Humming projection timings from bounded Pocket Mai Nsight traces."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from statistics import mean


def visits(config):
    loop = config["loop_config"]
    first, end = loop["core_start"], loop["core_end"]
    return [*range(first), *(list(range(first, end)) * loop["num_passes"]), *range(end, config["num_hidden_layers"])]


def measure(path, config, graph):
    order = visits(config)
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""
            SELECT names.value, k.graphNodeId, k.end - k.start
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k JOIN StringIds AS names ON names.id=k.demangledName
            WHERE names.value LIKE 'void humming<%' ORDER BY k.start
        """).fetchall()
    count, remainder = divmod(len(rows), 2 * len(order))
    if remainder or not count:
        raise ValueError("The capture must contain complete forward passes")
    samples = {}
    for i, (signature, node, duration) in enumerate(rows):
        visit, projection = divmod(i % (2 * len(order)), 2)
        shape = re.search(r"Shape<([^>]+)>", signature)[1]
        _, n, k = map(int, re.findall(r"\d+", shape))
        if n != config["hidden_size"] or k != (config["hidden_size"], config["intermediate_size"])[projection]:
            raise ValueError("Unexpected projection shape or order")
        bits = int(re.findall(r"FloatingPointType<\(unsigned int\)(\d+)", signature)[1])
        if bits not in (4, 8):
            raise ValueError("Unrecognized expert weight type")
        slot = samples.setdefault((visit, projection), dict(visit=visit, layer=order[visit], bits=bits,
                                  projection=("gate_up", "down")[projection], graph_node=node, samples_us=[]))
        if slot["bits"] != bits or (graph and slot["graph_node"] != node):
            raise ValueError("Graph identity or weight type changed between steps")
        slot["samples_us"].append(duration / 1000)
    times = defaultdict(float)
    for slot in samples.values():
        times[f"{slot['bits']}bit_{slot['projection']}"] += sum(slot["samples_us"]) / 1000
    if graph and len({s["graph_node"] for s in samples.values()}) != len(samples):
        raise ValueError("Each decode projection must have a distinct graph node")
    return dict(forwards=count, sqlite_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                projection_ms={k: round(t, 4) for k, t in times.items()}, visits=list(samples.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "decode", "copy", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())["text_config"]
    decode = measure(args.decode, config, True)
    copy = measure(args.copy, config, False)
    gate = [r for r in decode["visits"] if r["bits"] == 4 and r["projection"] == "gate_up"]
    half = decode["forwards"] // 2
    if not half:
        raise ValueError("At least two decode blocks are needed to split the profile")
    selected = sorted(gate, key=lambda r: -mean(r["samples_us"][:half]))[:max(1, len(gate) // 4)]
    ids = {r["visit"] for r in selected}
    check = sorted(gate, key=lambda r: -mean(r["samples_us"][half:]))[:len(selected)]
    share = sum(sum(r["samples_us"][half:]) for r in selected) / sum(sum(r["samples_us"][half:]) for r in gate)
    report = dict(loop=config["loop_config"], decode=decode, copy=copy,
                  nvfp4_gate_split=dict(first_blocks=half, last_blocks=decode["forwards"]-half,
                                        visits_selected=sorted(ids), available=len(gate),
                                        repeated_in_last_top=len(ids & {r["visit"] for r in check}),
                                        fraction_of_last_gate_time=share))
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
