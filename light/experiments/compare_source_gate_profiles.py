"""Compare effective Humming tiles and timings for identical profiled source proposals."""

import argparse
import json
from pathlib import Path
import re


def parameters(name, template):
    return [tuple(map(int, re.findall(r"\)(\d+)", arg)))
            for arg in re.findall(template + r"<([^>]+)>", name)]


def profile(root, suffix):
    def read(stem):
        return json.loads((root / (stem + ".json")).read_text())

    stem = "sm110-copy-repeat" + suffix
    capture = read(stem + "-scores")
    gaps = read(stem + "-gaps")["copy"]
    rows = {}
    for score in capture["scores"]:
        phase = score["name"]
        source = (stem if suffix else "sm110-copy") + "-" + phase + "-kernels"
        report = read(source)
        interval = report["nvtx_range"]
        if report["capture"] != capture or interval != "light_score_" + phase:
            raise ValueError(f"{source} belongs to another capture or range")
        if not (score["same_cache_hits"] and score["same_leaders"]
                and score["matched"] == capture["proposed"]
                and score["leaders_sha256"] == capture["proposal_sha256"]):
            raise ValueError(f"{source} changed the verified span")
        projections = {}
        for kernel in report["kernels"]:
            name = kernel["name"]
            shapes = parameters(name, "Shape")
            if not name.startswith("void humming<") or shapes[:1] != [(0, 2304, 2304)]:
                continue
            weight = parameters(name, "FloatingPointType")[1]
            kind = {(4, 2, 1): "nvfp4", (8, 4, 3): "mxfp8"}[weight]
            if kind in projections:
                raise ValueError(f"Multiple {kind} gate/up specializations in {source}")
            projections[kind] = dict(block=shapes[1], warp=shapes[2], launches=kernel["launches"],
                                     exclusive_ms=kernel["exclusive_ms"])
        if set(projections) != {"nvfp4", "mxfp8"} or phase in rows:
            raise ValueError(f"Incomplete or duplicate range in {source}")
        if gaps[interval]["kernel_launches"] != report["kernel_launches"]:
            raise ValueError(f"Device intervals and kernel trace disagree for {source}")
        rows[phase] = dict(kernel_report=source + ".json", cached_tokens=score["cached_tokens"],
                           synchronized_ms=score["elapsed_ms"], kernels=report["kernel_launches"],
                           gpu_busy_ms=report["gpu_busy_ms"], gate_up=projections,
                           idle_before_submit_ms=gaps[interval]["idle_by_next_enqueue_ms"]["before_next_api"])
    return {k: capture[k] for k in ("prefix_tokens", "proposed", "prefix_sha256", "proposal_sha256")}, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    span, stock = profile(args.results, "")
    other_span, candidate = profile(args.results, "-tile")
    if span != other_span or stock.keys() != candidate.keys() or len(stock) != 3:
        raise ValueError("Expected three matching measurements of the same prefix and proposal")
    for phase, base in stock.items():
        changed = candidate[phase]
        if any(base[k] != changed[k] for k in ("cached_tokens", "kernels")):
            raise ValueError(f"Input or kernel counts differ for {phase}")
        for kind in ("nvfp4", "mxfp8"):
            a, b = (run["gate_up"][kind] for run in (base, changed))
            if a["launches"] != b["launches"] or (kind == "mxfp8" and
                    (a["block"], a["warp"]) != (b["block"], b["warp"])):
                raise ValueError(f"Unmatched {kind} dispatch for {phase}")
        if (base["gate_up"]["nvfp4"]["block"], changed["gate_up"]["nvfp4"]["block"]) != (
                (8, 256, 64), (8, 128, 64)):
            raise ValueError(f"Requested NVFP4 tile change absent in {phase}")
    args.output.write_text(json.dumps(dict(span=span, stock=stock, candidate=candidate), indent=2) + "\n")


if __name__ == "__main__":
    main()
