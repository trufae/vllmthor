#!/usr/bin/env python3
"""Read-only comparison of a running Thor DFlash2 server, local fixes and Triton cache."""

import argparse
from collections import Counter
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
from urllib.error import URLError
from urllib.request import urlopen


ARCHIVE = Path(__file__).resolve().parents[1]
ROOT = ARCHIVE.parents[1]
FIXES = ROOT / "kernel/fixes"

# Only collect specific optimization settings and recognizable startup events.
# Raw container logs and arbitrary environment variables can contain user data.
SETTINGS = """
QWEN4_PTX_OVERRIDES QWEN4_PY_OVERRIDES QWEN4EXP_DFLASH2 VLLM_THOR_DRAFT_CG_MIN_BATCH
MJOLNIR_DFLASH2_CANDIDATE_HEAD MJOLNIR_SKIP_TARGET_DRAFT_METADATA MJOLNIR_ADAPTIVE_VERIFY
VLLM_MOE_SKIP_PADDING QWEN4EXP_LM_HEAD_SCREENED QWEN4EXP_LM_HEAD_SCREEN_STATS
QWEN4EXP_SIDE_FP8 QWEN4EXP_SIDE_FP8_SKIP QWEN4EXP_HC_FP8 MJOLNIR_MXFP8_TACTIC
QWEN4EXP_SKINNY_GEMM TRITON_CACHE_DIR QWEN4_THOR_LONG
""".split()
EVENTS = (
    r"Thor prefix checkpoints retained at aligned prefill boundaries",
    r"Thor fused HC prefill active, FP8 down and BF16 gate",
    r"Thor FP8 wide projections active",
    r"Qwen4 Thor tuning applied to mjolnir/dflash2_head\.py",
    r"Qwen4 Thor tuning applied to vllm/models/qwen4_exp/nvidia/ops/qsa_indexer\.py",
    r"Qwen4 Thor tuning applied to mjolnir/qwen4exp/screened_head\.py",
    r"Qwen4 Thor tuning applied to mjolnir/qwen4exp/skinny_gemm\.py",
    r"Thor DFlash2 FP8 draft MLP enabled for \d+ projections",
    r"Thor DFlash2 draft attention TRITON_ATTN, tensor descriptors off",
    r"Thor DFlash2 fused verification policy active",
    r"Thor compact draft reuses target FP8 rows",
    r"Unexpected draft MLP layout, retaining BF16",
    r"Qwen4 Thor tuning skipped",
    r"GDN spec decode kernel: (?:cuda|triton)",
    r"FlashInferCuteDSLExperts \[w=nvfp4, a=nvfp4\]",
    r"QWEN4_EXP_QSA_TRITON \[kv_cache=\w+\]",
    r"Qwen4ExpPLEFp8EmbeddingMethod, weight_dtype=torch\.\w+, weight_device=cuda:\d+, pinned=\w+",
    r"QWEN4EXP_SKINNY_GEMM: hc_down \d+, hc_up \d+(?:, shared \d+, side \d+)?",
    r"\[screened-head\] lm_head \d+ x \d+: FP8 screen ready",
    r"Mjolnir dflash2 candidates: self-check overlap [\d.]+, value diff [\d.]+; left as is",
    r"Mjolnir dflash2 candidates: (?:fp8|vt) shortlist \d+ x \d+ e4m3 "
    r"\(\+[\d.]+ GiB\), top-\d+ of \d+ rescored (?:in fp32 )?from the bf16 head; "
    r"self-check overlap [\d.]+, value diff [\d.e+-]+",
    r"MJOLNIR_ADAPTIVE_VERIFY: on \(K=\d+, theta T=0 [\d.]+, T>0 [\d.]+\)",
    r"Capturing CUDA graphs \(FULL\):\s*100%",
    r"Capturing dflash2 CUDA graphs \(FULL\):\s*100%",
    r"GPU KV cache size: [\d,]+ tokens",
)


def docker(*args):
    return subprocess.check_output(["docker", *args], stderr=subprocess.STDOUT, text=True)


def log_evidence(container, started):
    until = datetime.fromisoformat(started[:19]) + timedelta(minutes=15)
    startup = docker("logs", "--until", until.isoformat() + "Z", container)
    tail = docker("logs", "--tail", "500", container)
    stats = re.findall(r"\[screened-head\] stats \d+s calls/rows: all=\d+/\d+ "
                       r"screened=\d+/\d+ full=\d+/\d+", tail)
    return {
        "startup": [m[0] for pattern in EVENTS if (m := re.search(pattern, startup))],
        "latest_target_screen_stats": stats[-1] if stats else None,
    }


def compare_sources(container):
    files = sorted(p.relative_to(FIXES) for p in FIXES.rglob("*.py"))
    installed = docker("exec", container, "python3", "-S", "-c", """
from pathlib import Path
import hashlib, json, sys, sysconfig
base = Path(sysconfig.get_path('purelib'))
print(json.dumps({f: hashlib.sha256((base / f).read_bytes()).hexdigest()
                  for f in sys.argv[1:] if (base / f).is_file()}))
""", *files)
    remote = json.loads(installed)
    return {
        str(f): {
            "installed": remote.get(str(f)),
            "matches_fix": remote.get(str(f)) == hashlib.sha256((FIXES / f).read_bytes()).hexdigest(),
        } for f in files
    }


def cache_summary(cache):
    # Reuse the hook's exact match rule without installing Triton hooks on the host.
    previous = os.environ.pop("QWEN4_PTX_OVERRIDES", None)
    try:
        key = runpy.run_path(str(ARCHIVE / "hook/sitecustomize.py"))["override_path"]
    finally:
        if previous is not None:
            os.environ["QWEN4_PTX_OVERRIDES"] = previous
    overrides = {Path(p.parent.name) / p.name for p in (ARCHIVE / "overrides").rglob("*.ptx")}
    override_names = {p.name for p in overrides}
    light = {p.parent.name for p in (ROOT / "kernel/qwen4-light/ptx/triton").rglob("*.ptx")}
    names, dtypes, hits = Counter(), Counter(), set()
    for path in cache.glob("*/*.ptx"):
        try:
            if path.stem == "_qsa_mqa_paged_uniform_kernel":
                ir = path.with_suffix(".ttir").read_text()
                dtype = re.search(r"%k_cache_ptr: !tt.ptr<([^>]+)>", ir)
                if dtype:
                    dtypes[dtype[1]] += 1
            if path.stem in light:
                names[path.stem] += 1
            if path.name in override_names:
                meta = json.loads(path.with_suffix(".json").read_text())
                k = key(path.read_text(), meta)
                if k in overrides:
                    hits.add(str(k))
        except (FileNotFoundError, json.JSONDecodeError):
            continue  # Concurrent JIT
    return {"archive_symbols": len(light), "cached_variants_by_symbol": dict(sorted(names.items())),
            "qsa_index_key_dtypes": dict(dtypes), "compatible_override_keys": sorted(hits),
            "override_count": len(overrides)}


def acceptance(lines):
    counts, by_position = Counter(), Counter()
    for line in lines:
        m = re.match(r'^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens|'
                     r'accepted_tokens_per_pos)_total\{([^}]*)\}\s+(\S+)', line)
        if m:
            pos = re.search(r'position="(\d+)"', m[2])
            if m[1] == "accepted_tokens_per_pos":
                if pos:
                    by_position[int(pos[1]) + 1] += int(float(m[3]))
            else:
                counts[m[1]] += int(float(m[3]))
    drafts = counts["drafts"]
    if not drafts:
        return dict(counts)
    return {
        **counts,
        "accepted_per_draft": counts["accepted_tokens"] / drafts,
        "accepted_by_position": dict(sorted(by_position.items())),
        "marginal_acceptance": {i: by_position[i] / drafts for i in sorted(by_position)},
    }


def prefix_usage(lines):
    tokens = Counter()
    for line in lines:
        match = re.match(r'^vllm:prefix_cache_(queries|hits)_total\{[^}]*\}\s+(\S+)', line)
        if match:
            tokens[match[1]] += int(float(match[2]))
    if "queries" not in tokens or "hits" not in tokens:
        return None
    return {
        "queried_tokens": tokens["queries"], "reused_tokens": tokens["hits"],
        "fraction": tokens["hits"] / tokens["queries"] if tokens["queries"] else None,
    }


def report(container, url):
    info = json.loads(docker("inspect", "--type", "container", container))[0]
    cmd = info["Config"]["Cmd"]
    env = dict(s.split("=", 1) for s in info["Config"]["Env"] if "=" in s)
    mounts = {m["Destination"]: m["Source"] for m in info["Mounts"]}
    if "/recipe" not in mounts or not info["State"]["Running"]:
        raise ValueError(f"{container} must be a running Mjolnir recipe container")
    url = url or "http://127.0.0.1:" + cmd[cmd.index("--port") + 1]
    result = {
        "image_id": info["Image"], "started": info["State"]["StartedAt"],
        "recipe": Path(mounts["/recipe"]).name,
        "requested_tuning": cmd[1] if cmd[0] == "/opt/thor_dflash2.py" else "stock",
        "max_model_len": int(cmd[cmd.index("--max-model-len") + 1]),
        "max_num_seqs": int(cmd[cmd.index("--max-num-seqs") + 1]),
        "mount_destinations": sorted(mounts),
        "optimization_env": {k: env[k] for k in SETTINGS if k in env},
        "sources": compare_sources(info["Id"]),
        **log_evidence(info["Id"], info["State"]["StartedAt"]),
    }
    try:
        with urlopen(url.rstrip("/") + "/metrics", timeout=5) as response:
            lines = response.read().decode().splitlines()
            result["speculation_since_start"] = acceptance(lines)
            result["prefix_since_start"] = prefix_usage(lines)
    except (URLError, TimeoutError):
        result["speculation_since_start"] = None
        result["prefix_since_start"] = None
    if env.get("TRITON_CACHE_DIR") == "/cache/triton" and "/cache" in mounts:
        cache = Path(mounts["/cache"]) / "triton"
        if cache.is_dir():
            result["cache_not_launch_trace"] = cache_summary(cache)
    return result


def summarize(result):
    print(f"{result['recipe']}  {result['max_model_len']:,} tokens  {result['max_num_seqs']} slots"
          f"  requested tuning={result['requested_tuning']}")
    fixes = result["sources"]
    print(f"Legacy Python fixes matching installed files: {sum(v['matches_fix'] for v in fixes.values())}/{len(fixes)}")
    print("QWEN4_PTX_OVERRIDES:", result["optimization_env"].get("QWEN4_PTX_OVERRIDES", "unset"))
    cache = result.get("cache_not_launch_trace")
    if cache:
        print(f"Shared Triton cache (includes older runs and warmup): "
              f"{len(cache['compatible_override_keys'])}/{cache['override_count']} PTX override keys, "
              f"{len(cache['cached_variants_by_symbol'])}/{cache['archive_symbols']} archived kernel names")
        print("Cached QSA index key types:", cache["qsa_index_key_dtypes"])
    for event in result["startup"]:
        if "dflash2 candidates: self-check" in event:
            print("  Full draft projection after failed", event.split("candidates: ")[1].split(";")[0])
        else:
            print("  " + event)
    print(result["latest_target_screen_stats"] or "No recent target head usage counters in logs.")
    prefix = result.get("prefix_since_start")
    if prefix and prefix["queried_tokens"]:
        print(f"Prefix cache since startup reused {prefix['reused_tokens']:,} of "
              f"{prefix['queried_tokens']:,} queried tokens ({prefix['fraction']:.1%})")
    else:
        print("No prefix cache queries reported yet.")
    stats = result["speculation_since_start"]
    if stats and stats.get("drafts"):
        print(f"{stats['drafts']:,} drafts since startup, {stats['accepted_per_draft']:.3f} accepted tokens/draft")
        print("Accepted per position:", " ".join(f"{p:.2%}" for p in stats["marginal_acceptance"].values()))
    else:
        print("No draft metrics available yet.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", default="qwen4-vllm")
    parser.add_argument("--url", help="Server root URL. Default uses the container's --port.")
    parser.add_argument("--summary", action="store_true", help="Show a concise report instead of JSON.")
    args = parser.parse_args()
    try:
        result = report(args.container, args.url)
    except subprocess.CalledProcessError as e:
        parser.error(e.output.strip())
    except ValueError as e:
        parser.error(str(e))
    if args.summary:
        summarize(result)
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
