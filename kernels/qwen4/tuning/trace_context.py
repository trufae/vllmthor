"""Summarize prefill and steady decode kernels in single-request Qwen4 traces."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import itertools
import json
from pathlib import Path
from statistics import median


def group(name):
    if "vllm::moe::topkGating" in name:
        return "Fused router selection"
    if "vllm::moe::moeSoftmax" in name or "vllm::moe::moeTopK" in name:
        return "Separate router softmax and top-k"
    if "_lookup_nvfp4_ple_embedding_kernel" in name or "ple_ngram" in name:
        return "PLE lookup and hashing"
    if "flashinferfused_moe" in name:
        return "NVFP4 experts"
    if "cutlass_3x_gemm_fp8" in name:
        return "CUTLASS FP8"
    if name in {"_skinny_fp8_block_kernel", "_thor_wide_fp8_kernel", "_split_k_sum_kernel"}:
        return "Small FP8 GEMMs and reductions"
    if "gdn_decode" in name:
        return "GDN decode"
    if name.startswith(
        (
            "chunk_gated_delta_rule",
            "chunk_fwd_kernel_o",
            "recompute_w_u_fwd",
            "merge_16x16_to_64x64",
            "chunk_scaled_dot_kkt",
            "_fused_post_conv",
            "_causal_conv1d_fwd",
        )
    ):
        return "GDN prefill and convolution"
    if name.startswith("_hc_"):
        return "Hyperconnection mixing and norm"
    if "per_token_group_quant" in name:
        return "Activation quantization"
    if name.startswith("_qsa_mqa_paged_"):
        return "QSA index scores"
    if name.startswith(("_qsa_sparse_paged_", "_qsa_merge_splitk_")):
        return "QSA sparse attention"
    if "qsa" in name:
        return "Other QSA"
    if "persistent_topk_kernel<512" in name or "gvr2" in name:
        return "Top-512 selection"
    if name in {"_screen_kernel", "_select_kernel", "_exact_kernel"}:
        return "Target head"
    if name == "_fp8_head_kernel":
        return "Draft screen"
    if name == "_topk_topp_kernel":
        return "Top-k and top-p"
    if "unified_attention" in name:
        return "Draft attention"
    return "Other"


def summarize(kernels):
    durations = Counter()
    for event in kernels:
        durations[group(event["name"])] += event["dur"]
    total = sum(durations.values())
    return {
        "summed_ms": round(total / 1000, 3),
        "percent": {k: round(v * 100 / total, 2) for k, v in durations.most_common()},
    }


def analyze(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        events = json.load(source)["traceEvents"]
    kernels = sorted(
        (e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"]
    )
    last_prefill = max(
        (
            i
            for i, e in enumerate(kernels)
            if e["name"] == "_qsa_mqa_paged_prefill_kernel"
        ),
        default=-1,
    )
    screens = [
        i
        for i, e in enumerate(kernels)
        if i > last_prefill and e["name"] == "_screen_kernel"
    ]
    steps = []
    decode = []
    for left, right in itertools.pairwise(screens):
        chunk = kernels[left:right]
        names = {e["name"] for e in chunk}
        if not {
            "_prepare_dflash_inputs_kernel",
            "_gather_draft_sampled_kernel",
        }.issubset(names):
            continue
        steps.append(kernels[right]["ts"] - kernels[left]["ts"])
        decode.extend(chunk)
    if not steps:
        raise ValueError(f"No complete screened DFlash2 steps in {path}")
    return {
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "steps": len(steps),
        "median_step_ms": round(median(steps) / 1000, 3),
        "prefill": summarize(kernels[: screens[0]]),
        "decode": summarize(decode),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({p.name: analyze(p) for p in args.traces}, indent=2))
