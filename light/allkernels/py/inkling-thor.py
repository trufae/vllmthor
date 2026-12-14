#!/usr/bin/env python3
"""Apply Inkling's Thor kernel compatibility fixes, then start vLLM."""

import importlib.util
import inspect
import os
from pathlib import Path
import shutil
import sys


def patch_vision_attention(source):
    # Inkling bypasses MMEncoderAttention and hard-codes FA3 outside SM100/SM120.
    # Its Hopper cubins cannot run on Thor. The DSpark draft already uses FA2.
    replacements = (
        (
            "version = 2 if current_platform.is_device_capability_family(120) else 3",
            "version = 3 if current_platform.is_device_capability_family(90) else 2",
        ),
        (
            "out = fa3(q, k, v, fa_version=3, **kwargs)",
            "out = fa3(q, k, v, fa_version=2, **kwargs)",
        ),
    )
    for original, replacement in replacements:
        if source.count(original) == 1:
            return source.replace(original, replacement, 1)
        if source.count(replacement) == 1:
            return source
    raise RuntimeError(
        "Cannot apply the Inkling Thor vision fix: unexpected vLLM source. "
        "Review this image's vision implementation before updating the patch."
    )


def check_vision_attention():
    import torch
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    # Exercise the BF16, 16-head, head-dim-64 vision path before model loading.
    # FA2 includes forward-compatible PTX, unlike Hopper's FA3 cubins.
    with torch.inference_mode():
        q, k, v = torch.randn(3, 24, 16, 64, device="cuda", dtype=torch.bfloat16)
        cu_seqlens = torch.tensor([0, 8, 24], device="cuda", dtype=torch.int32)
        out = flash_attn_varlen_func(
            q, k, v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=16,
            max_seqlen_k=16,
            softmax_scale=64**-0.5,
            causal=False,
            fa_version=2,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(out).all().item():
            raise RuntimeError("Inkling's Thor FA2 check returned non-finite values.")


def patch_conv_mix(source):
    # Native fused conv/mix is compiled for SM90a and SM10x only. Use the
    # existing short_conv + attn_res Triton path on Thor as well as SM12x.
    original = "if current_platform.is_device_capability_family(120):"
    replacement = (
        "if (current_platform.is_device_capability_family(110)\n"
        "                or current_platform.is_device_capability_family(120)):"
    )
    if source.count(replacement) == 1:
        return source
    if source.count(original) != 1:
        raise RuntimeError(
            "Cannot apply the Inkling Thor convolution fix: unexpected vLLM source. "
            "Review this image's conv_mix implementation before updating the patch."
        )
    return source.replace(original, replacement, 1)


def check_conv_mix():
    import torch
    from vllm.models.inkling2.nvidia.ops.conv_mix import conv_mix

    # Use Mini's actual hidden width and cover both BF16 normalized outputs
    # and the raw FP32 mixes used to pass messages between loop iterations.
    with torch.inference_mode():
        tokens, hidden, heads = 4, 2304, 8
        x = torch.ones(tokens, hidden, device="cuda", dtype=torch.bfloat16)
        weight = x.new_zeros(hidden, 4)
        cache = x.new_zeros(1, heads, tokens, hidden // heads)
        positions = torch.arange(tokens, device="cuda", dtype=torch.int64)
        table = torch.zeros(1, 1, device="cuda", dtype=torch.int32)
        seq_idx = torch.zeros(tokens, device="cuda", dtype=torch.int32)
        query_start = torch.zeros_like(seq_idx)
        conv_out = torch.empty_like(x)
        stack = x.new_zeros(1, tokens, hidden)
        queries = torch.zeros(1, hidden, device="cuda", dtype=torch.float32)
        for norm in (None, x.new_ones(1, hidden)):
            out = conv_mix(
                x, weight, cache, positions, table, seq_idx, positions, query_start,
                0, hidden // heads, conv_out, None, None, stack, None,
                queries, norm, 1e-6,
            )
            torch.cuda.synchronize()
            torch.testing.assert_close(
                conv_out, torch.full_like(x, 5**-0.5), atol=0, rtol=0,
            )
            if not torch.isfinite(out).all().item():
                raise RuntimeError("Inkling's Thor convolution check returned non-finite values.")


def patch_draft_cache(source):
    # The dedicated image also ships the native DSpark cache writer without
    # Thor kernels. Keep its FlashAttention metadata and use vLLM's Triton
    # writer, which preserves the cache strides and skips padded slots.
    original = (
        "        impl = cast(FlashAttentionImpl, self.attn.impl)\n"
        "        impl.do_kv_cache_update(self.attn, k, v, self.attn.kv_cache, slot_mapping)"
    )
    replacement = (
        "        from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (\n"
        "            triton_reshape_and_cache_flash,\n"
        "        )\n"
        "        key_cache, value_cache = self.attn.kv_cache.transpose(1, 2).split(\n"
        "            self.head_dim, dim=-1\n"
        "        )\n"
        "        triton_reshape_and_cache_flash(\n"
        "            k, v, key_cache, value_cache, slot_mapping,\n"
        "            self.attn.kv_cache_dtype, self.attn._k_scale, self.attn._v_scale,\n"
        "        )"
    )
    if source.count(replacement) == 1:
        return source
    if source.count(original) != 1:
        raise RuntimeError(
            "Cannot apply the Inkling Thor draft-cache fix: unexpected vLLM source. "
            "Review this image's DSpark implementation before updating the patch."
        )
    return source.replace(original, replacement, 1)


def check_draft_cache():
    import torch
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash,
    )

    with torch.inference_mode():
        # Match the draft's strided, interleaved K/V storage, and include a
        # padding slot that must leave the cache unchanged during graph replay.
        cache = torch.zeros(3, 8, 4, 256, device="cuda", dtype=torch.bfloat16)
        key_cache, value_cache = cache.transpose(1, 2).split(128, dim=-1)
        k, v = torch.randn(2, 3, 8, 128, device="cuda", dtype=torch.bfloat16)
        slots = torch.tensor([4, -1, 9], device="cuda", dtype=torch.int64)
        scale = torch.ones((), device="cuda", dtype=torch.float32)
        triton_reshape_and_cache_flash(
            k, v, key_cache, value_cache, slots, "bfloat16", scale, scale,
        )
        torch.cuda.synchronize()
        expected = torch.zeros_like(cache)
        expected_k, expected_v = expected.transpose(1, 2).split(128, dim=-1)
        for token, block, offset in ((0, 1, 0), (2, 2, 1)):
            expected_k[block, offset] = k[token]
            expected_v[block, offset] = v[token]
        torch.testing.assert_close(cache, expected, atol=0, rtol=0)


def thor_moe_align_block_size(topk_ids, block_size, num_experts, ignore_invalid_experts=False):
    """Fixed-shape PyTorch alignment for Inkling's local Humming expert rows."""
    import torch

    if not ignore_invalid_experts or block_size <= 0 or num_experts <= 0:
        raise ValueError("Thor alignment requires positive sizes and ignore_invalid_experts=True")
    count = topk_ids.numel()
    capacity = count + num_experts * (block_size - 1)
    if count < num_experts:
        capacity = min(count * block_size, capacity)
    if count == 0:
        empty = torch.empty(0, dtype=torch.int32, device=topk_ids.device)
        return empty, empty, torch.zeros(1, dtype=torch.int32, device=topk_ids.device)

    # Keep invalid routes in a separate bucket beyond the local experts.
    # Every output shape depends only on metadata, so graph capture needs no
    # CPU transfers or data-dependent allocations.
    flat = topk_ids.flatten().long()
    experts = torch.where((flat >= 0) & (flat < num_experts), flat, num_experts)
    counts = torch.zeros(num_experts + 1, dtype=torch.int32, device=flat.device)
    counts.scatter_add_(0, experts, torch.ones_like(experts, dtype=torch.int32))
    counts = counts[:num_experts]
    unpadded_starts = counts.cumsum(0, dtype=torch.int32) - counts
    padded_counts = ((counts + block_size - 1) // block_size) * block_size
    ends = padded_counts.cumsum(0, dtype=torch.int32)
    starts = ends - padded_counts
    sorted_rows = torch.argsort(experts, stable=True)
    slots = torch.arange(capacity, dtype=torch.int32, device=flat.device)
    slot_experts = torch.searchsorted(ends, slots, right=True, out_int32=True)
    safe_experts = slot_experts.clamp_max(num_experts - 1).long()
    rank = slots - starts[safe_experts]
    source = (unpadded_starts[safe_experts] + rank).clamp(0, count - 1).long()
    valid = (slot_experts < num_experts) & (rank < counts[safe_experts])
    sorted_ids = torch.where(valid, sorted_rows[source], count).to(torch.int32)
    block_experts = slot_experts[::block_size]
    expert_ids = torch.where(block_experts < num_experts, block_experts, -1)
    return sorted_ids, expert_ids, ends[-1:].clone()


def patch_moe_alignment(source, implementation="torch"):
    # Humming JITs its GEMMs for the active device, but Inkling's alignment
    # helper calls the image's precompiled _moe_C kernel without a launch check.
    # A failed launch leaves uninitialized row indices for the following GEMM.
    original = (
        "from vllm.model_executor.layers.fused_moe.moe_align_block_size import (\n"
        "    moe_align_block_size,\n"
        ")"
    )
    if implementation == "triton":
        replacement = "from .thor_alignment import moe_align_block_size"
    elif implementation == "torch":
        replacement = inspect.getsource(thor_moe_align_block_size) + (
            "\nmoe_align_block_size = thor_moe_align_block_size\n"
        )
    else:
        raise ValueError("INKLING_MOE_ALIGNMENT must be torch or triton")
    if source.count(replacement) == 1:
        return source
    if source.count(original) != 1:
        raise RuntimeError(
            "Cannot apply the Inkling Thor MoE alignment fix: unexpected vLLM source. "
            "Review this image's moe_sm90 implementation before updating the patch."
        )
    return source.replace(original, replacement, 1)


def check_alignment():
    import torch
    from vllm.models.inkling2.nvidia.ops.thor_alignment import moe_align_block_size

    with torch.inference_mode():
        ids = torch.arange(64, device="cuda", dtype=torch.int32).reshape(8, 8) % 13
        ids[0, :3] = -1
        ids[-1, -1] = 128
        for tokens in (ids, ids.repeat(5, 1)):
            expected = thor_moe_align_block_size(tokens, 64, 128, True)
            actual = moe_align_block_size(tokens, 64, 128, True)
            for got, want in zip(actual, expected):
                torch.testing.assert_close(got, want, atol=0, rtol=0)


def check_draft_int8():
    import torch
    from vllm.models.inkling2.nvidia.ops.gemv_q8 import gemv_q8, quantize_rows

    with torch.inference_mode():
        # Test both the LM-head and biased Markov-fold call contracts.
        weight = torch.linspace(-1, 1, 257 * 256, device="cuda").reshape(257, 256).bfloat16()
        q, scales = quantize_rows(weight, "int8")
        x = torch.linspace(-0.5, 0.5, 8 * 256, device="cuda").reshape(8, 256).bfloat16()
        bias = torch.linspace(-1, 1, 257, device="cuda").bfloat16()
        for b in (None, bias):
            actual = gemv_q8(x, q, scales, bias=b)
            expected = (x.float() @ q.float().T) * scales
            if b is not None:
                expected += b.float()
            torch.testing.assert_close(actual, expected.bfloat16(), atol=0.0625, rtol=0.01)


def check_moe():
    import torch
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import HummingExperts

    # Exercise alignment and both expert projections for each checkpoint
    # precision before loading the model. Synchronize each GEMM so errors
    # cannot be misreported at the next allocation, as in the original log.
    with torch.inference_mode():
        # Match Inkling's mlp_gate_softcap/mlp_up_softcap. The activation
        # kernel specializes division for these two values only.
        gate_cap, up_cap = 4.0, 25.0
        ids = torch.tensor([[0, 1], [2, 3]], device="cuda", dtype=torch.int32)
        x = torch.ones(2, 256, device="cuda", dtype=torch.bfloat16)
        route_weights = torch.ones(4, device="cuda", dtype=torch.float32)
        src2dst = torch.arange(4, device="cuda", dtype=torch.int32)
        for nvfp4 in (True, False):
            label = "NVFP4" if nvfp4 else "MXFP8"
            print(f"==> Checking Thor {label} expert alignment and GEMMs...", flush=True)
            weights = {}
            for name, n, k in (("w13", 512, 256), ("w2", 256, 256)):
                weights[name] = (
                    torch.zeros(
                        4, n, k // (2 if nvfp4 else 1), device="cuda",
                        dtype=torch.uint8 if nvfp4 else torch.float8_e4m3fn,
                    ),
                    torch.full(
                        (4, n, k // (16 if nvfp4 else 32)), 1 if nvfp4 else 127,
                        device="cuda", dtype=torch.float8_e4m3fn if nvfp4 else torch.uint8,
                    ),
                    torch.ones(4, device="cuda") if nvfp4 else None,
                )
            experts = HummingExperts(weights, ((512, 256), (256, 256)), nvfp4)
            gemm = experts._gemm

            def checked_gemm(*args):
                torch.cuda.synchronize()
                result = gemm(*args)
                torch.cuda.synchronize()
                return result

            experts._gemm = checked_gemm
            out = experts(x, ids, route_weights, src2dst, 4, gate_cap, up_cap)
            torch.cuda.synchronize()
            torch.testing.assert_close(out, torch.zeros_like(out), atol=0, rtol=0)


def main():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Inkling requires a CUDA GPU inside the container.")

    if torch.cuda.get_device_capability() == (11, 0):
        from inkling_kernels.draft import patch_draft_int8

        alignment = os.environ.get("INKLING_MOE_ALIGNMENT", "torch")
        draft = os.environ.get("INKLING2_DRAFT_QUANT", "off")
        if alignment not in ("torch", "triton"):
            raise ValueError("INKLING_MOE_ALIGNMENT must be torch or triton")
        if draft not in ("off", "int8"):
            raise ValueError("INKLING2_DRAFT_QUANT must be off or int8")
        if os.environ.get("INKLING2_DRAFT_QUANT_LAYERS", "0") not in ("0", "1"):
            raise ValueError("INKLING2_DRAFT_QUANT_LAYERS must be 0 or 1")
        spec = importlib.util.find_spec("vllm")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("Cannot locate the vLLM package for the Inkling Thor fix")
        model_dir = Path(spec.submodule_search_locations[0]) / "models/inkling2/nvidia"
        kernel_dir = Path(__file__).resolve().parent / "inkling_kernels"
        if alignment == "triton":
            shutil.copyfile(kernel_dir / "alignment.py", model_dir / "ops/thor_alignment.py")
        if draft == "int8":
            shutil.copyfile(kernel_dir / "gemv_q8.py", model_dir / "ops/gemv_q8.py")
        for path, patch in (
            (model_dir / "vision.py", patch_vision_attention),
            (model_dir / "ops/conv_mix.py", patch_conv_mix),
            (model_dir / "dspark.py", patch_draft_cache),
            (model_dir / "ops/moe_sm90.py", lambda s: patch_moe_alignment(s, alignment)),
        ):
            source = path.read_text(encoding="utf-8")
            patched = patch(source)
            if patched != source:
                path.write_text(patched, encoding="utf-8")
        if draft == "int8":
            path = model_dir / "dspark.py"
            path.write_text(patch_draft_int8(path.read_text(encoding="utf-8")), encoding="utf-8")
            check_draft_int8()
        if alignment == "triton":
            check_alignment()
        check_vision_attention()
        check_conv_mix()
        check_draft_cache()
        check_moe()
        print("==> Inkling Thor: vision, convolution, draft-cache, and MoE CUDA checks passed", flush=True)
        print(f"==> Inkling Thor: alignment={alignment}, draft={draft}, "
              f"draft layers={os.environ.get('INKLING2_DRAFT_QUANT_LAYERS', '0')}", flush=True)

    if sys.argv[1:] == ["--check-only"]:
        return

    os.execvp("vllm", ["vllm", "serve", *sys.argv[1:]])


if __name__ == "__main__":
    main()
