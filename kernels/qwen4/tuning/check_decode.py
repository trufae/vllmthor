"""Check the Qwen4 Thor decode kernels against the pinned Mjolnir image."""

import argparse
from functools import partial

import torch
from bench_dflash2 import capture, measure
from mjolnir.qwen4exp.skinny_gemm import skinny_fp8_block_mm
from thor_decode import wide_fp8


def compare(name, old, new):
    pair = {"previous": capture(old), "candidate": capture(new)}
    print(name, measure(pair, iterations=32, rounds=13)["median_us"])


def check_wide(timing):
    for n in (9216, 12288):
        w = torch.randn((n, 2048), device="cuda", dtype=torch.bfloat16).to(
            torch.float8_e4m3fn
        )
        for rows in (1, 3, 4, 8, 12, 16):
            x = torch.randn((rows, 2048), device="cuda", dtype=torch.bfloat16)
            x[0, :128].zero_()
            for scale in (
                torch.rand(n // 128, 16, device="cuda"),
                torch.rand(16, n // 128, device="cuda").T,
            ):
                cfg = (64, 1, 3, 4) if n == 12288 and rows > 8 else (32, 1, 5, 4)
                ref = skinny_fp8_block_mm(x, w, scale, *cfg)
                out = wide_fp8(x, w, scale)
                torch.testing.assert_close(out, ref, rtol=0, atol=0)
                if timing and rows in (8, 16) and scale.is_contiguous():
                    compare(
                        f"FP8 rows={rows} n={n}",
                        partial(skinny_fp8_block_mm, x, w, scale, *cfg),
                        partial(wide_fp8, x, w, scale),
                    )
    print("All 24 wide FP8 projections match the original BF16 output.")


def check_experts(timing):
    """Compare like-for-like NVFP4 tiles with synthetic packed weights."""
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
    from flashinfer.fused_moe.cute_dsl.fused_moe import _cute_dsl_fused_moe_impl

    def packed(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda")

    def scale(*shape):
        return (torch.rand(shape, device="cuda") * 0.07 + 0.01).to(torch.float8_e4m3fn)

    def layout(m, k):
        return convert_sf_to_mma_layout(
            scale(256 * m, k // 16),
            m=m,
            k=k,
            num_groups=256,
            sf_vec_size=16,
        )

    alpha = torch.full((256,), 0.3, device="cuda")
    weights = [
        packed(256, 1024, 1024),
        layout(1024, 2048),
        alpha,
        torch.full((256,), 30.0, device="cuda"),
        packed(256, 2048, 256),
        layout(2048, 512),
        alpha / 30,
    ]
    for m in (1, 4, 8, 16, 24, 32):
        args = [
            packed(m, 1024),
            scale(m, 128, 1),
            torch.rand(m, 256, device="cuda").topk(8).indices.int(),
            torch.rand(m, 8, device="cuda").softmax(-1),
            *weights,
            256,
            8,
            256,
        ]

        def evaluate(tile, fused, args=args):
            return _cute_dsl_fused_moe_impl(
                *args,
                tile_size=tile,
                gemm1_mma_tiler_mn=(tile, 128),
                gemm2_mma_tiler_mn=(tile, 128),
                gemm1_cluster_shape_mn=(tile // 128, 1),
                gemm2_cluster_shape_mn=(tile // 128, 1),
                use_fused_finalize=fused,
            )

        # Isolate the matrix products from the atomic sums of expert contributions.
        ref = evaluate(128, False)
        torch.testing.assert_close(evaluate(256, False), ref, atol=0, rtol=0)
        for tile in (128, 256):
            result = evaluate(tile, True)
            error = (result.float() - ref.float()).norm() / ref.float().norm()
            print(
                f"{m} rows, {tile} tile, relative L2 with fused finalize {error.item():.6f}"
            )
            assert error < 0.01
        if timing:
            compare(
                f"NVFP4 rows={m}",
                partial(evaluate, 128, True),
                partial(evaluate, 256, True),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--time", action="store_true", help="Time interleaved CUDA graph replays"
    )
    args = parser.parse_args()
    torch.manual_seed(38)
    check_wide(args.time)
    check_experts(args.time)
