"""Install the measured Thor changes in the disposable Mjolnir container only."""

from hashlib import sha256
import os
from pathlib import Path
import sys
import sysconfig
import tempfile


SIDE = "mjolnir/qwen4exp/skinny_gemm.py"
HEAD = "mjolnir/dflash2_head.py"
SCREEN = "mjolnir/qwen4exp/screened_head.py"
INDEXER = "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"
HC = "vllm/models/qwen4_exp/nvidia/hyperconnection.py"
HC_OPS = "vllm/models/qwen4_exp/nvidia/ops/hc.py"
HC_OPS_SHA = "f784b61ee19acaca620d4bd2b008d4dadd4be4f954f0ee2d8a01bf64e33c1fe1"
RUNNER = "vllm/v1/worker/gpu/model_runner.py"
STATES = "vllm/v1/worker/gpu/sample/states.py"
DRAFT_ATTN = "vllm/v1/attention/backends/triton_attn.py"
DRAFT_ATTN_SHA = "f24fc19fe3c731fc1cecff1f76b9d2c178a96920b08557aca31847f328f28011"
STATES_SHA = "59099c6053c45b8299235eb4777a6427920cc5ca38ab3bedcc44fc6da85e83b4"
DIGESTS = {
    HC: "986dd7497eae366bc703db4bcbcfe1b6fd4a061a979d0eca89b70889dcfe768b",
    RUNNER: "5bf579a34d72d60d3852ce8283807f7c9e80abeac0e2c7e32e7e44ec89caace8",
    SIDE: "1d6dd5ad2f868e7f7330dc3ed969c745244a01c1850fec70dd8309a89ba43db3",
    HEAD: "2f0dbf1e9fac6cbb0c0fa4651b2c348f332a680cb03d746bfd04e64b4aa160c1",
    SCREEN: "61c9612270bd5213f63c7e5887a48a045bd64552c646f1ad4e459a1e2708c0e6",
    INDEXER: "f964ed5091f916ea3a8d3652db4b4c92f69d300f6a033408284e742a034c8679",
}


def transform(source, module, budget="512", *, latin=False, compact=False, decode=False):
    if sha256(source).hexdigest() != DIGESTS[module]:
        raise ValueError(f"unrecognized {module}")
    text = source.decode()
    if module == HEAD:
        # Match the BF16 full-head projection's operand and output dtypes.
        # Leave the FP32/FP16 paths and the upstream self-check untouched.
        replacements = (
            ("        exact = torch.bmm(rows.float(), h.float().unsqueeze(-1)).squeeze(-1)  # [M, width] fp32",
             """        if h.dtype == torch.bfloat16 and self.lp.head_dtype in (None, h.dtype):
            exact = torch.bmm(h[:, None, :], rows.transpose(1, 2))[:, 0]
        else:
            exact = torch.bmm(rows.float(), h.float().unsqueeze(-1)).squeeze(-1)"""),
            ("rescored in fp32 from ", "rescored from "),
        )
        if latin:
            # Install on the draft object only after its candidate self-check.
            replacements += (
                ("    draft.compute_candidates = head",
                 "    from .thor_latin import install_draft_mlp\n"
                 "    install_draft_mlp(draft)\n"
                 "    draft.compute_candidates = head"),
            )
    elif module == HC:
        replacements = ((
            "        hidden_states, xn = hc_combine_norm(",
            """        if hidden_states.shape[0] >= 512:
            from mjolnir.thor_prefill import try_prefill
            result = try_prefill(self, hidden_states, prev_block_output, prev_injection)
            if result is not None:
                return result
        hidden_states, xn = hc_combine_norm(""",
        ),)
    elif module == RUNNER:
        replacements = ((
            "    idx = input_batch.idx_mapping[:n].long()",
            """    from mjolnir.thor_verify import try_policy
    if try_policy(runner, input_batch, draft_tokens, st["policyL"], _AVW_TH0, _AVW_TH1):
        return
    idx = input_batch.idx_mapping[:n].long()""",
        ),)
    elif module == SIDE:
        # (M ceiling, N tile, K splits, stages, warps), measured per (N, K).
        # The existing dispatch falls back to CUTLASS above the final M ceiling.
        replacements = (
            ('KINDS = ("hc_down", "hc_up", "shared")',
             'KINDS = ("hc_down", "hc_up", "shared", "side")'),
            ('    "shared": re.compile(',
             r"""    "side": re.compile(_NOT_MTP + r"layers\.\d+\.(linear_attn\.(in_proj_qkvz|out_proj)|self_attn\.(qkv_proj|o_proj))$"),
    "shared": re.compile("""),
            ("    # shared expert gate_up / down",
             """    (2048, 4096): ((8, 64, 1, 3, 4), (16, 128, 1, 3, 4)),
    (12288, 2048): ((8, 32, 1, 5, 4), (16, 64, 1, 3, 4)),
    (9216, 2048): ((16, 32, 1, 5, 4),),"""),
            ("(8, 64, 2, 3, 4), (16, 64, 8, 3, 4), (32, 64, 2, 3, 4)",
             "(16, 64, 4, 3, 4)"),
        )
        if decode:
            replacements += ((
                "    per, split_k = split_k_blocks(k, split_k)",
                """    if (1 <= m <= 16 and k == 2048 and n in (9216, 12288) and split_k == 1
            and weight.is_contiguous() and x.is_contiguous() and weight_scale.shape == (n // 128, 16)):
        from mjolnir.thor_decode import wide_fp8
        return wide_fp8(x, weight, weight_scale)
    per, split_k = split_k_blocks(k, split_k)""",
            ),)
    elif module == SCREEN:
        # A min_tokens processor can only remove its stop IDs. Certifying
        # k + count raw logits therefore covers every post-mask top-k token.
        # Keep the actual vLLM processor and all other exclusion rules intact.
        # The masked projection check saw rounding differences at width 32.
        # Cap only the new masked path at the validated top-20 + 2 shape.
        replacements = (
            ("        stats = _STATS is not None",
             """        if not hasattr(self, "screen_stop_count"):
            self.screen_stop_count = np.zeros_like(self.needs_logits_processing, dtype=np.int32)
        stop_count = 0
        stats = _STATS is not None"""),
            ("            if flagged and stats:",
             """            if flagged:
                if (not uses_processors and type(processor).__name__ == "LogitBiasState"
                        and not sampling_params.logit_bias and not sampling_params.allowed_token_ids
                        and sampling_params.min_tokens > 0 and sampling_params.structured_outputs is None):
                    stop_count = len(sampling_params.all_stop_token_ids)
                else:
                    stop_count = 0
            if flagged and stats:"""),
            ("        self.uses_logits_processors[req_idx] = uses_processors",
             "        self.screen_stop_count[req_idx] = stop_count\n"
             "        self.uses_logits_processors[req_idx] = uses_processors"),
            ("        if np.any(uses):",
             """        extra = 0
        if np.any(uses) and hasattr(sampler, "screen_stop_count"):
            counts = sampler.screen_stop_count[idx_mapping_np][uses]
            if counts.min() > 0:
                extra = int(counts.max())
        if np.any(uses) and not extra:"""),
            ("            return self.min_top_k, None",
             """            if extra and self.min_top_k + extra > min(22, self.max_top_k):
                return None, "min_tokens_over_max"
            return self.min_top_k + extra, None"""),
            ("        return max(top_k, self.min_top_k), None",
             """        required = max(top_k, self.min_top_k) + extra
        if extra and required > min(22, self.max_top_k):
            return None, "min_tokens_over_max"
        return required, None"""),
        )
    else:
        # Reuse the live-tile loop from kernel/fixes. Grid Y is the tile stride.
        # Keep the new image's storage, attention and top-k implementations.
        replacements = (
            ("tile_start = tl.program_id(1) * TILES_PER_PROG", "tile_start = tl.program_id(1)"),
            ("tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(max_visible, BLOCK_N))",
             "tl.cdiv(max_visible, BLOCK_N)"),
            ("tl.range(tile_start, tile_end, num_stages=STAGES)",
             "tl.range(tile_start, tile_end, tl.num_programs(1), num_stages=STAGES)"),
            ("    grid = (\n        num_requests,\n        triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),",
             "    grid = (\n        num_requests,\n"
             f"        min(triton.cdiv(columns, _DECODE_BLOCK_N), max(1, {budget} // num_requests)),"),
        )
    if compact:
        from thor_latin import compact_edits

        replacements += compact_edits(module)
    for before, after in replacements:
        if text.count(before) != 1:
            raise ValueError(f"unexpected match count in {module} for {before!r}")
        text = text.replace(before, after)
    compile(text, module, "exec")
    return text


def profile_config(args, mode):
    """Keep the original recipe read-only and preserve the remaining draft settings."""
    i = args.index("--config") + 1
    recipe = Path(args[i]).read_text()
    if os.environ.get("QWEN4_EXUO") == "1":
        import thor_exuo

        recipe = thor_exuo.recipe(recipe)
    if mode == "batch":
        original, new = "  num_speculative_tokens: 7\n", "  num_speculative_tokens: 3\n"
    else:
        original, new = "  attention_backend: FLASHINFER\n", "  attention_backend: TRITON_ATTN\n"
    if recipe.count(original) != 1:
        raise ValueError("unexpected DFlash2 recipe")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as config:
        config.write(recipe.replace(original, new))
    args[i] = config.name


def main():
    if not Path("/.dockerenv").is_file() or sys.argv[1:3] not in (
        ["balanced", "serve"], ["batch", "serve"], ["latin", "serve"],
        ["wide", "serve"], ["compact", "serve"]
    ):
        sys.exit("Use run-qwen4-good.sh to start the disposable Thor container.")
    mode, args = sys.argv[1], sys.argv[2:]
    modules = (HEAD, INDEXER, SCREEN, SIDE)
    base = Path(sysconfig.get_path("purelib"))
    try:
        # Verify all sources before writing any. The shell launcher always uses --rm.
        fp8_draft = mode in ("wide", "latin", "compact")
        trimmed = mode in ("latin", "compact")
        long_context = mode == "latin" and os.environ.get("QWEN4_THOR_LONG") == "1"
        if long_context:
            modules += (HC,)
            if sha256((base / HC_OPS).read_bytes()).hexdigest() != HC_OPS_SHA:
                raise ValueError(f"unrecognized {HC_OPS}")
        if trimmed:
            modules += (RUNNER,)
            if sha256((base / DRAFT_ATTN).read_bytes()).hexdigest() != DRAFT_ATTN_SHA:
                raise ValueError(f"unrecognized {DRAFT_ATTN}")
        if mode == "compact" and sha256((base / STATES).read_bytes()).hexdigest() != STATES_SHA:
            raise ValueError(f"unrecognized {STATES}")
        updates = {
            name: transform((base / name).read_bytes(), name, latin=fp8_draft,
                            compact=mode == "compact", decode=long_context)
            for name in modules
        }
        if os.environ.get("QWEN4_EXUO") == "1":
            import thor_exuo

            updates.update(thor_exuo.patches(base))
        if fp8_draft:
            import thor_latin

            updates["mjolnir/thor_latin.py"] = Path(thor_latin.__file__).read_text()
        if trimmed:
            updates["mjolnir/thor_verify.py"] = Path(__file__).with_name("thor_verify.py").read_text()
        if long_context:
            updates["mjolnir/thor_prefill.py"] = Path(__file__).with_name("thor_prefill.py").read_text()
            updates["mjolnir/thor_decode.py"] = Path(__file__).with_name("thor_decode.py").read_text()
        if mode == "batch" or trimmed:
            custom_args = args.copy()
            profile_config(custom_args, mode)
            if trimmed:
                thor_latin.configure_latin(compact=mode == "compact")
            args = custom_args
    except (ValueError, FileNotFoundError) as error:
        if os.environ.get("QWEN4_EXUO") == "1":
            raise
        print(f"Qwen4 Thor tuning skipped ({error}). Using the original image kernels.", flush=True)
    else:
        if long_context and "--mamba-ssm-cache-dtype" not in args:
            # One physical block for the pinned BF16 GDN / FP8 QSA recipe.
            # Retain aligned chunk boundaries even when the suffix changes.
            # A user-specified recurrent state precision can change the alignment.
            args.extend(["--prefix-cache-retention-interval", "1216"])
            print("Thor prefix checkpoints retained at aligned prefill boundaries", flush=True)
        if trimmed:
            # The image's forced tensor descriptors fail compilation in
            # triton_unified_attention on sm110a. Leave the target QSA intact.
            os.environ["VLLM_TRITON_USE_TD"] = "0"
            print("Thor DFlash2 draft attention TRITON_ATTN, tensor descriptors off", flush=True)
        for name, text in updates.items():
            (base / name).write_text(text)
            print(f"Qwen4 Thor tuning applied to {name}", flush=True)
        os.environ["QWEN4EXP_SKINNY_GEMM"] = "hc_down,hc_up,shared,side"
    os.execvp("vllm", ["vllm", *args])


if __name__ == "__main__":
    main()
