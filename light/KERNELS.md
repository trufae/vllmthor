# Which GPU kernels does Inkling Light use?

Browse the [local source collection](allkernels/README.md) for copies organized by provider. The [symbol index](allkernels/index.json) maps each recorded kernel to its implementation or native library.

**The default Thor server uses both `light/kernels/` and `inkling_kernels/`, plus kernels shipped in the vLLM image.** Paths here are relative to the repository root unless stated otherwise. The repository has no top-level `./kernels/`. When Light imports `kernels.routes`, Python finds `/work/light/kernels/routes.py` in the container. When the Inkling model imports `thor_alignment` or `gemv_q8`, it finds copies installed in vLLM by the Thor bootstrap. A single Light server runs all of these. [Launcher](run-inkling-light.sh) · [Bootstrap](../inkling-thor.py) · [Target setup](target.py)

| Where to look | What it contributes |
| --- | --- |
| [light/kernels/](kernels/) | Three GPU entry points across two files. One aligns small expert batches. Two choose tokens for Light's fitted draft. |
| [inkling_kernels/](../inkling_kernels/) | Five GPU entry points across two files. Four implement general expert alignment and one multiplies by INT8 draft weights. The third implementation file, `draft.py`, patches Python dispatch in the installed DSpark model. |
| `vllm/models/inkling2/nvidia/` inside the image | Inkling's actual target and DSpark model implementations. They provide attention, convolutions, routing, residual mixing, normalization and draft-head operations. |
| `vllm/v1/` inside the image | The shared serving engine supplies KV-cache writes, input preparation, sampling, speculative verification and structured-output masking. |
| Humming, PyTorch, FlashInfer and CUDA libraries inside the image | These implement expert and dense matrix multiplies, normalization, top-k selection and tensor operations called by Inkling or vLLM. |
| [light/experiments/runtime/kernels/](experiments/runtime/kernels/) | Six GPU entry points. The current default uses one of them, `_indexed_q8`, for each batched request's draft vocabulary. Five others need explicit options. |

## What runs when

1. **Before server startup**, the launcher runs `python3 /work/inkling-thor.py --check-only`. On SM110 this process installs the patches and exercises them on the GPU. It checks both alignment sizes, INT8 draft multiplication, BF16 FlashAttention 2 for vision, short convolution and residual mixing, strided DSpark KV writes, and NVFP4 and MXFP8 expert projections. The process exits after the checks. Its installed files are visible to the server in the same container. [Bootstrap and checks](../inkling-thor.py)
2. **The current no-argument launch** sets up one vLLM engine for up to four checked requests. With the launcher's default INT8 settings it selects a 32,768-row vocabulary per request. `_indexed_q8` projects the base head and the folded Markov head using that request's rows. Inkling supplies the soft cap and greedy selection. The batched service skips creation of Light's fitted draft. [Default selection](server.py) · [Indexed head](experiments/runtime/kernels/batch_vocab.py) · [Engine initialization](service.py)
3. **On the serial DSpark launch** (`--batch-sessions 0`), the same two native heads use the shared `_gemv_q8_kernel` on packed vocabulary rows. Startup also warms a short prompt, then runs and captures Light's separate fitted draft. This step executes `_score` and `_choose` before any client request, even when subsequent chat uses native DSpark. The fitted draft calls PyTorch scaled dot-product attention, linear algebra and tensor operations. Its CUDA graph replays the captured launches. [Serial vocabulary](verified_vocab.py) · [Fitted-draft capture](draft.py) · [Service initialization](service.py)
4. **Both modes** use the full Inkling target to verify up to seven native proposals per block. In a target expert layer, Inkling selects the experts, Light or the shared Thor code aligns their rows, Humming runs the gate/up and down projections, and Inkling combines the outputs. For source-copy verification Light finds candidate spans in Python and scores them with that same target, frequently at a larger batch shape. Constrained JSON may also use vLLM's grammar mask. The serial adaptive four/seven repair configuration changes native draft depth and graph choice inside the engine. [Target](target.py) · [Source-copy dispatch](adaptive.py) · [Grammar](reply_grammar.py) · [Adaptive depth](experiments/runtime/adaptive_depth.py)

## Repository kernels

| GPU entry point | Purpose | When it runs | Source |
| --- | --- | --- | --- |
| `_small_routes` | Stably groups token-to-expert routes, writes padded row and expert IDs, and returns the padded count in one launch. | Default fast path for 1–64 flattened routes with invalid IDs ignored, block size ≤128 and ≤2,048 experts. Observed in native decode. | [light/kernels/routes.py](kernels/routes.py) |
| `_count_routes` | Counts routes per expert and 256-row chunk, ranks rows within each chunk and initializes padding. | First stage of general alignment. Observed in source verification. | [inkling_kernels/alignment.py](../inkling_kernels/alignment.py) |
| `_finish_decode` | Computes padded offsets and scatters the rows and expert IDs in one final launch. | General alignment for one nonempty chunk. Exercised in the startup checks. | [inkling_kernels/alignment.py](../inkling_kernels/alignment.py) |
| `_prefix_chunks` | Computes padded starting offsets for each expert and chunk, plus the total padded length. | General alignment for more than 256 routes. Observed in source verification. | [inkling_kernels/alignment.py](../inkling_kernels/alignment.py) |
| `_scatter_routes` | Writes source rows in stable order and labels their expert blocks using the offsets. | Last stage of multi-chunk alignment. Observed in source verification. | [inkling_kernels/alignment.py](../inkling_kernels/alignment.py) |
| `_gemv_q8_kernel` | Multiplies activations by row-scaled INT8 weights with FP32 accumulation and optional bias. | Eligible native draft attention/MLP projections at up to 64 input rows, plus the base and folded heads in serial mode. Observed in serial native decode. The target has its own weights. | [inkling_kernels/gemv_q8.py](../inkling_kernels/gemv_q8.py) · [DSpark dispatch patch](../inkling_kernels/draft.py) |
| `_indexed_q8` | Reads the INT8 head rows belonging to each request slot and projects the base logits or folded Markov bias. | Batched checked default, including a single active request on that engine. | [light/experiments/runtime/kernels/batch_vocab.py](experiments/runtime/kernels/batch_vocab.py) |
| `_score` | Scores fitted vocabulary rows using the base logits, folded latent, bias and repetition counts. Returns a winner per tile. | Serial fitted-draft startup warmup, graph capture and replay. | [light/kernels/shortlist.py](kernels/shortlist.py) |
| `_choose` | Reduces the tile winners to a global token ID and updates its repetition count. | Same fitted-draft path as `_score`. | [light/kernels/shortlist.py](kernels/shortlist.py) |

The container mounts the whole `light/` tree at `/work/light` and the shared tree at `/work/inkling_kernels`, both read-only. The bootstrap copies `alignment.py` to `vllm/models/inkling2/nvidia/ops/thor_alignment.py` and `gemv_q8.py` to `vllm/models/inkling2/nvidia/ops/gemv_q8.py`. It applies `inkling_kernels/draft.py` to `vllm/models/inkling2/nvidia/dspark.py`. The installed copies matched the mounted kernel sources in the inspected container. `_maximum` in Light's routes module is an inlined Triton scan helper. [Install paths](../inkling-thor.py) · [Small-route dispatch and fallback](kernels/routes.py)

### Opt-in experiment kernels

| GPU entry point | Purpose | Setting | Source |
| --- | --- | --- | --- |
| `_local_winners`, `_target_winner` | Apply the native draft soft cap, select a greedy winner per tile, then map the best row to its target-vocabulary ID. | `--draft-selection fused` or `audit` | [selection.py](experiments/runtime/kernels/selection.py) |
| `_complete` | Replace the last four guesses when the anchor and first three guesses match an unambiguous source continuation. | `--draft-consensus` | [consensus.py](experiments/runtime/kernels/consensus.py) |
| `extend_draft` | Append one or two guesses to the seven learned proposals using a suffix match in committed history. | `--draft-depth 8` or `9` | [draft_extension.py](experiments/runtime/kernels/draft_extension.py) |
| `_replace_rows` | Copy selected vocabulary rows and associated quantized weights, scales and bias into existing shortlist slots. | Positive `--draft-vocab-refresh` with `--refresh-kernel fused128` or `fused256` | [vocab_rows.py](experiments/runtime/kernels/vocab_rows.py) |

`_copy_vector` is an inlined helper for `_replace_rows`. The attention-cache experiment changes KV storage and the expert-tile experiments select Humming specializations. Their Python modules configure kernels supplied elsewhere. The archived PTX files are inspection artifacts. [Launch flags](server.py) · [KV-cache experiment](experiments/runtime/kernels/attention_cache.py) · [Expert tiles](experiments/runtime/kernels/expert_tiles.py) · [Archived assembly](experiments/asm/)

## Kernels supplied by the image

Image paths below start at `/usr/local/lib/python3.14/dist-packages/`. In the two tables, **Model** means `vllm/models/inkling2/nvidia/ops/` and **Worker** means `vllm/v1/worker/gpu/`. These are paths inside the running container. The trace column names the archived workloads in which the symbol launched. **D** is native decode, **S** is a single source check, **R** is the stock repeated-source capture, and **T** is the experimental tile capture.

### Inkling model operators

| Kernel | Purpose | File in the image | Traces |
| --- | --- | --- | --- |
| `_select_kernel` | Select local experts and routing weights for each token. | Model `moe_sm90.py` | D S R T |
| `_swiglu_kernel` | Apply soft-capped SwiGLU to the gate/up outputs and multiply each row by its routing weight. | Model `moe_sm90.py` | D S R T |
| `_combine_kernel` | Sum expert down-projection contributions back into token rows. | Model `moe.py` | D S R T |
| `_attn_prologue_kernel` | Prepare attention inputs, convolve K/V and update the cache, with fused query/relative preparation on eligible shapes. | Model `sconv.py` | D S R T |
| `_qr_rel_kernel` | Prepare query and relative-position logits separately on larger inputs. | Model `sconv.py` | R T |
| `_sconv_kernel` | Apply the causal short convolution using cached history. | Model `sconv.py` | D S R T |
| `_seq_metadata_kernel` | Map token rows to sequence indices and query starts for short convolution. | `vllm/models/inkling/nvidia/ops/sconv.py` (shared with Inkling 2) | D S R T |
| `_rel_attention_kernel` | Compute attention over paged K/V. Used by target attention and by the native draft's Thor decode fallback. | Model `attention_sm90.py`, dispatched from `attention.py` | D S R T |
| `_rel_decode_combine_kernel` | Merge partial outputs and log-sum-exp values from split attention and apply the output gate/sink when configured. | Model `attention.py` | D |
| `_gate_sink_kernel` | Apply the output gate and attention-sink normalization. | Model `attention.py` | S R T |
| `_log_scaling_tau_kernel` | Compute the context-length-dependent attention scale. | Model `attention.py` | D S R T |
| `_attn_res_row_kernel`, `_attn_res_kernel` | Mix residual streams using learned attention weights. The row kernel handles small inputs, and the other kernel handles larger ones. | Model `attn_res.py` | Row D S R T, larger S R T |
| `_k_group_kernel`, `_k_group_tma_kernel` | Compute grouped partial dot products for a linear projection. The second kernel uses the Tensor Memory Accelerator for larger shapes. | Model `linear.py` | First D S R T, TMA R T |
| `_pair_rms_norm_kernel`, `_blend_rms_norm_kernel` | Normalize the destination and message for the recurrent loop, then blend the update using the loop gates and normalization. | Model `loop.py` | D S R T |
| `_rms_norm_kernel` | Apply root-mean-square normalization. | Model `norm.py` | D S R T |
| `_mix_rmsnorm_kernel` | Mix target hidden-state taps and normalize the draft input. | Model `dspark.py` | D S R T |
| `_qk_norm_rope_kernel` | Fuse per-head Q/K normalization and rotary position embedding. | Model `dspark.py` | D S R T |
| `_markov_gate_kernel` | Update the recurrent Markov draft state and produce its latent vector. | Model `dspark.py` | D |
| `_add_softcap_kernel` | Add the base and Markov draft logits and apply the tanh soft cap. | Model `dspark.py` | D |
| `_silu_and_mul_kernel` | Apply the draft feed-forward SiLU gate and multiply by the other projection. | Model `dspark.py` | D |

The `sm90` filenames above also contain dispatch paths used on this SM110 machine. For text, the captures show Inkling's Triton attention. FlashAttention 2 is exercised explicitly by the separate vision startup check. DSpark uses vLLM's Triton writer to update its KV cache even though its attention metadata uses the FlashAttention interface. [Thor attention and cache patches](../inkling-thor.py)

### vLLM serving operators

| Kernel | Purpose | File in the image | Traces |
| --- | --- | --- | --- |
| `reshape_and_cache_kernel_flash` | Store draft keys and values in their paged, strided cache slots, skipping padding. | `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py` | D S R T |
| `_prepare_dflash_inputs_kernel` | Build the query IDs, positions, padding and slot mappings for a draft block. DSpark reuses the DFlash input layout. | Worker `spec_decode/dflash/speculator.py` | D S R T |
| `_argmax_partial`, `_argmax_finish` | Find a greedy logit winner per partition and reduce the partition winners. | Worker `sample/greedy_argmax.py` | D |
| `_compute_local_logits_stats_kernel`, `_rejection_kernel` | Compute partition statistics for verification and decide which proposed tokens the target accepts. | Worker `spec_decode/rejection_sampler_utils.py` | D |
| `_resample_kernel`, `_insert_resampled_kernel` | Select a replacement or bonus token and insert it into the speculative result. | Worker `spec_decode/rejection_sampler_utils.py` | D |
| `_gather_draft_sampled_kernel` | Gather sampled draft IDs and their positions for the verifier. | Worker `spec_decode/rejection_sampler.py` | D |
| `_topk_log_softmax_kernel`, `_ranks_kernel` | Compute normalized log probabilities for requested top IDs and determine token ranks. | Worker `sample/logprob.py` | S R T |
| `_prompt_logprobs_token_ids_kernel` | Gather the next prompt-token IDs whose log probabilities the target must score. | Worker `sample/prompt_logprob.py` | S R T |
| `_gumbel_sample_kernel`, `_gumbel_combine_kernel` | Select token candidates over vocabulary partitions and reduce to a winner. This implementation also has a greedy branch. | Worker `sample/gumbel.py` | S R T |
| `_prepare_prefill_inputs_kernel` | Gather the prompt slice for prefill. | Worker `input_batch.py` | S R T |
| `_prepare_pos_seq_lens_kernel` | Prepare token positions and per-request sequence lengths. | Worker `input_batch.py` | D S R T |
| `_expand_idx_mapping_kernel` | Expand per-request indices to the per-logit mapping used in verification. | Worker `input_batch.py` | D |
| `_combine_sampled_and_draft_tokens_kernel` | Assemble sampled and proposed token IDs for the next model input. | Worker `input_batch.py` | D S R T |
| `_get_num_sampled_and_rejected_kernel`, `_post_update_kernel` | Count sampled and rejected tokens, then advance request state after the step. | Worker `input_batch.py` | D S R T |
| `_apply_write_kernel` | Apply staged writes to indexed worker buffers. | Worker `buffer_utils.py` | D S R T |
| `_gather_block_tables_kernel`, `_compute_slot_mappings_kernel` | Gather request KV block tables and map logical token positions to physical cache slots. | Worker `block_table.py` | D S R T |
| `_apply_grammar_bitmask_kernel` | Mask disallowed vocabulary logits for structured output. XGrammar builds the constraint through `vllm/v1/structured_output/backend_xgrammar.py`. | Worker `structured_outputs.py`, with `xgrammar/libxgrammar_bindings.so` | Conditional on constrained decoding. Outside the four captured ranges. |

### Library kernels and their locations

| Kernel family in a trace or startup check | Purpose | Source or library inside the container |
| --- | --- | --- |
| `humming<…>` | Gate/up and down projections of the routed experts, in both NVFP4 and MXFP8. Each precision and problem shape has multiple tile specializations. In these traces the gate/up weight has (N, K) = (2304, 2304), and down has (2304, 1152). | Inkling calls `HummingExperts._gemm` in Model `moe_sm90.py`. Template in `humming/include/humming/kernel/humming.cuh`, launcher in `humming/_native/aarch64/libhumming_launcher.so`, generated code in `/root/.humming/cache/<hash>/kernel.cu` and `kernel.cubin`. |
| `nvjet_sm110_*`, `cublasLt::splitKreduce_kernel` | Dense GPU matrix multiplies and reductions of split-K partial sums. The decode trace attributes `nvjet_sm110_tss_512x8_64x3_2x1_v_bz_TNT` to the full BF16 target output head from its position in each step. Other shapes can serve several projections. | PyTorch CUDA linear/matmul dispatch and NVIDIA BLAS, including `nvidia/cu13/lib/libcublasLt.so.13`. The summaries identify symbols and timing. Exact call sites for every vendor tile would require a trace with call stacks. |
| `cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_64x64_64x6_tn_align8>` | CUTLASS BF16 tensor-core matrix multiply. | Compiled CUDA library kernel in the image. The archived trace identifies the template and tile but omits its owning shared-object path. |
| `kernel_cutlass_kernel_flashinfernormkernels…` | FlashInfer BF16 RMS normalization at widths 128 and 2304, plus fused residual add and RMS normalization at width 2304. | `flashinfer/norm/kernels/rmsnorm.py` and `flashinfer/norm/kernels/fused_add_rmsnorm.py`. |
| `at::native::…`, `at_cuda_detail::cub::…` | PyTorch tensor fill, copy, cast, concatenate, indexing, gather, arithmetic, reduction and multi-block top-k. CUB supplies the segmented scan used in that selection path. | PyTorch CUDA operators in `torch/lib/libtorch_cuda.so`. The exact ATen functor or CUB template is recorded in the profiles. |
| FlashAttention 2 variable-length forward | Noncausal BF16 vision attention in the Thor bootstrap. The server is launched with `language_model_only=True`. | `vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so`. The process also maps `_vllm_fa3_C.abi3.so`. The bootstrap explicitly requests version 2. |

Humming launched 960 times and ran alone for 206.40 ms in the ten-block native decode capture. The shared INT8 draft kernel launched 230 times and accumulated 16.24 ms. The routed-output combine accumulated 102.37 ms but ran alone for just 0.40 ms because it overlapped the down projection. [Decode profile and attribution](experiments/doc/experiment-sm110-profile.md)

The serial fitter also calls `torch.linalg.solve` for the local fit and `torch.nn.functional.scaled_dot_product_attention` for its attention. PyTorch chooses the underlying implementation by shape and dtype. The serial process mapped `torch/lib/libtorch_cuda_linalg.so` and `nvidia/cu13/lib/libcusolver.so.12`. Other mapped extensions included vLLM's `_moe_C_stable_libtorch.abi3.so` and `_flashmla_C.abi3.so`, and FlashInfer's `flashinfer_jit_cache/providers/sm110a/jit_cache/sampling/sampling.so`. The four request profiles establish execution only for the symbols they record. [Fitted operations](draft.py)

## How to reproduce the inventory

Both the inspected serial and batched servers used Jetson Thor SM110, image `vllm/vllm-openai:inkling-2-mini` (image ID `sha256:f95362fc89f98d28a429d7047caa9090ccab881e1c4ffd0385f643627211c6de`), Inkling checkpoint `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, vLLM `0.1.dev25855+g7cb5dae22.cu130`, Triton `3.8.0` and Humming `0.1.20`. On the no-argument launch, the running server's health endpoint confirmed capacity 4, shortlist mode `rows` and vocabulary size 32,768. The archived GPU captures below cover serial workloads. To check the mode of a running instance use `curl -s http://127.0.0.1:8001/health | jq '{capacity: .batch.capacity, batch_shortlist, draft_vocab}'`. A batched service reports its capacity under `batch.capacity` and its head mode under `batch_shortlist`. [Health response](service.py) · [Batched implementation and Pocket Mai trial](experiments/doc/experiment-concurrent-agents.md)

The launcher defaults to Triton alignment, INT8 draft weights and quantized draft layers. Its Docker volume `inkling-light-kernels` stores the Triton cache at `/var/cache/light/triton`, the CUDA cache at `/var/cache/light/cuda` and the FlashInfer workspace under `/var/cache/light`. Humming uses its own path given above. [Launcher](run-inkling-light.sh)

**Loaded in a process** and **launched in a request** answer different questions. PID 1 in both the serial and batched servers mapped the same **98 Humming cubins**. Their signatures identify 26 NVFP4 gate/up, 27 NVFP4 down, 22 MXFP8 gate/up and 23 MXFP8 down variants. The ten-block native trace launched four Humming specializations. A cache directory can retain files from other runs, a mapped library can export unused kernels, and the driver can load modules from memory. To see which Humming binaries the current unprofiled server maps, run this against the container. Each printed path has a sibling `kernel.cu` and `signature.txt`.

```sh
docker exec inkling-light cat /proc/1/maps |
  awk '$NF ~ /[/][.]humming[/]cache[/].*[/]kernel[.]cubin$/ {print $NF}' | sort -u
```

**Launched in measured work.** The three stock capture ranges contain **152 distinct profiler names** in total. The experimental tile adds one, for **153** across the four reports. Each report's `kernels` array is the complete list for that capture, with the exact symbol, launch count and timing. Multiple shapes can share a Triton name. Prompt length, request mode, sampling, startup and image version can all change which symbols appear.

| Trace | Captured work | Distinct names | Launches |
| --- | --- | ---: | ---: |
| [D · Native decode](experiments/results/sm110-decode-kernel-profile.json) | Ten checked native decode blocks from a Pocket Mai sdb edit | 83 | 12,753 |
| [S · Source check](experiments/results/sm110-copy-kernel-profile.json) | One 96-token source proposal from a Pocket Mai acr edit, 5,008-token prefix | 78 | 1,281 |
| [R · Repeated source checks](experiments/results/sm110-copy-repeat-kernel-profile.json) | Stock tile, full capture including cache priming and repeated scoring of a 4,420-token prefix | 108 | 11,377 |
| [T · Experimental tile](experiments/results/sm110-copy-repeat-tile-kernel-profile.json) | Matched repeated-source capture with the 8×128×64 NVFP4 gate/up candidate | 108 | 11,377 |

From the repository root, list the exact GPU launches aggregated by name in any one report. When reproducing the archived measurements, add `--batch-sessions 0` to the profiling launcher. Its capture hooks wrap the serial `Target.stream` and `Target.score_tokens` methods. The Nsight procedure records individual CUDA graph nodes. [Capture procedure](experiments/doc/experiment-sm110-profile.md) · [Repeated-source measurements](experiments/doc/experiment-source-gate-tiles.md)

```sh
jq -r '.kernels[] | [.launches, .name] | @tsv' light/experiments/results/sm110-decode-kernel-profile.json
```

<details>
<summary>Library dispatch index · all 102 compiled-library symbols in the four profiles</summary>

The tables above name the other 51 trace symbols directly. For the longer C++ names, each entry below links to the exact demangled signature in one archived report. The number in the link is the zero-based index in its `kernels` array. For example, `jq '.kernels[0]'` retrieves entry 0. The last column lists every capture containing that signature. The library locations for each group are given above.

**Humming expert projections**

| Kernel | Operation or specialization | Exact symbol | Seen in |
| --- | --- | --- | --- |
| `NVFP4 gate/up` | block 8×256×64, warp 8×64×64 | [D 0](experiments/results/sm110-decode-kernel-profile.json#L15) | D S R |
| `NVFP4 down` | block 8×256×64, warp 8×64×64 | [D 2](experiments/results/sm110-decode-kernel-profile.json#L33) | D S R T |
| `MXFP8 gate/up` | block 8×128×128, warp 8×64×64 | [D 7](experiments/results/sm110-decode-kernel-profile.json#L78) | D S R T |
| `MXFP8 down` | block 8×128×128, warp 8×64×64 | [D 10](experiments/results/sm110-decode-kernel-profile.json#L105) | D S R T |
| `NVFP4 gate/up` | block 144×128×64, warp 144×32×64 | [R 0](experiments/results/sm110-copy-repeat-kernel-profile.json#L44) | R T |
| `NVFP4 down` | block 144×128×64, warp 144×32×64 | [R 1](experiments/results/sm110-copy-repeat-kernel-profile.json#L53) | R T |
| `NVFP4 gate/up` | block 32×256×64, warp 32×32×64 | [R 5](experiments/results/sm110-copy-repeat-kernel-profile.json#L89) | R T |
| `NVFP4 down` | block 32×256×64, warp 32×32×64 | [R 10](experiments/results/sm110-copy-repeat-kernel-profile.json#L134) | R T |
| `MXFP8 gate/up` | block 152×128×64, warp 152×32×64 | [R 12](experiments/results/sm110-copy-repeat-kernel-profile.json#L152) | R T |
| `MXFP8 down` | block 152×128×64, warp 152×32×64 | [R 18](experiments/results/sm110-copy-repeat-kernel-profile.json#L206) | R T |
| `MXFP8 gate/up` | block 32×256×64, warp 32×32×64 | [R 26](experiments/results/sm110-copy-repeat-kernel-profile.json#L278) | R T |
| `MXFP8 down` | block 32×256×64, warp 32×32×64 | [R 32](experiments/results/sm110-copy-repeat-kernel-profile.json#L332) | R T |
| `NVFP4 gate/up` | block 8×128×64, warp 8×32×64 | [T 3](experiments/results/sm110-copy-repeat-tile-kernel-profile.json#L71) | T |

**CUDA dense matrix multiplies**

| Kernel | Operation or specialization | Exact symbol | Seen in |
| --- | --- | --- | --- |
| `nvjet_sm110_tss_512x8_64x3_2x1_v_bz_TNT` | BF16 target output head in D | [D 3](experiments/results/sm110-decode-kernel-profile.json#L42) | D S R T |
| `nvjet_sm110_tst_384x8_64x4_2x1_v_bz_TNT` | Dense matrix multiply | [D 4](experiments/results/sm110-decode-kernel-profile.json#L51) | D |
| `nvjet_sm110_tst_64x8_64x16_2x1_v_bz_TNT` | Dense matrix multiply | [D 5](experiments/results/sm110-decode-kernel-profile.json#L60) | D |
| `nvjet_sm110_tst_128x8_64x12_2x1_v_bz_TNT` | Dense matrix multiply | [D 6](experiments/results/sm110-decode-kernel-profile.json#L69) | D |
| `nvjet_sm110_tst_64x8_64x16_4x1_v_bz_TNT` | Dense matrix multiply | [D 11](experiments/results/sm110-decode-kernel-profile.json#L114) | D |
| `nvjet_sm110_tst_16x64_64x16_4x1_v_bz_TNN` | Dense matrix multiply | [D 18](experiments/results/sm110-decode-kernel-profile.json#L177) | D |
| `nvjet_sm110_tss_64x8_64x16_2x1_v_bz_TNT` | Dense matrix multiply | [D 19](experiments/results/sm110-decode-kernel-profile.json#L186) | D |
| `nvjet_sm110_tst_32x64_64x16_2x1_v_bz_splitK_TNN` | Dense matrix multiply | [D 23](experiments/results/sm110-decode-kernel-profile.json#L222) | D |
| `nvjet_sm110_tss_256x8_64x6_2x1_v_bz_TNT` | Dense matrix multiply | [D 25](experiments/results/sm110-decode-kernel-profile.json#L240) | D |
| `cublasLt::splitKreduce_kernel` | Combine split-K partial results (BF16, FP32, BF16 specialization) | [D 26](experiments/results/sm110-decode-kernel-profile.json#L249) | D S R T |
| `cutlass_80_tensorop_s16816gemm_bf16_64x64_64x6_tn_align8` | CUTLASS BF16 matrix multiply | [D 27](experiments/results/sm110-decode-kernel-profile.json#L258) | D |
| `nvjet_sm110_tss_128x8_64x12_2x1_v_bx_splitK_TNT` | Dense matrix multiply | [D 29](experiments/results/sm110-decode-kernel-profile.json#L276) | D |
| `cublasLt::splitKreduce_kernel` | Combine split-K partial results (BF16, BF16, BF16 specialization) | [D 30](experiments/results/sm110-decode-kernel-profile.json#L285) | D |
| `nvjet_sm110_tss_64x8_64x16_4x1_v_badd_TNT` | Dense matrix multiply | [D 33](experiments/results/sm110-decode-kernel-profile.json#L312) | D |
| `cublasLt::splitKreduce_kernel` | Combine split-K partial results (FP32, FP32, FP32 specialization) | [D 55](experiments/results/sm110-decode-kernel-profile.json#L510) | D |
| `nvjet_sm110_tst_168x128_64x5_2x1_v_bz_TNN` | Dense matrix multiply | [S 5](experiments/results/sm110-copy-kernel-profile.json#L59) | S R T |
| `nvjet_sm110_tss_256x112_64x5_2x1_2cta_v_bz_TNT` | Dense matrix multiply | [S 6](experiments/results/sm110-copy-kernel-profile.json#L68) | S R T |
| `nvjet_sm110_tst_216x128_64x5_2x1_v_bz_TNN` | Dense matrix multiply | [S 9](experiments/results/sm110-copy-kernel-profile.json#L95) | S R T |
| `nvjet_sm110_tst_128x112_64x9_2x1_2cta_v_bz_TNT` | Dense matrix multiply | [S 10](experiments/results/sm110-copy-kernel-profile.json#L104) | S |
| `nvjet_sm110_tst_64x112_64x14_2x1_2cta_v_bz_TNT` | Dense matrix multiply | [S 14](experiments/results/sm110-copy-kernel-profile.json#L140) | S |
| `nvjet_sm110_tss_384x112_64x3_2x1_2cta_v_bz_TNT` | Dense matrix multiply | [S 25](experiments/results/sm110-copy-kernel-profile.json#L239) | S |
| `nvjet_sm110_tst_24x64_64x16_1x2_h_bz_TNN` | Dense matrix multiply | [S 28](experiments/results/sm110-copy-kernel-profile.json#L266) | S R T |
| `nvjet_sm110_tst_32x64_64x16_2x2_2cta_h_bz_splitK_TNN` | Dense matrix multiply | [S 32](experiments/results/sm110-copy-kernel-profile.json#L302) | S |
| `nvjet_sm110_tst_112x128_64x7_2x1_v_bz_TNN` | Dense matrix multiply | [S 34](experiments/results/sm110-copy-kernel-profile.json#L320) | S R T |
| `nvjet_sm110_tst_64x16_64x16_1x4_h_bz_splitK_TNT` | Dense matrix multiply | [S 37](experiments/results/sm110-copy-kernel-profile.json#L347) | S R T |
| `nvjet_sm110_tst_256x256_64x4_2x1_2cta_v_bz_TNT` | Dense matrix multiply | [R 16](experiments/results/sm110-copy-repeat-kernel-profile.json#L188) | R T |
| `nvjet_sm110_tst_128x256_64x6_2x1_2cta_v_bz_TNT` | Dense matrix multiply | [R 17](experiments/results/sm110-copy-repeat-kernel-profile.json#L197) | R T |
| `nvjet_sm110_tss_192x256_64x5_2x1_2cta_v_bz_TNT` | Dense matrix multiply | [R 19](experiments/results/sm110-copy-repeat-kernel-profile.json#L215) | R T |
| `nvjet_sm110_tst_128x192_64x7_2x1_2cta_v_bz_TNT` | Dense matrix multiply | [R 21](experiments/results/sm110-copy-repeat-kernel-profile.json#L233) | R T |
| `nvjet_sm110_tst_160x192_64x4_1x1_h_bz_TNN` | Dense matrix multiply | [R 23](experiments/results/sm110-copy-repeat-kernel-profile.json#L251) | R T |
| `nvjet_sm110_tst_64x160_64x7_1x1_h_bz_TNT` | Dense matrix multiply | [R 24](experiments/results/sm110-copy-repeat-kernel-profile.json#L260) | R T |
| `nvjet_sm110_tss_256x192_64x4_2x1_2cta_v_bz_TNT` | Dense matrix multiply | [R 29](experiments/results/sm110-copy-repeat-kernel-profile.json#L305) | R T |
| `nvjet_sm110_tst_256x128_64x5_2x1_2cta_v_bz_TNT` | Dense matrix multiply | [R 30](experiments/results/sm110-copy-repeat-kernel-profile.json#L314) | R T |
| `nvjet_sm110_tst_128x168_64x5_2x1_v_bz_TNT` | Dense matrix multiply | [R 34](experiments/results/sm110-copy-repeat-kernel-profile.json#L350) | R T |
| `nvjet_sm110_tst_128x104_64x7_2x1_v_bz_TNT` | Dense matrix multiply | [R 35](experiments/results/sm110-copy-repeat-kernel-profile.json#L359) | R T |
| `nvjet_sm110_tst_256x168_64x3_1x2_h_bz_TNT` | Dense matrix multiply | [R 37](experiments/results/sm110-copy-repeat-kernel-profile.json#L377) | R T |
| `nvjet_sm110_tst_256x72_64x5_2x1_v_bz_TNT` | Dense matrix multiply | [R 41](experiments/results/sm110-copy-repeat-kernel-profile.json#L413) | R T |
| `nvjet_sm110_tst_64x104_64x10_4x1_v_bz_TNT` | Dense matrix multiply | [R 42](experiments/results/sm110-copy-repeat-kernel-profile.json#L422) | R T |
| `nvjet_sm110_tss_128x168_64x5_2x1_v_bz_TNT` | Dense matrix multiply | [R 44](experiments/results/sm110-copy-repeat-kernel-profile.json#L440) | R T |
| `nvjet_sm110_tst_64x128_64x9_1x4_h_bz_TNT` | Dense matrix multiply | [R 49](experiments/results/sm110-copy-repeat-kernel-profile.json#L485) | R T |
| `nvjet_sm110_tss_384x104_64x3_2x1_v_bz_TNT` | Dense matrix multiply | [R 53](experiments/results/sm110-copy-repeat-kernel-profile.json#L521) | R T |
| `nvjet_sm110_tst_32x128_64x10_1x4_h_bz_TNN` | Dense matrix multiply | [R 55](experiments/results/sm110-copy-repeat-kernel-profile.json#L539) | R T |
| `nvjet_sm110_tss_512x32_64x3_1x1_h_bz_TNT` | Dense matrix multiply | [R 59](experiments/results/sm110-copy-repeat-kernel-profile.json#L575) | R T |
| `nvjet_sm110_tst_64x56_64x14_1x2_h_bz_TNT` | Dense matrix multiply | [R 61](experiments/results/sm110-copy-repeat-kernel-profile.json#L593) | R T |
| `nvjet_sm110_tst_64x24_64x16_1x1_h_bz_splitK_TNT` | Dense matrix multiply | [R 62](experiments/results/sm110-copy-repeat-kernel-profile.json#L602) | R T |
| `nvjet_sm110_tss_256x104_64x4_2x1_v_bz_TNT` | Dense matrix multiply | [R 66](experiments/results/sm110-copy-repeat-kernel-profile.json#L638) | R T |
| `nvjet_sm110_tst_64x72_64x13_1x1_h_bz_splitK_TNT` | Dense matrix multiply | [R 67](experiments/results/sm110-copy-repeat-kernel-profile.json#L647) | R T |
| `nvjet_sm110_tst_168x128_64x5_1x1_h_bz_TNN` | Dense matrix multiply | [R 71](experiments/results/sm110-copy-repeat-kernel-profile.json#L683) | R T |
| `nvjet_sm110_tst_64x40_64x16_1x2_h_bz_splitK_TNT` | Dense matrix multiply | [R 76](experiments/results/sm110-copy-repeat-kernel-profile.json#L728) | R T |

**PyTorch ATen and CUB tensor operations**

| Kernel | Operation or specialization | Exact symbol | Seen in |
| --- | --- | --- | --- |
| `MulFunctor` | Multiply elementwise | [D 28](experiments/results/sm110-decode-kernel-profile.json#L267) | D S R T |
| `indexSelectSmallIndex` | Select BF16 rows with 64-bit indices | [D 31](experiments/results/sm110-decode-kernel-profile.json#L294) | D |
| `index_kernel_impl` | Read indexed 8-byte elements | [D 32](experiments/results/sm110-decode-kernel-profile.json#L303) | D S R T |
| `MulFunctor` | Multiply elementwise | [D 34](experiments/results/sm110-decode-kernel-profile.json#L321) | D S R T |
| `tanh_kernel_cuda` | Apply tanh elementwise | [D 38](experiments/results/sm110-decode-kernel-profile.json#L357) | D S R T |
| `CatArrayBatchedCopy_vectorized` | Concatenate tensor slices using vector loads | [D 41](experiments/results/sm110-decode-kernel-profile.json#L384) | D S R T |
| `index_kernel_impl` | Read indexed 2-byte elements | [D 43](experiments/results/sm110-decode-kernel-profile.json#L402) | D S R T |
| `direct_copy_kernel_cuda` | Copy or convert tensor elements | [D 47](experiments/results/sm110-decode-kernel-profile.json#L438) | D S R T |
| `direct_copy_kernel_cuda` | Copy or convert tensor elements | [D 49](experiments/results/sm110-decode-kernel-profile.json#L456) | D S R T |
| `CUDAFunctorOnSelf_add` | Add a scalar to integers | [D 56](experiments/results/sm110-decode-kernel-profile.json#L519) | D |
| `index_put_kernel_impl` | Write to indexed tensor locations | [D 57](experiments/results/sm110-decode-kernel-profile.json#L528) | D S R T |
| `vectorized_gather_kernel` | Gather values at tensor indices | [D 58](experiments/results/sm110-decode-kernel-profile.json#L537) | D S R T |
| `FillFunctor<c10::BFloat16>` | Fill a tensor with a scalar | [D 61](experiments/results/sm110-decode-kernel-profile.json#L564) | D |
| `CatArrayBatchedCopy` | Concatenate tensor slices | [D 62](experiments/results/sm110-decode-kernel-profile.json#L573) | D |
| `index_kernel_impl` | Read indexed 4-byte elements | [D 64](experiments/results/sm110-decode-kernel-profile.json#L591) | D S R T |
| `indexSelectSmallIndex` | Select BF16 rows with 32-bit indices | [D 67](experiments/results/sm110-decode-kernel-profile.json#L618) | D |
| `CUDAFunctor_add` | Add integer tensors | [D 69](experiments/results/sm110-decode-kernel-profile.json#L636) | D |
| `sum_functor` | Reduce a tensor by summing integers | [D 70](experiments/results/sm110-decode-kernel-profile.json#L645) | D |
| `CompareEqFunctor` | Compare integer values for equality | [D 72](experiments/results/sm110-decode-kernel-profile.json#L663) | D |
| `minimum_kernel_cuda` | Compute elementwise minimum | [D 73](experiments/results/sm110-decode-kernel-profile.json#L672) | D |
| `direct_copy_kernel_cuda` | Copy or convert tensor elements | [D 74](experiments/results/sm110-decode-kernel-profile.json#L681) | D |
| `launch_clamp_scalar` | Clamp tensor elements to scalar bounds | [D 78](experiments/results/sm110-decode-kernel-profile.json#L717) | D |
| `FillFunctor<bool>` | Fill a tensor with a scalar | [D 82](experiments/results/sm110-decode-kernel-profile.json#L753) | D S R T |
| `mbtopk::computeBlockDigitCounts` | Count radix digits per block | [S 12](experiments/results/sm110-copy-kernel-profile.json#L122) | S R T |
| `mbtopk::gatherTopK` | Gather selected values and indices | [S 18](experiments/results/sm110-copy-kernel-profile.json#L176) | S R T |
| `mbtopk::computeBlockwiseWithinKCounts` | Count candidates within top-k per block | [S 36](experiments/results/sm110-copy-kernel-profile.json#L338) | S R T |
| `mbtopk::computeDigitCumSum` | Prefix-sum radix digit counts | [S 40](experiments/results/sm110-copy-kernel-profile.json#L374) | S R T |
| `DeviceScanByKeyKernel` | Compute segmented prefix scan for top-k | [S 48](experiments/results/sm110-copy-kernel-profile.json#L446) | S R T |
| `MulFunctor` | Multiply elementwise | [S 52](experiments/results/sm110-copy-kernel-profile.json#L482) | S R T |
| `FillFunctor<long>` | Fill a tensor with a scalar | [S 64](experiments/results/sm110-copy-kernel-profile.json#L590) | S R T |
| `mbtopk::computeBlockwiseKthCounts` | Count candidates at the kth value | [S 66](experiments/results/sm110-copy-kernel-profile.json#L608) | S R T |
| `direct_copy_kernel_cuda` | Copy or convert tensor elements | [S 67](experiments/results/sm110-copy-kernel-profile.json#L617) | S R T |
| `DeviceScanByKeyInitKernel` | Initialize segmented prefix scan for top-k | [S 68](experiments/results/sm110-copy-kernel-profile.json#L626) | S R T |
| `CatArrayBatchedCopy_alignedK_contig` | Concatenate aligned contiguous tensors | [S 69](experiments/results/sm110-copy-kernel-profile.json#L635) | S R T |
| `FillFunctor<int>` | Fill a tensor with a scalar | [S 70](experiments/results/sm110-copy-kernel-profile.json#L644) | S R T |
| `mbtopk::fill` | Initialize top-k buffers | [S 73](experiments/results/sm110-copy-kernel-profile.json#L671) | S R T |
| `arange_cuda_out` | Generate consecutive tensor indices | [S 75](experiments/results/sm110-copy-kernel-profile.json#L689) | S R T |

**FlashInfer normalization**

| Kernel | Operation or specialization | Exact symbol | Seen in |
| --- | --- | --- | --- |
| `FusedAddRMSNormKernel` | Add residual and normalize at width 2304 | [D 35](experiments/results/sm110-decode-kernel-profile.json#L330) | D |
| `RMSNormKernel` | Normalize at width 128 | [D 60](experiments/results/sm110-decode-kernel-profile.json#L555) | D S R T |
| `RMSNormKernel` | Normalize at width 2304 | [D 71](experiments/results/sm110-decode-kernel-profile.json#L654) | D |

</details>
