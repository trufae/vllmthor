# Qwen4 kernel performance on Jetson AGX Thor

The strongest opportunities are in Qwen Sparse Attention (QSA). Decode scoring launches against cache capacity, short contexts can select every visible group without scoring, and a 64-way sparse attention split moves roughly 2 MiB of FP32 workspace per query row. The hyperconnection split-K epilogue also repeats the same reduction, activation and output stores on six CTAs. These findings come from the source and SM110a machine code. Runtime costs and speedups require measurement on Thor.

## Scope and evidence

[The source mirror](qwen4-light/py/vllm/models/qwen4_exp) contains all 17 Python files from the Qwen4-specific package in the local archive, including dispatch and launch code. [The build](qwen4-light/compile_triton.py) runs [`py2ptx.py`](../light/allkernels/py2ptx.py) on the copied sources. The 48 capture specializations match the archived Triton PTX through the executable section, including instruction locations. The source paths in the trailing debug sections reflect the new directory. Four additional entries have representative offline builds. [The CuTe build](qwen4-light/compile_cute.py) reproduces the seven archived hyperconnection down-projection PTX files byte for byte and exports matching cubins. [Original kernel index](../kernels/qwen4/index.json) · [Triton signatures](qwen4-light/triton-variants.json)

Each of the 59 [PTX files](qwen4-light/ptx) has a paired [annotated SASS listing](qwen4-light/asm). The assembly names follow the PTX paths. The Triton variants use eight characters from the archive cache hash or `source-only` for the offline examples. SASS comments identify kernel phases by Python line or, for CuTe, by instruction offset. Static instruction counts count code sites. Predication, loops and branches determine how often each site executes. Logical read and write estimates describe bytes requested by the algorithm. Cache effects and memory topology determine external memory traffic. [Per-variant resources and instruction counts](qwen4-light/resources.json)

The captured cubins provide a second check. Reassembly reproduces the disassembled instruction stream for 47 of the 48 Triton captures. The prefill scorer swaps two uniform register pairs in tensor descriptor setup between `0x1350` and `0x1430`, with the same instruction sequence and resources. The report uses the rebuilt listings below. [Prefill SASS](qwen4-light/asm/triton/_qsa_mqa_paged_prefill_kernel/32d5e71f.asm)

## Qwen Sparse Attention

### Decode scoring and selection

- **Skip scoring when every visible group is eligible.** The checkpoint uses four-token groups and the captured indexer selects up to 512 groups. At up to 512 visible groups, the selected set already contains every complete group and the open causal tail. The current path still computes FP32 logits and calls top-k. A direct path could derive contiguous token IDs and skip both operations. Continue updating compressed K so requests can cross the threshold. Compare BF16 results and generated tokens because a new selection order changes online softmax rounding. [Decode dispatch](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L613) · [Selection expansion](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L247)
- **Bound the scoring grid by live context.** The captured page table covers 262,208 compressed columns. At one 64-column tile per program, the launch has 4,097 column CTAs per request. A 4,096-token visible context has 1,024 compressed keys, so 16 CTAs score keys and 4,081 read visibility and return. The logits buffer is also sized to capacity, with stores masked to the visible columns. Test context buckets compatible with CUDA graphs, or a compact device-driven grid for mixed lengths. [Grid calculation](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L648) · [Early return in SASS](qwen4-light/asm/triton/_qsa_mqa_paged_uniform_kernel/e4b9ee6c.asm)
- **Tune the one-warp FP8 decode path by MTP width.** The live code converts E4M3 operands to FP16 for `HMMA.16816`. One- and two-query shapes use 32 static HMMA sites and 76–86 registers per thread. Three- and four-query shapes use 64 sites and 121–137 registers. The three-query tile pads up to four and masks four of its 16 query/head columns. Test whether a wider native-FP8 tile recovers enough work to pay for tensor-memory setup. Both indexers divide and take a remainder per key column for 272-row pages. Only three of every 17 consecutive aligned 64-column tiles cross a page boundary. A same-page fast path could load one page-table entry per tile. [Decode tile and paging](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L45) · [Three-query SASS](qwen4-light/asm/triton/_qsa_mqa_paged_uniform_kernel/e2bf17db.asm)

### Ragged prefill

- **Move the empty-tile check ahead of tensor setup.** The prefill grid covers every request up to the longest local query length. The captured eight-warp FP8 variant reserves 40,976 bytes of dynamic shared memory and uses native FP8 `UTCQMMA`. Tensor-memory allocation and two CTA barriers at `0x02a0` and `0x0340` occur before the ragged early branch at `0x0450`. A request-local tile list could eliminate empty CTAs. For long contexts, compare exact tile-local top-k plus a final merge against writing and rereading the FP32 score workspace. Preserve causal visibility and top-k tie handling. [Grid](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py#L424) · [Prefill SASS](qwen4-light/asm/triton/_qsa_mqa_paged_prefill_kernel/32d5e71f.asm)

### Sparse GQA and split-K merge

- **Tune the attention tile for Thor.** The GB300 fallback uses a one-warp, 32-column path that reaches 255 registers per thread. Its multi-split variants use a 96-byte stack with 26 `LDL` and 27 `STL` sites. Spill instructions appear inside the key/value tile loop. The one-split variant uses a 104-byte stack and 28/29 sites. The two-warp, 64-column variants avoid spills at 187–188 registers and 70,656 bytes of dynamic shared memory per CTA. This shifts the resource pressure to shared memory. Sweep warps and column tiles with matched query counts and context lengths. The logical-selection branch also repeats compressed-ID expansion and page lookup across KV-head consumers. Test preparing physical slots once when there are enough consumers to amortize the extra buffer and launch. [Tile selection](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/qsa.py#L658) · [K/V loop](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/qsa.py#L174) · [Multi-split SASS](qwen4-light/asm/triton/_qsa_sparse_paged_gqa_splitk_kernel/60ce7a18.asm)
- **Avoid empty splits and shrink the merge.** The launch caps splits against the configured selection width of 2,051 columns. A split beyond the actual selection still loads Q and writes a zero partial and negative-infinity LSE. The merge reads every statically configured partial. With 64 splits, 16 heads and width 256, the FP32 partial vectors and LSE total `2 × 64 × 16 × (256 + 1) × 4 = 2,105,344` logical bytes written and read per query row. The 64-way merge uses 255 registers, a 56-byte stack and 64 static partial-vector `LDG` sites. Context-aware split counts or a chunked merge would address the traffic and register pressure. Masked neutral partials can also cut reads if the producer supplies a reliable valid-split bound. [Split allocation](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/qsa.py#L886) · [Merge source](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/qsa.py#L342) · [64-way merge SASS](qwen4-light/asm/triton/_qsa_merge_splitk_kernel/cf0c4e6a.asm)

### Metadata, preparation and cache updates

- **Share request mapping and work prefixes.** Each metadata token lane follows a dependent binary search on request offsets. Each compressed work CTA also recomputes the entire request prefix. The compressed variant has 16 static CTA-barrier instructions in the dynamic work gather and two more at the final gather. A uniform decode path can derive request IDs from width while reading live validity from device buffers. For large prefill batches, test building the prefix once or partitioning work by request. [Metadata source](qwen4-light/py/vllm/models/qwen4_exp/common/qsa_indexer.py#L239) · [Compressed metadata SASS](qwen4-light/asm/triton/_build_qsa_metadata_kernel/4b1a1450.asm)
- **Reuse Q/K elements and rotary data in fused prepare.** Main Q/KV preparation launches 18 one-warp CTAs per token. The kernel loads the full head and affine vectors for RMSNorm, then loads the rotary prefix again under a different lane layout. Distinct global loads survive in both 1D and 2D specializations. Try reusing the prefix with lane-local values or shuffles, or group main heads to amortize position and cosine/sine loads. Compression work item zero updates the retained raw-key ring in a serial loop following a CTA barrier. Any vectorization or redistribution needs to preserve read-before-overwrite ordering. [Prepare source](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py#L188) · [Ring suffix](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py#L479) · [Prepare SASS](qwen4-light/asm/triton/_qsa_prepare_kernel/035c1b39.asm)
- **Keep the standalone cache work compact.** The unfused compressor starts one CTA per input token, even where there is no completed group. A four-step loop issues separate masked current-chunk and historical-ring loads and stores pooled values and coordinates for all rows. The row-store wrapper uses four warps even for three-element position rows. The offline compressor and scatter use 24 and 16 registers respectively with zero spills. Compacting completed groups and packing narrow copies into fewer CTAs are stronger candidates than reducing register use. The fused path already selects the current or historical address before the K load. [Cache source](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/qsa.py#L379) · [Compressor SASS](qwen4-light/asm/triton/_compress_qsa_groups_kernel/source-only.asm) · [Row-store SASS](qwen4-light/asm/triton/_store_qsa_rows_kernel/source-only.asm)

## PLE embedding and short convolution

| Kernel | Finding and candidate |
| --- | --- |
| `_ple_ngram_ids_kernel` | Generates eight bigram and eight trigram hashes per token. Request-boundary search and EOS checks precede a dynamic signed 64-bit modulus. The SASS has three CTA barriers and calls `__cuda_sm20_rem_s64` at `0x1080`. The per-head divisor table is persistent. Test exact precomputed reciprocals with correction and reuse request-position metadata. Preserve signed remainder, overflow and EOS semantics. [Source](qwen4-light/py/vllm/models/qwen4_exp/common/ops/ple.py#L45) · [SASS](qwen4-light/asm/triton/_ple_ngram_ids_kernel/731ac9d6.asm) |
| `_ple_gate_kernel` | The 2,048-channel specialization uses 64 registers, 28 shuffle sites, seven CTA barriers and three reciprocal-square-root sites. Key and query square sums are independent. Pair them in one reduction to test whether shared exchange and synchronization decrease. Each stream CTA also requests the same value row. Preserve staged BF16 roundings and measure cache reuse before restructuring the streams. [Source](qwen4-light/py/vllm/models/qwen4_exp/common/ops/ple.py#L211) · [SASS](qwen4-light/asm/triton/_ple_gate_kernel/d218dd7c.asm) |
| `_ple_conv_kernel` | Prefill and spec repeat the same token-to-request search and state lookup across 16 channel CTAs per token. The prefill capture has 16 scalar `LDG.E.U16` sites at strided weight taps. Reuse prepared metadata, or tile nearby tokens so they can share the metadata, weights and dilation-spaced activations. A tap-major weight layout makes each tap contiguous across channels. Source for ordinary one-token decode also shifts the nine-row window in place. Eight reads plus nine writes of an 8,192-channel BF16 row request 272 KiB per initialized slot before cache reuse, excluding the new input read. A circular window would cut that traffic and requires matching checkpoint and rollback semantics. [Source](qwen4-light/py/vllm/models/qwen4_exp/common/ops/ple.py#L323) · [Prefill SASS](qwen4-light/asm/triton/_ple_conv_kernel/55fc5362.asm) |
| `_ple_conv_writeback_kernel` | Prefill and spec use a second launch to keep state reads ahead of overlapping writes. All four variants use 28 registers with zero local memory. Prefill has nine vector store sites and spec has twelve word store sites. Short spec chunks can mask off tail stores. A circular state or a long-prefill path that writes the new window directly could reduce old-state traffic. Verify every accepted-token count before changing the writeback. [Source](qwen4-light/py/vllm/models/qwen4_exp/common/ops/ple.py#L457) · [Spec SASS](qwen4-light/asm/triton/_ple_conv_writeback_kernel/dc876765.asm) |
| `_lookup_ple_embedding_from_pinned_kernel` | A four-warp CTA issues byte loads and stores for a 128-byte FP8 head row. The capture has 14 registers with zero local memory and uses `LDG.E.U8` and `STG.E.U8`. Test vector copies and several rows per CTA, preserving zero-fill for IDs outside the local shard. Measure the effect on prefetch overlap separately from copy throughput. The dispatch also copies selected rows out of its reusable prefetch buffer and casts/scales FP8 rows before projection. A fused consumer could save that materialization if graph replay and stream lifetime allow it. [Lookup](qwen4-light/py/vllm/models/qwen4_exp/common/ngram_embedding.py#L659) · [Prefetch](qwen4-light/py/vllm/models/qwen4_exp/common/ngram_embedding.py#L844) · [SASS](qwen4-light/asm/triton/_lookup_ple_embedding_from_pinned_kernel/dc13b49c.asm) |
| `_lookup_nvfp4_ple_embedding_kernel` | The offline 128-element build emits two U8 table-load sites, a software scale-decode `MUFU.EX2` and a BF16 store. Two output lanes address each packed byte and 16 address each scale byte. Load and unpack a byte once, decode the E4M3 scale once per group, and broadcast it. Check signed zero, special values and rounding when testing native FP8 conversion. This entry is outside the FP8 capture. [Source](qwen4-light/py/vllm/models/qwen4_exp/common/ngram_embedding.py#L589) · [SASS](qwen4-light/asm/triton/_lookup_nvfp4_ple_embedding_kernel/source-only.asm) |

## Hyperconnections

| Triton kernel | Finding and candidate |
| --- | --- |
| `_grouped_gemma_rmsnorm_kernel` | One CTA per token and stream reduces 2,048 values using shuffles, a shared exchange, one barrier and one reciprocal square root. A single token fills four CTAs. Try warp-per-stream or fusing with a consumer for skinny decode. The Gemma affine already lowers to an FMA. [Source](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/hc.py#L25) · [SASS](qwen4-light/asm/triton/_grouped_gemma_rmsnorm_kernel/79dd6dc8.asm) |
| `_hc_silu_kernel` | The standalone rank-256 epilogue loads the BF16 projection, scales it, computes SiLU and writes BF16. It has no CTA barrier. Where dispatch still uses it, a fused GEMM epilogue can save the launch and intermediate traffic. The CuTe low-rank epilogue preserves the pre-SiLU BF16 rounding. [Source](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/hc.py#L94) · [SASS](qwen4-light/asm/triton/_hc_silu_kernel/743fbd64.asm) |
| `_hc_gate_mix_kernel` | The four-stream loop unrolls eight gate and activation load sites and 16 exponentials without a CTA barrier. Thor's separate up GEMM and mixer write and read an 8,192-element BF16 gate tensor, a 32 KiB logical round trip per token. A fused Thor implementation could avoid it. Match the gate rounding and stream accumulation order. [Mixer](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/hc.py#L138) · [Dispatch](qwen4-light/py/vllm/models/qwen4_exp/nvidia/hyperconnection.py#L214) · [SASS](qwen4-light/asm/triton/_hc_gate_mix_kernel/7443d9cd.asm) |
| `_hc_combine_kernel` | A token's four feature tiles each read and compute the same scalar shared-expert gate and injection gates. A smaller tile would expose more parallelism and repeat the scalar work more often. The current tile broadcasts one routed load across streams. Preserve that reuse when comparing alternatives. [Source](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/hc.py#L402) · [SASS](qwen4-light/asm/triton/_hc_combine_kernel/d686b8b8.asm) |
| `_hc_combine_norm_kernel` | Each stream CTA loads four injection logits, applies sigmoid, then selects the one it needs by masked reduction. Load the selected logit directly and evaluate one sigmoid. Stream CTAs also repeat routed/shared row loads. Three CTA barriers survive across the captured variants. Try a flat RMS tile and keep the raw residual and normalized output, both of which have consumers. [Source](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/hc.py#L543) · [SASS](qwen4-light/asm/triton/_hc_combine_norm_kernel/6d3d105c.asm) |
| `_hc_up_gate_mix_triton_kernel` | The offline SM110a build of the SM90 path uses a 64×128×32 tensor-core tile and 125 registers with zero spills. Of 49 static CTA barriers, 35 map to converting gate and activation layouts for the four-stream mix. The tiled dot also executes padded rows for skinny batches. Before porting this path to Thor, test a layout that emits matching stream features together and use a separate small-M configuration. [Source](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/hc.py#L279) · [SASS](qwen4-light/asm/triton/_hc_up_gate_mix_triton_kernel/source-only.asm) |

### CuTe down projection and SiLU

- **FMA, M=1–4.** Each 128-thread CTA computes one of 260 output columns. The compiler emits 64 dependent scalar BF16-input FMA sites per token and thread, followed by warp shuffles, shared reduction and a thread-zero epilogue. M=1 prefetches eight static weight vectors before the dependency wait. M=2–4 load after that wait and reuse the CTA's weight row across tokens. Each output CTA requests the same activation rows. The full weights are about 4.06 MiB per invocation, with external traffic depending on cache reuse. Tiling two columns per CTA could amortize activation requests. A staged schedule could shorten live ranges. The native cubins allocate 72, 110, 146 and 168 registers per thread as M increases, with zero spill slots. The compile call requests a 64-register cap and the emitted allocations exceed it. Use the actual allocations when estimating occupancy. [FMA source](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_fma.py#L203) · [Compile request](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py#L85) · [M=1 SASS](qwen4-light/asm/cute/hc-down-silu-fma-1-8192-128.asm) · [M=4 SASS](qwen4-light/asm/cute/hc-down-silu-fma-4-8192-128.asm)
- **MMA, split-K=6.** The 256-thread CTA has four copy warps and four tensor-core warps. At K=8,192 and tile K=256, two ranks process six K tiles and four ranks process five. The four- and five-stage N=16 variants request 64–80 KiB of A/B staging before other storage and report 11,264 static shared bytes. The five-stage N=8 variant requests 60 KiB of staging and reports 6,144 static bytes. N=8 also raises the number of cluster columns from 17 to 33. Include the launch-time shared memory and stage count when benchmarking occupancy and latency. These configurations reuse an SM100f dispatch table tuned for a larger matrix. [MMA tiling](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_mma.py#L65) · [Dispatch table](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py#L27)
- **Every split CTA repeats the MMA epilogue.** Each CTA broadcasts its partial to all six ranks, including itself. That gives 36 distributed shared-memory stores per output slot across the cluster. After the cluster barrier, all six CTAs reduce the same partials, run the same SiLU, and store the same valid BF16 output elements. The final store predicates check output bounds. They have no split-rank leader check. Start by giving one CTA ownership of the epilogue, then test reducing the exchange to transfers needed by that owner. Preserve split order, BF16 rounding and shared-memory lifetime through the cluster synchronization. [Partial exchange and epilogue](qwen4-light/py/vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_mma.py#L469) · [N=16 SASS](qwen4-light/asm/cute/hc-down-silu-mma-6-4-16.asm) · [N=8 SASS](qwen4-light/asm/cute/hc-down-silu-mma-6-5-8.asm)

## Thor override experiments

The [Python overrides](fixes/) are opt-in through `./run-qwen4.sh --qsa-fixes` from the repository root. The launcher defaults to a 524,288-token context including the response. The experiments keep the main KV cache in BF16 and the compressed QSA index in FP8.

| Change | SM110 kernel measurement | Equivalence checks |
| --- | --- | --- |
| [Sort small MoE batches once](fixes/vllm/model_executor/layers/fused_moe/moe_align_block_size.py) | At three tokens, eight routes per token and 16 rows per block, alignment fell from 5.08 to 1.75 µs. The gain for the complete expert path varied with expert reuse. | Bitwise results through vLLM's modular `TritonExperts` at 2, 3, 6, 9 and 12 tokens. |
| [Precompute PLE hash reciprocals](fixes/vllm/models/qwen4_exp/common/ops/ple.py) | Three-token hashing fell from 1.59 to 1.34 µs. At 4,096 tokens it fell from 6.53 to 5.13 µs. | Exact IDs across EOS, ragged and padded requests, signed 64-bit extremes, and CUDA graph replay. |
| [Load one HC injection logit](fixes/vllm/models/qwen4_exp/nvidia/ops/hc.py) | At 12 tokens, combine and normalization fell from 2.45 to 2.17 µs. Large batches keep the existing layout. | Bitwise residual and normalized outputs with and without a shared expert. |
| [Give the HC split-K epilogue one owner](fixes/vllm/models/qwen4_exp/nvidia/ops/cute_dsl/_hc_down_silu_mma.py) | At 33 tokens, the down projection fell from 33.02 to 27.92 µs. | Bitwise output across all three shipped MMA tilings. |

At 524,288 tokens a query can see 131,072 compressed keys. A full scoring row requests 16 MiB of FP8 key data and writes 512 KiB of FP32 logits before top‑k. The shared-page lookup candidate slowed the four-request scorer from 172.90 to 193.08 µs and was discarded. Wider tiles and larger launch grids did not establish a consistent win across decode batch shapes. The next long-context experiment is a bounded exact top‑k over score tiles, with explicit tie checks and matched cold and prefix-cached prefill timings.

A snapshot captured before the HC epilogue change started with a 524,288-token limit and 1,267,463 reported KV token slots. It served the fixed short and 64K prompts at median decode rates of 50.2 and 50.6 tok/s for short decode and prefix-cached 64K decode, respectively. The short output digest matched the control. The 64K output digests differed. The snapshot benchmark exercised 64K prompts, and separate kernel checks replayed the same CUDA graph at 524,288 tokens. [Serving samples](../kernels/qwen4/tuning/results/qsa-fixes.json)

## Wider SM110 assembly review

I reassembled 55 additional archived variants with the pinned image's `ptxas` for `sm_110a` and inspected them with `nvdisasm --print-line-info`. The counts are static instruction sites from the reproduced binaries.

| Area | Finding |
| --- | --- |
| GDN MTP decode | Every live candidate writes a full FP32 recurrent state. With three live query rows, one request loads one 2 MiB state and writes three per GDN layer. Across 30 layers that is up to 240 MiB of logical state traffic per verification step. The compiled update also has 94 shuffle sites and 10 CTA-barrier sites. The V tiles repeat Q/K loads and normalization. [Update PTX](../kernels/qwen4/ptx/triton/46d55af78a622c3b2b716f43c129dc3aeaf2538399d704aaafe33f87435ff4b7/fused_sigmoid_gating_delta_rule_update_kernel.ptx) |
| GDN long prefill | The recurrence writes a 1 MiB BF16 state per 64-token chunk for the output kernel to read. At 524,288 tokens that is 16 GiB of logical intermediate traffic per layer. One state variant also uses 255 registers and a 456-byte stack, with 159 local-load and 177 local-store sites. Reassembly covers autotune variants. The active winner needs a runtime trace. [State PTX](../kernels/qwen4/ptx/triton/e89802fd776a0cb44bddbb1a6d6526bb3012a1c6b5349487bd0ca38088b551b7/chunk_gated_delta_rule_fwd_kernel_h_blockdim64.ptx) · [Output PTX](../kernels/qwen4/ptx/triton/e2b92b4bcc0ef9e5169291d6c3eb414fdb468f464e729aee8b2130f1520712d6/chunk_fwd_kernel_o.ptx) |
| FP8 MoE | A narrow tile has 64 E4M3-to-FP16 conversion sites and 16 FP16 HMMA sites. A wider variant uses native FP8 tensor-core instructions, with 254 registers per thread and about 72 KiB of launch shared memory. The Tensor Memory Accelerator weight-load gate excludes SM110. Enabling it in a temporary build preserved bitwise output and reduced the three-token spread-routing expert probe from 333 to 303 µs. [Weight-load dispatch](../kernels/qwen4/py/vllm/model_executor/layers/fused_moe/fused_moe.py#L972) · [Narrow PTX](../kernels/qwen4/ptx/triton/f6c399aafc7262ebf120419494e5ca3b586de355909c0fff3b2dfa804061e7a3/fused_moe_kernel.ptx) |
| Greedy sampling | Separate maximum and index reductions produced four CTA barriers and 21 shuffle sites. Returning both from one reduction lowered those counts to two and 14. The override preserved first-index ties, NaN handling and all-`-inf` rows. The FP32 248,320-vocabulary probe improved from 3.65 to 3.38 µs at one row and from 16.24 to 15.32 µs at 12 rows. [Override](fixes/vllm/v1/worker/gpu/sample/greedy_argmax.py) |

### Precision tests

The separate expert test was consistent with a bandwidth advantage for FP8. Across the tested batch sizes it ran 1.9–2.2× as fast as the pre-dequantized BF16 path. [Expert precision results](../kernels/qwen4/tuning/results/precision-experts.json)

The QSA decode test used MTP width three, a 272-row compressed page, identical represented Q/K values, and the same CUDA graph and top-k shapes for each format. All variants matched visible FP32 scores and selected score values. At 524,288 tokens a pre-dequantized BF16 cache doubles the logical key scan from 16 to 32 MiB per full request. Casting inside the kernel keeps the FP8 cache, but the one-warp binary retains 153 E4M3-to-FP16 conversion sites and adds 306 FP16-to-BF16 conversion sites before BF16 HMMA.

| Contexts per replay | FP8 | FP8 storage with BF16 math | Pre-dequantized BF16, best of one and two warps |
| --- | ---: | ---: | ---: |
| One at 524,288 | 104.7 µs | 118.9 µs | 158.1 µs |
| Two at 524,288 | 249.0 µs | 299.0 µs | 412.8 µs |
| One at 524,288 and three at 65,536 | 139.0 µs | 216.7 µs | 240.3 µs |

There was a stronger case for testing BF16 storage in GDN. Keeping FP32 arithmetic and halving the stored recurrent state reduced the synthetic update from 17.9 to 12.6 µs for one request and from 111.7 to 39.2 µs for four. It changed outputs after repeated updates, with approximately 0.20–0.28% relative RMS difference after 256 synthetic verification steps. The CUDA post-convolution recurrence and norm reduced latency from 24.7 to 18.1 µs for one request with FP32 state, but it also changed some BF16 outputs. These are candidates for long-prefix and MTP-acceptance tests. A compact journal of speculative state updates would target the same traffic while retaining the checkpoint's FP32 storage semantics.

## Thor fast profile

Run this from the repository root.

```bash
./run-qwen4.sh --thor-fast
```

The profile combines the Python overrides, measured Thor expert tiles, two MTP proposals, and an 8,192-token scheduling budget. At the default 524,288-token context it uses the measured 28.21 GiB KV reservation. The context includes the response. A different `MAX_MODEL_LEN` leaves the KV reservation to vLLM unless `QWEN4_KV_CACHE_BYTES` is set. The production trial with that reservation reported capacity for 1,267,463 KV tokens. [Serving configuration](../kernels/qwen4/tuning/README.md)

| Technique | Implementation and evidence |
| --- | --- |
| Read packed GDN inputs directly | In speculative decode, the recurrence consumes views of Q, K, V and the two gate inputs. It uses their token strides and keeps the original recurrence and FP32 state. The one-request, three-query probe went from 28.66 to 19.52 µs. Four requests went from 109.55 to 102.56 µs. Outputs and recurrent state matched bit for bit across accepted lengths, ragged and padded batches, and CUDA graph replay. [GDN kernel](fixes/vllm/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py) |
| Use TMA selectively for FP8 expert weights | The SM110 override enables the existing descriptor path for single-row Qwen4 decode. The complete modular expert path went from 72.43 to 68.31 µs in one comparison, from 67.66 to 66.92 µs on repeat, and from 68.07 to 67.79 µs with the final guard. Gate/up and down outputs matched bit for bit under CUDA graph replay. Multi-row comparisons had routing-dependent regressions. [Expert dispatch](fixes/vllm/model_executor/layers/fused_moe/fused_moe.py) |
| Keep the faster precision per operation | Keep FP8 for expert weights and the QSA index. Keep BF16 for the main KV cache and checkpoint FP32 for recurrent state. Casting FP8 index operands to BF16 still performs the FP16 unpack, and storing BF16 doubles the QSA key bytes. |
| Treat instruction reductions as hypotheses | Reusing the normalized QSA rotary inputs matched BF16 and FP8 outputs. It saved about 3% in two larger prepare probes and regressed smaller or MTP-reuse cases. The shipped path keeps the previous loads. |

### Numerical experiments

These settings are separate benchmark arms. The packed Triton GDN path is the fast profile's default.

```bash
QWEN4_GDN_DECODE_KERNEL=cuda ./run-qwen4.sh --thor-fast
QWEN4_GDN_STATE_DTYPE=bfloat16 ./run-qwen4.sh --thor-fast
```

CUDA fuses post-convolution recurrence and gated RMSNorm. BF16 state halves recurrent-state storage while the Triton update still computes in FP32. Both changed outputs in synthetic tests. Compare output agreement and acceptance by proposal position before using either for long-context serving.

### Serving comparison

Use the same image, checkpoint, scheduling budget, KV bytes, prompt IDs and requested output length. Include a short decode, a cold long prefill, a prefix-cached repeat and a concurrent short decode during long prefill. Record first-token latency, decode rate, tail token gaps, output digests and MTP acceptance. Run one server at a time for a matched throughput measurement.

```bash
python3 kernels/qwen4/tuning/bench_serve.py \
  --out /tmp/qwen4-thor-fast-512k.json \
  --long-tokens 524096 --request-timeout 1800 --repeats 1 --mixed-repeats 1
```

The 524,096-token body leaves room for the prompt framing and benchmark response. The long HTTP timeout covers cold prefill. Kernel measurements above and earlier serving snapshots are separate comparisons.

## Reproduce the artifacts

Run from the repository root with the archived image available locally. Triton 3.8.0 emits PTX 9.2 for the standalone CUDA 13.2 assembler. CuTe DSL 4.8.0 emits its own PTX and matching cubins. Both use the image's bundled `nvdisasm` for SASS. The container runs offline with no GPU devices or model weights.

```sh
docker run --rm --runtime=runc --user "$(id -u):$(id -g)" \
  -v "$PWD:/work" -w /work -e CUDA_VISIBLE_DEVICES= \
  -e TRITON_CACHE_DIR=/tmp/triton -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint sh \
  sha256:b20a53a612d55298b1c4fe27af64c9e41216928120adce6166129fbd0cfb56a2 \
  -eu -c '
    python3 kernel/qwen4-light/compile_triton.py
    python3 kernel/qwen4-light/compile_cute.py --cubin-dir /tmp/qwen4-cubins
    python3 kernel/qwen4-light/disassemble.py --cute-cubins /tmp/qwen4-cubins \
      --nvdisasm /usr/local/lib/python3.14/dist-packages/triton/backends/nvidia/bin/nvdisasm
  '
```
