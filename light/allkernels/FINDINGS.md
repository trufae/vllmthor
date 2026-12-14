# Thor assembly findings

Reviewed all 23 native `sm_110a` SASS listings under [asm](asm/README.md), covering 14 entry points, and checked their archived Triton sources and launchers. Findings have stable IDs. The new GPU probes used NVIDIA Thor, PyTorch 2.13.0+cu130 and Triton 3.7.1.

The saved Pocket Mai profile recorded 480 small-route launches totaling 1.4146 ms, about 0.22% of the 643.02 ms summed kernel time. Humming expert projections accounted for 206.40 ms of 531.72 ms of GPU activity and fall outside these listings. The trace lacks the route launch dimensions, and the profiled task failed its independent grade. The proposed optimizations below have instruction-level evidence or isolated timings. Changing a serving default would require matched, graded Pocket Mai runs. [Raw profile](../experiments/results/sm110-decode-kernel-profile.json) · [Capture and task outcome](../experiments/doc/experiment-sm110-profile.md)

## Performance findings

### ROUTE3 · Every small-route output block repeats the sort

**Medium · Static work duplication.** Each CTA loads all IDs at `0070`, sorts by expert and original position, scans the boundaries and emits a single output block. At 64 routes, 128 experts and eight rows per block, 64 CTAs repeat that work even on an all-equal input that needs eight blocks with valid rows. The listing has 19 static barrier sites. The eight-route variant repeats the sort eight times and already has zero CTA barrier sites.

Compare sorting once and writing multiple blocks per CTA. Include the cost of emitting padding and the reduced write parallelism. The current `N <= B` specialization already skips the general offset scan. [64 routes](asm/light/kernels/_small_routes_n64.ptx.asm#L46) · [8 routes](asm/light/kernels/_small_routes_n8.ptx.asm#L46) · [Previous routing measurements](../experiments/results/small-route-alignment.json)

### ROUTE4 · Shared alignment scans each chunk once per expert

**Medium · Static work duplication.** With 512 routes and 128 experts, 256 CTAs each scan one 256-route chunk, for 65,536 logical expert–route comparisons. Every CTA computes stable ranks and a subtotal, after which a single prefix CTA processes the entire subtotal matrix. The scatter reads the IDs again. The count pass has four static CTA barrier sites.

Compare a per-chunk histogram with stable local ranks and a hierarchical prefix for long inputs. Measure the three launches together, including scratch traffic and skewed expert distributions. [Count](asm/inkling_kernels/_count_routes_prefill.ptx.asm#L37) · [Prefix](asm/inkling_kernels/_prefix_chunks.ptx.asm#L39) · [Scatter](asm/inkling_kernels/_scatter_routes.ptx.asm#L55) · [Launch](py/inkling_kernels/alignment.py#L98)

### ROUTE5 · The shared prefix CTA exhausts shared memory as route counts grow

**Medium · Reproduced launch failure.** `_prefix_chunks` scans the entire power-of-two chunk-by-expert matrix in one CTA. With 128 experts and eight rows per block, 65,536 contiguous routes fit. Adding one route grows the chunk axis from 256 to 512. Triton requests 262,144 bytes of shared memory, above the reported 232,448-byte limit. The same failure occurs at 131,072 routes. Use a bounded or hierarchical scan for larger batches. The archived two-chunk specialization shows the smaller working case. [Prefix SASS](asm/inkling_kernels/_prefix_chunks.ptx.asm#L39) · [Launch](py/inkling_kernels/alignment.py#L114)

### ROUTE6 · Small routing reduces a known position and uses signed arithmetic on nonnegative keys

**Low · Extra instructions.** The 64-route listing performs another reduction to get the expert after it already knows `start`. It also emits signed quotient and remainder corrections when decoding the nonnegative key. Try a bounded gather at `start` and unsigned shifts and masks for the key fields. Preserve the unused-block sentinel and check non-power-of-two output block sizes. [Reduction](asm/light/kernels/_small_routes_n64.ptx.asm#L431) · [Signed decode](asm/light/kernels/_small_routes_n64.ptx.asm#L486) · [Key construction](py/light/kernels/routes.py#L18)

### GEMV4 · Folded Q8 projections compute 16 tensor-core rows for one position

**Medium · Static tile utilization.** The three folded listings issue `HMMA.16816.F32.BF16` with one live position in a 16-row tile. The base variants use seven live positions. The masks limit loads and output stores, while the MMA computes the full tile. Compare a single-position reduction against the packed and indexed folded heads separately, checking BF16 outputs and token choices. The previous packed benchmark measured 164.42 µs for seven folded calls and 293.18 µs for the seven-position base. Both timings also include weight traffic and conversions. [INT8 fold](asm/inkling_kernels/_gemv_q8_kernel_int8_fold.ptx.asm#L425) · [FP8 fold](asm/inkling_kernels/_gemv_q8_kernel_fp8_fold.ptx.asm#L417) · [Indexed fold](asm/light/experiments/runtime/kernels/_indexed_q8_fold.ptx.asm#L281) · [Projection timings](../experiments/doc/experiment-dspark-selection.md#fusing-selection)

### INDEX2 · Indexed projection repeats shortlist lookup and weight gathering

**Medium · Conditional on request-local shortlists.** Each indexed base or fold launch loads the slot and ID row before gathering full-vocabulary weights. The `rows` caller also gathers the complete local ID table for winner remapping, which only uses one ID per request per step. Partial final tiles also use token zero in padding lanes and load its weights and metadata before masking the output.

Compare remapping only the winning IDs, masking padding reads, and packing reusable weights during refresh as separate changes. Include refresh and slot movement. The prior 32K batch-four probe measured 1,327 µs for the base and 70 µs for the fold, with all 12 packed-reference comparisons matching. [Indexed base](asm/light/experiments/runtime/kernels/_indexed_q8_base.ptx.asm#L65) · [Indexed fold](asm/light/experiments/runtime/kernels/_indexed_q8_fold.ptx.asm#L63) · [Remap caller](py/light/experiments/runtime/kernels/batch_vocab.py#L47) · [Raw benchmark](../experiments/results/batch-indexed-q8.json)

### ROWS2 · Every row-copy tile reloads the same indices

**Low · Static work duplication.** Width 2,304 with block 128 launches 18 CTAs per changed row. Every tile reloads its token and destination at `0090` and `00d0`. Only two tiles handle the rank-256 fields, and one handles the scalar metadata. Compare assigning multiple tiles to a CTA on realistic refresh sizes. The previous Thor benchmark measured 18.30 µs at 16 changed rows for both block 128 and block 256. [Row-copy SASS](asm/light/experiments/runtime/kernels/_replace_rows.ptx.asm#L47) · [Refresh timings](../experiments/doc/experiment-shortlist-row-kernel.md)

### SCORE4 · Every score CTA stages the same latent vector through shared memory

**Low · Conditional on the fitted drafter.** Each of the 768 score CTAs stages the 512-byte latent via `STSM` at `03d0`, a barrier at `03e0` and `LDS.128` at `03f0`. The weights account for 6 MiB of logical reads per pick, so check both bandwidth and barrier stalls. Try reading the latent directly in the multiplication layout while preserving the FP32 reduction order. [Score SASS](asm/light/kernels/_score.ptx.asm#L110)

### SCORE5 · The final shortlist score is written to shared memory and never read

**Low · Dead store and reduction handoff.** In `_choose`, `07d0` writes the final score and `07e0` writes the index. After the barrier at `0800`, only the index is read at `0810`. Test letting the merging warp do the vocabulary lookup and count update directly. Check for removal of the final barrier and measure several dependent picks. [Choose SASS](asm/light/kernels/_choose.ptx.asm#L205)

### PICK2 · Greedy selection evaluates a general softcap and carries score and index separately

**Low · Conditional on the fused selector.** `_local_winners` emits extreme-divisor checks for the runtime cap, then exponential, reciprocal and polynomial paths for each BF16 column. It writes a separate FP32 score and int32 index per tile, and the second stage loads the winning index before mapping the ID. Compare specializing the deployed positive cap and using a single ordered score/index key. A 32-bit key fits the rounded BF16 score and 16-bit index for the 32K specialization. Preserve signed-zero ties, NaNs and padding.

A prior direct `tanh.approx.f32` substitution changed 1,504 BF16 output patterns and flipped a 32K winner at cap 30. The existing fused selector saved 17.62 µs across seven captured picks, while matched served runs reached 52.94 checked tok/s versus 53.11 for stock. [Softcap SASS](asm/light/experiments/runtime/kernels/_local_winners.ptx.asm#L86) · [Winner reads](asm/light/experiments/runtime/kernels/_target_winner.ptx.asm#L122) · [Approximation counterexample](../experiments/asm/doc0/PERFORMANCE.md) · [Pocket Mai comparison](../experiments/doc/experiment-dspark-selection.md)

### CONS2 · Consensus loads continuations on misses and issues two global atomics

**Low · Miss-path work.** Four scalar loads fetch the 16-byte bucket key. The source continuation and original draft load at `02a0` and `02b0` before the match predicate. The atomics at `04d0` and `0630` run even for zero increments and carry GPU-scope memory barriers. Test an aligned vector key load, a uniform miss branch and predicating zero increments independently. Changing atomic ordering requires checking reset, writers and readback. Measure both hit-heavy and miss-heavy workloads because branching can serialize the continuation read on hits. [Consensus SASS](asm/light/experiments/runtime/kernels/_complete.ptx.asm#L85) · [Statistics reset](py/light/experiments/runtime/kernels/consensus.py#L60)

### DRAFT1 · Both draft depths repeat overlapping history reads and widen the comparisons

**Medium · Conditional on extended depth.** All four variants contain 32 predicated history load sites for the four suffix positions. Neighboring endpoints refer to overlapping history positions. The int32 history comparisons against int64 draft IDs require paired comparisons and a long predicate-to-rank conversion. Baseline predication already suppresses deeper loads after a mismatch, so evaluate shuffle-based reuse and halo loads across match densities.

Compare one int32 representability check per draft token and direct rank updates, keeping wide addresses and the original int64 fallback. Preserve longest match followed by newest occurrence. The prior batch-one full-window medians without metrics were 10.95 µs at depth eight and 11.15 µs at depth nine. [Depth 8](asm/light/experiments/runtime/kernels/extend_draft_depth8.ptx.asm#L97) · [Depth 9](asm/light/experiments/runtime/kernels/extend_draft_depth9.ptx.asm#L96) · [Raw timings](../experiments/results/draft-extension-kernel.json)

### DRAFT2 · Depth nine branches twice on the same match decision

**Low · Duplicated control flow.** The plain depth-nine kernel branches on the same predicate at `21f0` and `2280` around two consecutive int32 continuation loads. The metrics specialization retains this pattern. Test both loads inside one uniform hit branch. The first address only guarantees four-byte alignment. [Plain depth 9](asm/light/experiments/runtime/kernels/extend_draft_depth9.ptx.asm#L741) · [Metrics depth 9](asm/light/experiments/runtime/kernels/extend_draft_depth9_metrics.ptx.asm#L780)

### DRAFT3 · Metrics-enabled extension adds a global atomic per request

**Low · Optional instrumentation cost.** Both metrics variants issue one 64-bit atomic to a shared five-bucket histogram per request. Requests with the same suffix length update the same address. Test batching statistics or using per-request counters when metrics-on latency matters, and verify the histogram against the same drafts. [Depth 8 metrics](asm/light/experiments/runtime/kernels/extend_draft_depth8_metrics.ptx.asm#L773) · [Depth 9 metrics](asm/light/experiments/runtime/kernels/extend_draft_depth9_metrics.ptx.asm#L772)

## Correctness and optimization checks

| ID | Evidence and expected behavior |
| --- | --- |
| **ROUTE1** | **Strided IDs misroute valid tokens.** `reshape(-1)` can preserve stride two. The count, finish, scatter and small-route readers step by one element. Eight routes from an all-expert-zero view of alternating backing IDs produced 16 padded rows versus 8. At 64, 128 and 512 routes the total agreed, but the first block contained even indices instead of consecutive indices. Pack once or pass the stride to each reader. [Small](asm/light/kernels/_small_routes_n8.ptx.asm#L48) · [Count](asm/inkling_kernels/_count_routes_decode.ptx.asm#L62) · [Finish](asm/inkling_kernels/_finish_decode.ptx.asm#L147) · [Scatter](asm/inkling_kernels/_scatter_routes.ptx.asm#L60) |
| **ROUTE2** | **Small alignment narrows int64 IDs before validation.** The pitch is eight bytes, but `0070` loads only the low 32 bits. Seven `-1` routes and one `2**32` produced eight padded rows for expert zero. The expected total is zero. Validate in the original dtype. [Int64 SASS](asm/light/kernels/_small_routes_n8_i64.ptx.asm#L47) |
| **GEMV1** | **Shared Q8 ignores scale and bias strides.** In both INT8 and FP8, a stride-two scale view of logical twos produced `[2, 9, 2, 9]`. With scale 2 and a stride-two bias of logical threes, the result was `[5, 21, 5, 21]` instead of all fives. Pass the strides or pack the vectors at preparation. [INT8 epilogue](asm/inkling_kernels/_gemv_q8_kernel_int8_fold.ptx.asm#L1037) · [FP8 epilogue](asm/inkling_kernels/_gemv_q8_kernel_fp8_fold.ptx.asm#L1008) |
| **GEMV2** | **The unscaled dot can overflow FP32 before returning to the BF16 range.** The packed and indexed INT8 folds returned `inf` with one nonzero activation `2^124`, weight 127 and scale `2^-8`. A float64 product rounded to BF16 gives `1.055074721654277e37`. This is an extreme finite-input case. Prescaling trades headroom against rounding and throughput. [Packed epilogue](asm/inkling_kernels/_gemv_q8_kernel_int8_fold.ptx.asm#L982) · [Indexed epilogue](asm/light/experiments/runtime/kernels/_indexed_q8_fold.ptx.asm#L741) |
| **GEMV3** | **Folded Q8 contracts scale and bias into one rounding.** A dot of 5, FP32 scale 0.7 and BF16 bias −3.5 yields `−2^-24` in the packed and indexed folds versus zero with a separately rounded FP32 multiply and add. This difference matters if exact tie behavior against that reference is required. [INT8 FFMA](asm/inkling_kernels/_gemv_q8_kernel_int8_fold.ptx.asm#L1088) · [FP8 FFMA](asm/inkling_kernels/_gemv_q8_kernel_fp8_fold.ptx.asm#L1060) · [Indexed FFMA](asm/light/experiments/runtime/kernels/_indexed_q8_fold.ptx.asm#L779) |
| **INDEX1** | **Indexed Q8 assumes packed IDs, slots, scales and biases.** A strided ID table changed projections. A strided slot vector returned `[1, 2]` instead of `[1, 3]`. Strided scales and biases gave `[0, 3, 8, 15, 24]` instead of `[0, 6, 16, 30, 13]`. The ordinary caller builds packed slots and ID tables. Carry both table strides and the vector strides or normalize the metadata. [Slot and ID reads](asm/light/experiments/runtime/kernels/_indexed_q8_fold.ptx.asm#L58) · [Scale and bias reads](asm/light/experiments/runtime/kernels/_indexed_q8_fold.ptx.asm#L391) |
| **ROWS1** | **Strided refresh positions update the wrong slots.** Positions `[0, 1, 2, 3][::2]` and replacement IDs `[4, 5]` wrote `[4, 5, 0, 0]` instead of `[4, 0, 5, 0]` in the ID map and all six row buffers. Tokens and the writable ID map also use unit strides. Carry the strides or require packed metadata. [Loads](asm/light/experiments/runtime/kernels/_replace_rows.ptx.asm#L52) · [ID store](asm/light/experiments/runtime/kernels/_replace_rows.ptx.asm#L190) |
| **SCORE1** | **Fused penalty subtraction breaks an eager FP32 tie.** Base `[0, 3.5]`, counts `[0, 5]`, zero fold and bias, and penalty 0.7 tie in the eager oracle. `FFMA` leaves row 1 at `+2^-24`. The kernel chose token 1 and counts `[0, 6]` instead of token 0 and counts `[1, 5]`. The archive's rounded-product probe restored the eager result. [Score FFMA](asm/light/kernels/_score.ptx.asm#L338) · [Count update](asm/light/kernels/_choose.ptx.asm#L255) · [Correction probe](asm/README.md#correctness-findings-reproduced-on-thor) |
| **SCORE2** | **FP32 cancellation changes the winner even without a penalty contribution.** With an all-ones latent, put `+2^32`, `−2^32` and `1` at folded columns 139, 105 and 14 of row 1. Row 0 scores 0.5. The kernel chose row 0 and incremented its count. The eager FP32 reduction and the exact sum give row 1 a score of 1, so the reference chooses row 1. Preserve reduction order for exact equivalence. [Local accumulation](asm/light/kernels/_score.ptx.asm#L132) · [Reduction tree](asm/light/kernels/_score.ptx.asm#L233) |
| **SCORE3** | **Unsupported ranks are returned as compiler errors.** `tl.arange(0, RANK)` requires a nonzero power-of-two extent. Rank 0 and rank 3 fail, while rank 4 passes. Pad and mask the reduction or validate rank at the wrapper. The archived rank-256 specialization compiles. [Initialization and wrapper](py/light/kernels/shortlist.py#L8) |
| **PICK1** | **Zero softcap silently changes the ranking.** A BF16 row `[0, 10, 100]` with IDs `[100, 101, 102]` returned 101 at cap zero and 102 at cap 30. Zero division makes the zero input NaN and collapses positive inputs to equal zero after scaling. Require a finite positive cap or define a disabled-cap path. The deployed model uses cap 30. [Reciprocal path](asm/light/experiments/runtime/kernels/_local_winners.ptx.asm#L86) · [Launcher](py/light/experiments/runtime/kernels/selection.py#L37) |
| **CONS1** | **Hash collisions suppress both unambiguous matches.** The direct-mapped builder clears a bucket when two distinct spans land there. Both exact keys `[1, 2, 3, 4]` and `[65537, 2, 3, 4]` missed and left counters `[0, 0]`. Keeping only the first span restored its four-token continuation and counters `[1, 4]`. Resolve collisions while continuing to reject genuinely ambiguous continuations. [Hash and equality](asm/light/experiments/runtime/kernels/_complete.ptx.asm#L69) · [Builder](py/light/experiments/runtime/kernels/consensus.py#L69) |

The earlier performance review used a different snapshot. The current shortlist masks NaNs and limits its winner to valid rows. The current selector preserves base, bias and ID strides, and the current score accepts fold strides. The existing exact-ID tests cover those changes. [Earlier review](../experiments/asm/doc0/PERFORMANCE.md) · [Current follow-up](../experiments/doc/experiment-production-selection.md) · [Current Thor controls](asm/README.md#checks-that-passed)

## Reproduce

Run the [review script](test/review_asm.py) from `light/allkernels` in the Thor Python environment. The JSON reports actual and reference results. `matches: false` records a numerical or layout discrepancy. Resource and compilation failures include Triton's error message.

```sh
python test/review_asm.py --list
python test/review_asm.py
python test/review_asm.py ROUTE5 GEMV2 SCORE1 SCORE2
python test/review_asm.py STATIC TIMING
```

`STATIC` counts instruction sites in every listing. `TIMING` uses CUDA events over nine samples of 64 graph-captured invocations for each routing shape and input distribution. The small-route cases reuse their output buffers. The shared case captures the wrapper's count, prefix and scatter sequence. These synthetic baseline timings measure whole alignment for each shape and leave the cost of individual instructions unresolved.

| Routes | Same expert, µs | Spread across experts, µs | All ignored, µs |
| --- | ---: | ---: | ---: |
| 8, small | 6.024 | 5.978 | 6.080 |
| 64, small | 11.414 | 11.351 | 11.432 |
| 512, shared | 22.040 | 22.100 | 21.291 |
