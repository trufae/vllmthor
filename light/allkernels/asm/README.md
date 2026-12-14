# Light and Inkling kernel disassembly on NVIDIA Thor

This directory mirrors the two local providers in [the source archive](../py/). It contains native `sm_110a` SASS for all 14 of their GPU entry points. The 23 listings cover representative specializations, including materially different branches and one diagnostic int64 case. The directory and file names distinguish the provider and specialization. Each header records the source and cubin SHA-256, dtypes, launch arguments and compiler settings. Instruction offsets are local to each listing. [Profiler symbol index](../index.json) · [Which paths the server uses](../../KERNELS.md)

The binaries were built from the archived Python sources on a local NVIDIA Thor (compute capability 11.0) with host Triton 3.7.1 and PyTorch 2.13.0+cu130. CUDA 13.0.39 `nvdisasm -c -g` supplied the instructions, labels and source locations. They describe these host builds. Identifying the exact cubin loaded in a particular server run requires that run’s specialization and compiler. Source paths in the line annotations are relative to `allkernels/` or to the Triton installation.

## Listings

| Source | Thor SASS | What changes between listings |
| --- | --- | --- |
| [Shared route alignment](../py/inkling_kernels/alignment.py) | Count [decode](inkling_kernels/_count_routes_decode.ptx.asm) and [prefill](inkling_kernels/_count_routes_prefill.ptx.asm), [finish decode](inkling_kernels/_finish_decode.ptx.asm), [prefix chunks](inkling_kernels/_prefix_chunks.ptx.asm), [scatter routes](inkling_kernels/_scatter_routes.ptx.asm) | 128 routes use one count chunk and a finish pass. 512 routes use two count chunks, a prefix pass and a scatter. Both use 128 experts and eight rows per block. |
| [Shared Q8 projection](../py/inkling_kernels/gemv_q8.py) | [INT8 base](inkling_kernels/_gemv_q8_kernel_int8_base.ptx.asm), [INT8 fold](inkling_kernels/_gemv_q8_kernel_int8_fold.ptx.asm), [FP8 fold](inkling_kernels/_gemv_q8_kernel_fp8_fold.ptx.asm) | Seven base positions at width 2,304, or one position at width 256 with bias. FP8 changes weight conversion before the BF16 multiply. |
| [Small routes](../py/light/kernels/routes.py) | [8 routes](light/kernels/_small_routes_n8.ptx.asm), [64 routes](light/kernels/_small_routes_n64.ptx.asm), [8 int64 routes](light/kernels/_small_routes_n8_i64.ptx.asm) | At eight routes each expert fits in one block. At 64 the kernel scans for extra block starts. The int64 case exposes the narrowing finding below. |
| [Fitted shortlist](../py/light/kernels/shortlist.py) | [Score](light/kernels/_score.ptx.asm), [choose](light/kernels/_choose.ptx.asm) | 12,288 candidates produce 768 tile winners. The second stage returns a token and updates its count. |
| [Request-indexed Q8 projection](../py/light/experiments/runtime/kernels/batch_vocab.py) | [Base](light/experiments/runtime/kernels/_indexed_q8_base.ptx.asm), [fold](light/experiments/runtime/kernels/_indexed_q8_fold.ptx.asm) | Each slot has its own 32,768 vocabulary rows. Only the fold adds bias. |
| [Shortlist row copy](../py/light/experiments/runtime/kernels/vocab_rows.py) | [Replace rows](light/experiments/runtime/kernels/_replace_rows.ptx.asm) | Copies six tensors and the ID map, with base width 2,304, fold rank 256 and 128 columns per tile. |
| [Fused selection](../py/light/experiments/runtime/kernels/selection.py) | [Local winners](light/experiments/runtime/kernels/_local_winners.ptx.asm), [target winner](light/experiments/runtime/kernels/_target_winner.ptx.asm) | Apply the BF16 softcap in 512-column tiles, then reduce 64 winners and map to the target vocabulary. |
| [Source consensus](../py/light/experiments/runtime/kernels/consensus.py) | [Complete](light/experiments/runtime/kernels/_complete.ptx.asm) | A four-token key selects a candidate continuation from 65,536 buckets. |
| [Draft extension](../py/light/experiments/runtime/kernels/draft_extension.py) | Depth 8 [plain](light/experiments/runtime/kernels/extend_draft_depth8.ptx.asm) and [with counters](light/experiments/runtime/kernels/extend_draft_depth8_metrics.ptx.asm), depth 9 [plain](light/experiments/runtime/kernels/extend_draft_depth9.ptx.asm) and [with counters](light/experiments/runtime/kernels/extend_draft_depth9_metrics.ptx.asm) | Append one or two tokens after searching 1,024 history endpoints. Enabling counters adds a 64-bit atomic histogram update. |

The two `draft.py` files orchestrate calls or patch Python dispatch. `expert_tiles.py` selects Humming configurations. Their callees own the machine code. Triton inlines `_maximum` into the multi-block-per-expert route specialization and `_copy_vector` into the row-copy listing.

## Correctness findings reproduced on Thor

The following checks used the archived implementations and deterministic inputs. The layout checks use ordinary tensor views with valid storage and compare against the same logical values in packed tensors. Typical model-produced scales, route IDs and shortlist tables are packed. The layout results establish which accepted inputs produce wrong outputs. They do not establish how often the live server supplies those inputs.

| Kernel | Input and observed output | Repair and regression check |
| --- | --- | --- |
| Fitted shortlist score | Zero folded weights, latent and bias. Base scores start with `[0, 3.5]`, all others are −8. Counts start with `[0, 5]`, penalty is FP32 0.7 and token IDs equal row indices. Eager FP32 multiplication rounds `0.7 * 5` to 3.5, so both rows score zero and row 0 wins. The `FFMA` at `0c30` leaves row 1 at `+2^-24`. The actual binary selected row 1 and raised its count to 6. | A diagnostic build rounded only the penalty product with `libdevice.mul_rn`. It returned token 0 and counts `[1, 5]`. If eager equivalence is the contract, test both outputs along with ties across tiles. The fused operation has a legitimate single-rounding interpretation, so this is an observable difference from the repository’s oracle. [Reference calculation](../../experiments/check_kernels.py) |
| Small and shared route alignment | Give the kernel the even elements of an alternating int32 buffer `[0,1,0,1,…]`. Every logical route selects expert 0. At 8 routes the small kernel emitted 16 padded rows instead of 8. At 64, 128 and 512 routes its small or shared counterpart put `[0,2,4,6,8,10,12,14]` in the first block. The expected offsets are `[0,1,2,3,4,5,6,7]`. | `reshape(-1)` can retain stride two. Pack once where the wrapper flattens IDs, or pass the stride to every ID reader. The packed control recovered the expected order. Check rows and expert IDs as well as total count, which can agree on a misrouted batch. |
| Small routes with int64 IDs | Seven IDs are −1 and one is `2**32`, all outside a 128-expert table. The int64 specialization uses an eight-byte pitch and a 32-bit load at `0070`. The high bits disappear before validation. It emitted eight padded rows for expert 0. The correct total is zero. | Compare in the input dtype before narrowing valid IDs. Keep the int32 fast path. Check ignored values of both signs alongside valid boundary IDs. [Int64 listing](light/kernels/_small_routes_n8_i64.ptx.asm) |
| Shared Q8 projection | Set one activation and one weight coefficient per row to 1. A stride-two scale view is logically all 2, with 9 in the intervening storage. INT8 and FP8 folded heads returned `[2,9,2,9]` instead of four 2s. With zero weights, a stride-two BF16 bias similarly produced `[3,19,3,19]` instead of four 3s. | Pass scale and bias strides or pack them at preparation time. Packed controls matched in both checks. Keep weight row stride and output dtype independent of scale and bias layout. |
| Indexed Q8 projection | The logical ID row is `0…32767`. Its backing storage interleaves those IDs with their reverse. With one active coefficient per weight row valued `1 + token % 3`, the folded head returned `[1,2,2,1,3,3]` instead of `[1,2,3,1,2,3]`. Only the ID layout changed. | Pass the ID row and column strides or normalize the table when installing it. Compare packed and strided tables, then reorder request slots. The packed control matched the independent row formula across the whole vocabulary. |
| Shortlist row copy | Use `positions = [0,1,2,3][::2]` as a tensor view, replacement tokens `[4,5]`, and a zero-initialized ID map. The kernel produced `[4,5,0,0]` instead of `[4,0,5,0]`. The copied weight rows followed the same wrong destinations. | Packing positions restored the expected slot updates. A separate control checked all six tensors and preserved untouched rows. Also specify or validate token and writable ID strides. For a strided output an explicit stride preserves updates to its owner. |

### Checks that passed

- At 128 and 512 contiguous routes, inputs mixed five experts and ignored routes, with groups extending across chunks. Independent CPU grouping matched every padded row, expert ID and total (136 and 504 padded rows).
- For the 32K base projections, two nonzero coefficients placed at the first and last K positions exercised the partial final K tile. The packed head matched all 229,376 BF16 outputs. Two oppositely ordered ID tables with swapped slots matched all 458,752 indexed outputs.
- The fused selector picked target ID 611 when columns 511 and 512 tied and the ID map started at 100. An all-NaN row produced ID 100. The fitted shortlist returned row zero on an all-NaN input. These controls matter because the older archive predates the valid-row and stride fixes. [Previous review and subsequent fixes](../../experiments/doc/experiment-production-selection.md)
- The consensus kernel replaced exactly two tokens on an exact key hit and recorded `[1,2]` for matches and replacements. Changing the stored key in that same bucket preserved the draft and counters.
- Both draft depths, with metrics on and off, passed an empty history, a repeated four-token match and a two-token match using reordered slots. At depth nine the tails were `[7,7]`, `[18,19]`, and `[13,14]`. Both metrics builds recorded histogram `[1,0,1,0,1]`.

## Optimization questions worth measuring

| Observation in the disassembly | Candidate and deciding measurement |
| --- | --- |
| Every output block in the 64-route specialization repeats the same sort. Its listing has 19 static `BAR.SYNC` sites. The 8-route specialization already omits the general group-offset scan and has zero such sites. General alignment instead scans an input chunk once per expert. | Compare sorting once and emitting several blocks against the existing parallel writers. For longer inputs compare per-chunk histograms plus stable ranks. Match skewed, uniform and all-invalid inputs. Time the entire alignment sequence, including any additional launch and scratch traffic. [Existing routing measurements](../../experiments/results/small-route-alignment.json) |
| The single-position folded projections use a 16-row BF16 tensor-core tile. The indexed path also gathers a full-vocabulary weight row for each local ID. | Compare direct indexing with packing at refresh time, and test a single-position reduction against the tensor-core implementation. Measure the base and folded heads separately, including shortlist rebuilds and reuse over successive steps. Compare BF16 outputs and token IDs after scaling and bias. [Indexed projection checks](../../experiments/check_batch_vocab.py) |
| The fitted shortlist and fused selector each materialize tile winners. The fused softcap executes reciprocal, exponential and polynomial instructions before rounding back to BF16. | Test tile width or a packed score/index representation before changing the math. A previously tested approximate tanh changed a selected ID at cap 30. Use near-ties and saturation as gates for any replacement, and include both reduction launches in timings. [Earlier counterexample](../../experiments/asm/doc0/PERFORMANCE.md) |
| Row replacement already combines six tensor updates and the ID map. In the earlier packed-input benchmark the 128- and 256-column tiles both took 18.30 µs at 16 changed rows. | Preserve the packed fast path when adding stride handling. Measure the full refresh on the observed distribution of changed row counts and compare all fields to indexed copies. [Previous Thor measurements](../../experiments/doc/experiment-shortlist-row-kernel.md) |
| Consensus contains two global atomic-add sites. Each metrics-enabled extension has one 64-bit atomic-add site. A draft extension also searches overlapping suffixes for adjacent history positions. | For consensus, test guarding zero counter updates under a high miss rate. For extension, compare neighboring-lane reuse against the extra shuffles and boundary masks. Separate metrics-on from metrics-off timings and verify equal drafts, counters and most-recent tie handling. |

The instruction counts are static. The numerical and layout probes exercise kernel behavior. Serving speed, acceptance rate and time to a correct Pocket Mai result would need matched end-to-end runs before changing a production default.

## Rebuild one listing

From the repository root, use the Thor Python environment with Triton and PyTorch. This example rebuilds the fitted shortlist producer from the snapshot. The loader retains source locations and includes JIT helpers while skipping optional model imports. Other listings give their own arguments, warp count and stage count in the header.

```sh
python - <<'PY'
from pathlib import Path
import subprocess
import sys
import torch

sys.path.insert(0, "light/experiments/asm/doc0")
from compile_ptx import load_kernel

source = Path("light/allkernels/py/light/kernels/shortlist.py").resolve()
kernel = load_kernel(source, "_score")
bf, fp, i32 = torch.bfloat16, torch.float32, torch.int32
compiled = kernel.warmup(
    bf, bf, bf, bf, fp, i32, fp, 12288, 0.7, 16, 256, 256, 1, 1,
    grid=(768,), num_warps=4, num_stages=3,
)
assert compiled.metadata.target.arch == 110
cubin = compiled.metadata_group["_score.cubin"]
subprocess.run(["nvdisasm", "-c", "-g", cubin], check=True)
PY
```
