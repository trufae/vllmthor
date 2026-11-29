# Eight-position tensor-core tile for the packed INT8 fold

The transposed fold reduced the Thor repeat from 18.494 to 12.718 µs for one 32K-row projection, and from 208.460 to 167.728 µs for seven dependent picks. All tested BF16 values and draft IDs matched the two-stage kernel. The new mode is opt-in through `INKLING2_DRAFT_FOLD_KERNEL=transpose8`. [Kernel](../../../inkling_kernels/gemv_q8.py) · [Raw results](../results/q8-transposed-fold-thor.json)

## Baseline and tuning

The control is `INKLING2_DRAFT_FOLD_KERNEL=stages2` at `164ef73c09437f61715ccc115ac66b4679158bcd`. It evaluates one BF16 position against 32,768 INT8 weight rows with 256 coefficients, FP32 row scales and BF16 bias. The live position occupies one of 16 rows of the dot tile. The transposed form computes `W @ x.T`, with the live position in one of eight columns, and applies the same row scale and bias to the FP32 result.

The 48-layout sweep used seed 20261129 and varied 16–128 weight rows per CTA, one to four warps, two or three pipeline stages, 128- and 256-coefficient tiles, and both runtime and fixed coefficient bounds. Two 16-position configurations changed 1,461 of the 32,768 BF16 values in the cancellation fixture. The eight-position variants preserved that fixture. The best initial 32K layout used 64 weight rows, two warps, two stages, and two 128-coefficient tiles. Separate timing captures confirmed the split-tile layout at 8,192, 32,768 and 49,152 rows. The 1,024-row split-tile candidate was slower in the tuning capture. [Layout and tile-split runs](../results/q8-transposed-fold-thor.json)

The tuned kernel explicitly carries the FP32 accumulator from the first coefficient tile into the second. The tuning check with `2**30`, `-2**30` and `1` across the tile boundary matched the control even with FP32 output. A second FP32 check spread activation exponents across a wide finite range. The production mode uses the transposed kernel only for one BF16 position with 256 coefficients, 8,192–49,152 INT8 weight rows, a unit-stride FP32 scale and BF16 bias, and BF16 output. Other inputs follow the same dispatch as `stages2`.

## Matched GPU measurements

Thor ran PyTorch 2.13.0+cu130 and Triton 3.7.1. Each run sampled 21 CUDA-event intervals in shuffled arm order after ten graph warmups. The graphs contain 16 projections or eight complete seven-pick sequences. Each seven-pick fixture uses the archived vLLM gate, softcap and greedy argmax, and feeds each selected ID back into the next pick. Both runs include a separately captured two-stage control. [Checker](../check_q8_transposed_fold.py) · [Raw samples and source hashes](../results/q8-transposed-fold-thor.json)

| Operation | Two stages, first / repeat | Transposed, first / repeat | Repeat reduction |
| --- | ---: | ---: | ---: |
| Single 32K projection | 18.484 / 18.494 µs | 12.692 / 12.718 µs | 31.2% |
| Seven dependent picks | 208.052 / 208.460 µs | 167.696 / 167.728 µs | 19.5% |
| Dynamic shared memory per CTA | 24,576 bytes | 10,240 bytes | 58.3% |

The new cubin contains 16 static HMMA instruction sites versus 32 for the control. The new loop runs twice, and static site counts do not measure the number executed. Static CTA barrier sites rise from four to eight. Registers per thread fall from 80 to 72, and both builds report zero spills.

## Correctness and reproduction

Each paired run compared 3,145,728 BF16 values from seeds 671, 904 and 515 bit for bit. It also checked the original 32K cancellation fixture, the coefficient-tile cancellation fixture, large finite exponents, fallback shapes and dtypes, and two graph replays with changes to the strided activation, padded weight rows, scale and bias. The graph test exercised a partially filled output tile at 8,193 rows. All scores and tested winners matched, as did every one of the seven dependent draft IDs. The six-test Inkling kernel suite passed with the mode enabled.

From the repository root on Thor, with `nvdisasm` on the path:

```sh
python light/experiments/check_q8_transposed_fold.py /tmp/q8-transposed-layouts.json --sweep layouts --samples 11
python light/experiments/check_q8_transposed_fold.py /tmp/q8-transposed-tiles.json --sweep tile-split --samples 15
python light/experiments/check_q8_transposed_fold.py /tmp/q8-transposed-paired.json \
  --vllm-source /path/to/Light-patched/vllm
INKLING2_DRAFT_FOLD_KERNEL=transpose8 python -m unittest discover -s tests -p test_inkling_kernels.py
```

## Pocket Mai comparison proposal

The serving comparison is pending. Compare `stages2` and `transpose8` on separate fresh serial Light launches with the packed 32K shortlist, greedy seven-token DSpark and `--trace-chat-ids`. Use the pinned sdb recursive-output filename task with the same absolute workspace, model, cache conditions and client budgets. Check completion time through the independent regression grade, provider token counts and output traces. The standard kernel choice is pending this result. [Pinned task and launch settings](experiment-q8-single-row.md#pocket-mai-comparison) · [Task grader](../pmai_repo_benchmark.py)
