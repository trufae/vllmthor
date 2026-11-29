# Packed single-position Q8 fold on Thor

The one-row FP32 reduction changed the folded BF16 logits and flipped a winner on a cancellation case. A two-stage version of the existing tensor-core kernel matched the numerical controls and shortened seven dependent picks from 240.680 to 208.284 µs on Thor. The two-stage version is opt-in through `INKLING2_DRAFT_FOLD_KERNEL=stages2`. A matched Pocket Mai run is required to judge serving performance. [Raw GPU results](../results/q8-single-row-thor.json) · [Kernel and launcher](../../../inkling_kernels/gemv_q8.py)

## Baseline, candidate and tuning

All GPU measurements used NVIDIA Thor, PyTorch 2.13.0+cu130 and Triton 3.7.1. The baseline is the archived `gemv_q8.py`, byte-identical to the source at `400a1ddeda38f7b579034adc4f25e804ca12f67b`. The measured shape was one BF16 position, 32,768 INT8 weight rows, a reduction width of 256, FP32 row scales and BF16 bias. Tuning used seed 20261129. The opening baseline median was 22.936 µs and its first six samples were slower, so the comparison below reran the baseline interleaved with the candidates after ten graph warmups.

| Arm | One fold, µs | Seven dependent picks, µs | Different BF16 values, 96 held-out inputs | Cancellation winner |
| --- | ---: | ---: | ---: | ---: |
| Archived tensor core, three stages | 23.394 | 240.680 | Reference | 1 |
| One-row reduction, 16 rows per CTA, four warps | 19.244 | 211.620 | 92 / 3,145,728 | 0 |
| One-row reduction, eight rows per CTA, one warp | 19.104 | 211.048 | 92 / 3,145,728 | 0 |
| Tensor core, two stages | 18.726 | 208.284 | 0 / 3,145,728 | 1 |

Each median uses 21 CUDA-event samples with shuffled arm order. A graph contains 16 folds or eight seven-pick sequences. Each seven-pick sequence feeds the actual selected ID back through an embedding and uses the archived Markov gate, softcap and greedy argmax with synthetic state, inputs and weights. Every arm returned the same seven IDs in that fixture. Time is per fold or complete seven-pick sequence, respectively.

A fresh repeat measured 23.112 versus 18.502 µs for the baseline and two-stage folds, and 240.696 versus 208.280 µs across the seven picks. A clean checkout using the pinned Git baseline and an explicit Light-patched vLLM source directory reproduced the checks and reached 208.060 versus 240.500 µs for the seven picks. The raw result contains the samples and source hashes.

The held-out random seeds were 671, 904 and 515. Both one-row layouts preserved all 96 random winners. In the cancellation fixture, each row contains a pair of products of opposite sign and magnitude 127 plus a term of `2^-20`. Moving these terms across columns changes the rounding order while preserving the mathematical sum. The one-row reduction changed 13,879 of 32,768 outputs and chose row 0. The original chose row 1. The two-stage build matched the original on every value in this case and in five launch checks, including a tail of 4,097 rows with strided activations and padded weight rows. The other checks covered multiple positions, FP8 weights, no bias and FP32 output. All 96 held-out random inputs and the cancellation case ran after choosing the two-stage configuration.

The original specialization computes 32 static BF16 HMMA sites even with one position. The initial sweep of row widths and warp counts showed that a dedicated reduction could save time but changed the arithmetic. A separate tensor-core sweep kept the existing 64×256 tile and four warps and lowered the pipeline from three stages to two. The same 32 HMMA sites remained. Dynamic shared memory fell from 49,152 to 24,576 bytes per CTA, static asynchronous copy sites from 36 to 24, and static CTA barriers from five to four. The held-out wrapper comparison saved 20.0% of fold latency and 13.5% of the seven-pick chain latency. These timings measure GPU work on graph replay.

## Pocket Mai comparison

Pending a serial test launch on Thor. The running four-session service uses request-indexed shortlist projections, so a comparison through that deployment would exercise a different folded kernel. The proposed matched arms both use the pinned Inkling revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, a serial packed 32K shortlist, greedy seven-token DSpark and `--trace-chat-ids`.

The real task is the recursive-output filename fix in sdb. The parent is `070d0bd5e3f78a15535a9e0aa602c8ff34a4067e` and the upstream fix is `105c54560e8a23b7699112fad5bc7416aa20fbe1`. The parent failed the diagnostic and upstream regression, and the upstream fix passed both in a separate checkout. The runner exposes only the parent and the request to fix `sdb -r -r` so both `name.sdb` and compilable `name.c` appear in the correct directory. It builds and grades the on-disk edit using the upstream regression outside the agent checkout. Both arms should reuse the same absolute checkout and seven-turn, six-tool-call, 2,048-token, low-effort budgets. Compare output IDs, cache hits, verifier counts, provider token usage and time through independent grading. [Task runner](../pmai_repo_benchmark.py)

## Reproduction

From the repository root, run the local comparison in the Thor Python environment. The checker reads the baseline from the pinned Git revision. Pass `--vllm-source` with the Light-patched `vllm` package directory. When that option is omitted, it looks for a local source archive or the installed package.

```sh
INKLING2_DRAFT_FOLD_KERNEL=stages2 python light/experiments/check_q8_single_row.py \
  /tmp/q8-paired.json --vllm-source /path/to/Light-patched/vllm
```

For the proposed service comparison, start each arm on a fresh server, with the same model, kernel-cache policy and warmup. Use an empty `INKLING2_DRAFT_FOLD_KERNEL` for the baseline and `stages2` for the tuned arm.

```sh
INKLING2_DRAFT_FOLD_KERNEL=stages2 light/run-inkling-light.sh \
  --context 8192 --batch-sessions 0 --draft-vocab 32768 --draft-metrics \
  --sampler native --trace-chat-ids

python light/experiments/pmai_repo_benchmark.py /tmp/q8-stages2-sdb.json \
  --repo /path/to/sdb --workspace-root /tmp/q8-pmai-workspace \
  --diagnose-first --tasks recursive_output
```

Use a distinct raw result path for the baseline. Capture each server log so the rendered prompt, output IDs and cache hits can be checked at the first differing model call.
