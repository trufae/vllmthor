# Indexed Q8 folded-head scheduling on Thor

Reducing the indexed fold from three to two stages generated the same SASS instructions and shared-memory requirement. A two-warp layout with the original 64-column tile improved the isolated fold and preserved the tested BF16 outputs and draft IDs. It is available through `LIGHT_INDEXED_FOLD_WARPS=2`. [Implementation](../runtime/kernels/batch_vocab.py) · [Raw results](../results/indexed-fold-thor.json)

## Baseline and tuning

The baseline is `d49d619440b4e0aca8933efdca647ea0737c09be`. The test uses a one-position, width-256 fold with INT8 weights, FP32 row scales and BF16 bias and results. Each request selects 32,768 packed shortlist IDs from a 65,536-row full head. Runs used NVIDIA Thor, PyTorch 2.13.0+cu130 and Triton 3.7.1.

The four-warp fold at two and three stages has the same disassembled instruction digest, `ff48f0bcec53058474dd0ff106d50d9044d16ab989c1614c86532ff094cacd9e`. Both use 24,576 bytes of dynamic shared memory and zero static asynchronous-copy sites. The width and reduction tile are both 256, so this specialization has one reduction tile. The stage count has no measured scheduling benefit on this shape.

The seed-31049 tile sweep varied column tile size, warp count and stages. At batch four the four-warp baseline took 65.340 µs per fold. Using two warps with the 64-column tile took 57.262 µs, while a 128-column four-warp tile took 58.256 µs. Both matched the tuning outputs. The two-warp specialization retains three stages. It uses the same dynamic shared memory and 94 registers per thread versus 68 in the four-warp baseline. Its static BF16 HMMA sites increase from 32 to 64 and CTA barrier sites from three to 11. Static instruction counts describe the code emitted across the different CTA layouts.

## Held-out replay

CUDA graph timings use 21 interleaved samples after 10 warmups per arm. The graph contains 16 folded launches or four complete seven-pick sequences. The full sequence uses the original base projection, the real `sample_scoped` launcher, and Light-patched vLLM's Markov gate, softcap and greedy argmax with synthetic weights and states. Winner remapping mode was fixed to `copy` across the timed arms.

| Requests | Baseline fold, µs | Two-stage fold, µs | Two-warp fold, µs | Baseline seven picks, µs | Two-stage seven picks, µs | Two-warp seven picks, µs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 18.124 | 18.126 | 16.996 | 639.792 | 634.560 | 638.624 |
| 2 | 33.818 | 33.772 | 30.270 | 1,087.496 | 1,083.272 | 1,055.152 |
| 4 | 65.274 | 65.274 | 57.218 | 1,969.648 | 1,970.280 | 1,930.208 |

The repeat measured baseline and two-warp folds at 17.970 vs 16.832 µs, 33.740 vs 30.168 µs, and 65.272 vs 57.234 µs for batches one, two and four. The corresponding seven-pick medians were 638.928 vs 632.792 µs, 1,100.840 vs 1,090.312 µs, and 1,978.120 vs 1,972.352 µs. At batch four the instruction-identical two-stage chain measured 2,018.656 µs in that repeat. The isolated fold gain was consistent, while complete-chain timings varied across runs.

Seed 31050 was held out from tile selection. Both experimental arms matched 688,128 BF16 outputs across reordered and padded slot mappings and changed table contents. The exact comparisons included 131,072 outputs in a separate cancellation fixture and 16,388 at a partial final tile. All 147 draft IDs matched across batches one, two and four. A separate batch-four check with fused winner lookup preserved all 84 draft IDs. [Raw samples, replay outputs and sources](../results/indexed-fold-thor.json)

## Reproduction

From the repository root on Thor, run the tile sweep and held-out comparisons.

```sh
python light/experiments/check_indexed_fold.py /tmp/indexed-fold-sweep.json --sweep --samples 15
python light/experiments/check_indexed_fold.py /tmp/indexed-fold-paired.json \
  --vllm-source /path/to/Light-patched/vllm
```

## Pocket Mai comparison proposal

The regular four-request service was running during the kernel trial. A matched live comparison is pending. Use fresh batch-four servers with the same model, cache conditions, checkout paths, warmup, tool permissions and budgets. Keep winner lookup fixed in both arms. Use an empty `LIGHT_INDEXED_FOLD_WARPS` for the four-warp baseline.

```sh
LIGHT_INDEXED_FOLD_WARPS=2 LIGHT_BATCH_WINNER_LOOKUP=copy ./light/run-inkling-light.sh \
  --batch-sessions 4 --batch-shortlist rows --draft-vocab 32768 \
  --sampler native --draft-metrics --trace-chat-ids

python light/experiments/pmai_batch_benchmark.py /tmp/indexed-fold-warps2.json \
  --clients 4 --repo-root /path/to/repos --workspace-root /tmp/light-indexed-fold-workspaces
```

The existing driver uses real, independently graded acr edits and radare2 and sdb source questions. Record provider tokens, time to a correct result, verifier counts and concurrent batch occupancy. Compare rendered and output digests and observed cache hits if the tool trajectory differs. [Task provenance](experiment-concurrent-agents.md) · [Driver](../pmai_batch_benchmark.py)
