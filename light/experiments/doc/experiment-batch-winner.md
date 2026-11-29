# Direct winner lookup for batched DSpark

The indexed Q8 path copied the complete request-local shortlist once per draft block. Each greedy selection needed just one ID per request. A fused lookup and draft-token write removed the copy and shortened the isolated seven-step remapping at batch four from 20.818 to 6.435 µs on Thor. The full seven-pick sequence moved from 1,979.320 to 1,958.272 µs in the matched GPU run. The tested draft IDs matched exactly. A matched Pocket Mai comparison remains pending. [Raw Thor results](../results/batch-winner-thor.json) · [Implementation](../runtime/kernels/batch_vocab.py)

## Baseline, candidate and tuning

The baseline comes from `6703a6b0265b101ee023a285f9d39c21f1773eac`. With 32,768 int64 entries per shortlist, the copied table occupies 256 KiB per request and 1 MiB at batch four. In the baseline, each of seven steps gathers one winning ID per request from the copied table and writes it to the draft buffer. The first candidate uses `spec.light_ids[slots, winner]`. It keeps the separate draft write and removes the large temporary. The indexed base and folded projection kernels keep their existing arithmetic.

The first direct run matched the IDs and measured 632.032 versus 639.216 µs at batch one, 1,072.888 versus 1,081.528 µs at batch two, and 1,964.616 versus 1,966.304 µs at batch four. The small batch-four margin prompted a fused write. The first fused build reused the written draft column as the next step's embedding indices. That view is strided at batches above one. It measured 2,003.160 µs at batch four versus 1,974.840 µs for the baseline. The tuned kernel writes the token to both the strided draft destination and a contiguous next-token vector in the same launch. The raw record retains the strided variant and its source diff.

| Requests | Baseline seven picks, µs | Direct, µs | Fused, µs | Baseline remap only, µs | Direct remap only, µs | Fused remap only, µs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 640.544 | 639.192 | 626.352 | 16.935 | 17.117 | 6.430 |
| 2 | 1,087.264 | 1,079.104 | 1,067.888 | 19.027 | 18.147 | 6.416 |
| 4 | 1,979.320 | 1,968.880 | 1,958.272 | 20.818 | 18.253 | 6.435 |

Each timing uses 21 shuffled CUDA-event samples after ten warmups, with four seven-pick sequences or 32 isolated remapping sequences per captured graph. The full fixture uses the real `sample_scoped` entry point, the indexed Q8 projections, and Light-patched vLLM's Markov gate and greedy selection. Synthetic inputs use a 65,536-row full head, 32,768-row shortlists, width 2,304, rank 256 and seed 19047. The isolated fixture holds the winner IDs fixed to measure the lookup and draft write. This supports the observed dispatch savings while leaving the full-chain timing sensitive to projection and system variation. The prior contiguous-fusion runs varied across shapes. At batch two the first contiguous run was 1,097.032 versus 1,085.304 µs, and at batch four it was 1,956.136 versus 2,023.600 µs. No serving speedup is inferred from these GPU measurements.

In the matched run both lookup modes preserved all 147 draft IDs across the three batch sizes, original and reordered physical slots, graph-padding slots and changed table contents. A mask-mode control preserved all 42 IDs. A separate strided draft-buffer control matched all 42 IDs and left its interleaved storage untouched. [Raw samples, replay IDs and source hashes](../results/batch-winner-thor.json)

## Reproduction

From the repository root on Thor, point the checker at the Light-patched vLLM package.

```sh
python light/experiments/check_batch_winner.py /tmp/batch-winner-thor.json \
  --vllm-source /path/to/Light-patched/vllm
```

`LIGHT_BATCH_WINNER_LOOKUP` accepts `copy`, `direct`, or `fused`. The empty setting selects `copy`. The setting applies to the batched `rows` path, and the mask path continues to use the packed lookup table for projecting full logits onto its shortlist.

## Pocket Mai comparison proposal

Use fresh four-session servers for the `copy` and `fused` arms with the same model revision, cache setup, warmup, budgets and checkout paths. The regular local Light service was already running when the GPU trial finished. The live comparison awaits an available test window.

```sh
LIGHT_BATCH_WINNER_LOOKUP=fused ./light/run-inkling-light.sh \
  --batch-sessions 4 --batch-shortlist rows --draft-vocab 32768 \
  --sampler native --draft-metrics --trace-chat-ids

python light/experiments/pmai_batch_benchmark.py /tmp/batch-winner-fused.json \
  --clients 4 --repo-root /path/to/repos --workspace-root /tmp/light-batch-winner-workspaces
```

The four-client suite uses the pinned acr clone-depth and checkout-reuse edits and read-only radare2 sorting and sdb negative-index questions. The runners keep upstream fixes outside the edit checkout and verify the historical controls. Compare the time to correct results, provider output counts and rates, verifier counts, completed grades and simultaneous sessions observed. Match each task's prompt across arms. If token digests differ, record the first differing rendered input, output and cache hit count. [Task provenance and previous four-client run](experiment-concurrent-agents.md) · [Batch driver](../pmai_batch_benchmark.py)
