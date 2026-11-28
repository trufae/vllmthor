# Precompute the trained proposal scores

The rank-four zero-strength control matched stock on every fixed output and per-position acceptance count. It ran at 50.94 checked tok/s versus 51.98 and 52.64 for two prior stock controls. A rank-four correction improved one-step agreement on the separate Go tuning repository by 11 of 2,096 choices. A small cost at each of the seven positions could absorb that gain. [Baseline, training and controls](experiment-trained-proposer.md)

For frozen weights, the correction depends only on draft depth, the previous token's bucket and the candidate's bucket. The normal path gathers the embeddings and computes the dot product every time. With `--proposal-table`, Light computes the same float32 expression once for each combination at load time, then indexes that table for the eight candidates. Both paths still rank the same eight base logits and prefer the native winner on a tie. [Implementation](../runtime/proposal_head.py)

| Real coding rows replayed | Rank | Table size | Corrections compared | Maximum absolute difference on CPU | Different token choices between implementations |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7,447 | 4 | 1.75 MiB | 59,576 | 0 | 0 |
| 7,447 | 8 | 7.00 MiB | 59,576 | 0 | 0 |

The rows come from twelve real Pocket Mai conversations on V, Swift and Go. Compare both heads on Thor in direct, table, table, direct order with seven dependent decisions per captured graph. The isolated timing includes choosing a winner among the eight candidates. It excludes the vocabulary projection and top-eight selection shared by both implementations. [CPU replay](../results/proposal-table-cpu.json) · [CPU and CUDA test](../check_proposal_table.py)

The live rank-four comparison uses the same fitted weights at strength 0.25 on both engines. Compare nine fixed 512-token outputs, the five sdb and acr edits with repairs, and twelve independently graded repository questions. Record worker load time, table bytes, matched token IDs, proposal acceptance by depth, wrong and omitted factual fields, unsupported completion claims and seconds to each correct patch. CPU equality establishes the saved arithmetic. Serving cost and real-agent outcomes remain open.

```sh
light/run-inkling-light.sh --sampler native --proposal-head /work/light/experiments/results/proposal-initial-weights.json --proposal-strength 0.25 --proposal-table
```
