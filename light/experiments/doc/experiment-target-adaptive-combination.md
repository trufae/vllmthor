# Can the faster draft controller preserve rank four's extra repairs?

On the five matched edits, the rank-four answering model repaired two additional bugs, while the adaptive drafter with cost ratio 1.19 repaired one additional bug and delivered higher fixed-prompt tok/s. Their output trajectories differ, so the measured gains cannot be added. This experiment fills the fourth cell using the same model weights and controller settings as the single changes. [Matched coding results](experiment-matched-coding-outcomes.md)

| Answering model | Draft policy | Reviewed edits | Contradicted completion claims | Wrong / omitted factual fields | Total edit CLI s | Fixed-prompt tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stock | Fixed seven | 2/5 | 0 | 1 / 4 | 505.36–511.59 | 51.98–52.64 |
| Stock | Adaptive four/seven at 1.19 | 3/5 | 0 | 1 / 4 | 419.42 | 56.72 |
| Rank four | Fixed seven | 4/5 | 1 | 2 / 4 | 401.06 | 52.44 |
| Rank four | Adaptive four/seven at 1.19 | Pending | Pending | Pending | Pending | Pending |

On Thor use the verified rank-four weights, 32K greedy draft vocabulary, an eight-block controller window and ratio 1.19. Confirm the loaded logit correction in worker readback and capture actual four/seven decisions on model requests. Repeat the nine fixed completions, five sdb/acr edits, twelve repository questions and four status packets through the existing real-agent harnesses. Count empty replies and timeouts alongside wrong claims. Compare generated IDs, draft blocks and time to independently passing fixes. [Target head](experiment-target-adapter.md) · [Calibrated controller](experiment-dspark-depth-cost-ratio.md)

On a second fresh combined engine, rerun the aHolyC and Parla transfer with the same paths and budgets. Compare against both existing fixed-stock controls, fixed rank four and the earlier 1.19 transfer. Preserve the independent formatter checks and avoid treating a passing public example as a verified fix. [Transfer questions and grader](experiment-target-adapter-transfer.md)
