# Light optimization review

Use this directory to review changes by finding ID. Each note records the affected path, mechanism, measurements, numerical checks, and rollout status. The experiment log carries the benchmark protocols and raw results. [Light experiment log](../experiments/README.md)

| ID | Area | Classification | Status | Evidence |
| --- | --- | --- | --- | --- |
| [GEMV4](gemv4-q8-fold.md) | DSpark packed INT8 fold | Latency | Opt-in for the serial packed head | About 20% lower fold latency and 13.5% lower latency across seven dependent synthetic picks on Thor. The two-stage path matched all measured BF16 outputs and winner IDs. Pocket Mai comparison is pending. |
| [GEMV4 transposed fold](gemv4-transposed-fold.md) | DSpark packed INT8 fold | Latency | Opt-in for the serial packed head | Compared with two stages, one fold fell from 18.494 to 12.718 µs and seven dependent picks fell from 208.460 to 167.728 µs, with bitwise agreement on the test cases. Pocket Mai comparison is pending. |
| [GEMV4 packed base](gemv4-packed-base.md) | DSpark packed INT8 base projection | Latency | GPU trial | Four stages preserved exact logits and draft IDs. The full sequence improved in the first paired run and slowed on repeat. |
| [GEMV4 packed base tail](../experiments/doc/experiment-packed-base-tail.md) | DSpark packed INT8 base projection | Latency | Rejected for deployment | A separate 256-coefficient tail yielded mixed seven-pick timings. The small transposed gains stayed within stock capture variation. |
| [GEMV4 indexed](gemv4-indexed-fold.md) | DSpark batched INT8 fold | Latency | Opt-in for indexed shortlist rows | Changing stages emitted identical SASS. Two warps reduced batch-four fold latency from 65.274 to 57.218 µs and preserved the tested BF16 outputs and draft IDs. Pocket Mai comparison is pending. |
| [INDEX2](index2-batch-winner.md) | DSpark batched winner remapping | Latency and memory traffic | Opt-in for indexed shortlist rows | Fused batch-four remapping took 6.435 vs 20.818 µs, with exact draft IDs. The complete seven-pick chain moved by about 1% in the matched GPU run. Pocket Mai comparison is pending. |
| [ROUTE1](route1-strided-ids.md) | Small and shared MoE routing | Correctness | Fixed | Both wrappers match the CPU reference on stride-two route IDs at 8, 64, 128 and 512 routes, including CUDA graph replay with changed inputs. |
| [ROUTE2](route2-int64-ids.md) | Small MoE routing | Correctness | Fixed | Int64 IDs are range-checked before narrowing. Both route sizes passed the wide-ID regressions, and the int32 SASS matched before and after. |
| [ROUTE3](route3-sort-once.md) | Small MoE routing | Latency | Opt-in | Sorting once reduced 64-route, 8-row alignment by 28–31% for spread IDs on Thor. The matched Pocket Mai comparison is pending. |
| [ROUTE4](route4-sorted-chunks.md) | Shared MoE routing | Latency | Opt-in | Sorting once per chunk reduced spread-route alignment from 14.608 to 7.685 µs at 4,096 routes and from 160.866 to 17.511 µs at 65,536 routes. The matched Pocket Mai comparison is pending. |
| [ROUTE5](route5-alignment-prefix.md) | Shared MoE route alignment | Capacity and correctness | Landed in `400a1dd` | The same Thor workload that hit the shared-memory limit now matches the CPU reference beyond the old boundary. |
| [ROUTE6](route6-packed-boundary.md) | Small MoE routing | Latency | Opt-in | One reduction cut 64-route, 8-row spread alignment from 2.586 to 2.460 µs and from 2.330 to 2.229 µs on repeat. |
