# Light optimization review

Use this directory to review changes by finding ID. Each note records the affected path, mechanism, measurements, numerical checks, and rollout status. The experiment log carries the benchmark protocols and raw results. [Light experiment log](../experiments/README.md)

| ID | Area | Classification | Status | Evidence |
| --- | --- | --- | --- | --- |
| [GEMV4](gemv4-q8-fold.md) | DSpark packed INT8 fold | Latency | Opt-in for the serial packed head | About 20% lower fold latency and 13.5% lower latency across seven dependent synthetic picks on Thor. The two-stage path matched all measured BF16 outputs and winner IDs. Pocket Mai comparison is pending. |
| [ROUTE5](route5-alignment-prefix.md) | Shared MoE route alignment | Capacity and correctness | Landed in `400a1dd` | The same Thor workload that hit the shared-memory limit now matches the CPU reference beyond the old boundary. |
