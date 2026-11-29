# INDEX2 · Request-local winner lookup

**Classification** Latency and memory traffic. **Status** Opt-in. **Scope** Batched DSpark with indexed Q8 shortlist rows. [Kernel](../experiments/runtime/kernels/batch_vocab.py) · [Launcher](../run-inkling-light.sh)

The baseline materializes all 32,768 int64 shortlist IDs per request at the beginning of each seven-pick block. At batch four that is a 1 MiB temporary. Both alternatives read only the winning token from the request's persistent table. The fused version also writes the draft token and the contiguous indices for the next embedding call in the same launch. The base and folded projection kernels continue to use their current math.

```sh
LIGHT_BATCH_WINNER_LOOKUP=fused ./light/run-inkling-light.sh \
  --batch-sessions 4 --batch-shortlist rows --draft-vocab 32768
```

Use `direct` for the PyTorch lookup comparison or `copy` for the baseline. An empty setting also selects `copy`. The local matched Thor run reduced four-request remapping from 20.818 to 6.435 µs and the full seven-pick sequence from 1,979.320 to 1,958.272 µs. All draft IDs matched on the checked reordering, graph-padding and stride cases. The matched Pocket Mai comparison is pending. [Experiment and reproduction](../experiments/doc/experiment-batch-winner.md) · [Raw samples](../experiments/results/batch-winner-thor.json)

Use `./light/run-experimental.sh --batched` to exercise INDEX2 with the two-warp indexed fold. The command above isolates INDEX2 with the regular indexed fold. [Experimental launcher](../run-experimental.sh) · [Indexed fold scope](gemv4-indexed-fold.md)
