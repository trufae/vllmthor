# GEMV4 · Single-position packed INT8 fold

**Classification** Latency. **Status** Opt-in. **Scope** Stock serial DSpark with one BF16 position, 256 coefficients, INT8 weights, FP32 row scales, BF16 bias and BF16 output. The launcher selects the indexed shortlist by default in batched mode, so use `--batch-sessions 0` to exercise the packed head. [Projection source](../../inkling_kernels/gemv_q8.py) · [Launcher](../run-inkling-light.sh)

## Enable and compare

Run from the repository root with the Thor free for the test server.

```sh
INKLING2_DRAFT_FOLD_KERNEL=stages2 ./light/run-inkling-light.sh \
  --context 8192 --batch-sessions 0 --draft-vocab 32768 \
  --draft-metrics --sampler native --trace-chat-ids
```

An empty or unset `INKLING2_DRAFT_FOLD_KERNEL` selects the baseline. The setting is read when the kernel module loads, so use separate launches for each arm. The two-stage path keeps the tensor-core tile and dot-product expression and changes Triton's pipeline schedule. [Launch and benchmark protocol](../experiments/doc/experiment-q8-single-row.md#reproduction)

## Evidence

| Thor measurement | Three stages | Two stages |
| --- | ---: | ---: |
| Shared memory per CTA | 49,152 bytes | 24,576 bytes |
| One fold, first paired run | 23.394 µs | 18.726 µs |
| Seven dependent picks, first paired run | 240.680 µs | 208.284 µs |
| Seven dependent picks, repeat | 240.696 µs | 208.280 µs |

The two-stage kernel matched 3,145,728 held-out BF16 values, the cancellation case, and the seven selected IDs in each paired run. The direct one-row reduction changed 92 held-out values and flipped the winner in the cancellation case. The timings are CUDA graph medians from synthetic inputs. A matched Pocket Mai run is pending, so the effect on time to a correct coding result is open. [Experiment and reproduction](../experiments/doc/experiment-q8-single-row.md) · [Raw Thor results](../experiments/results/q8-single-row-thor.json)

The batched `rows` path uses a request-indexed fold with its own two-warp setting and separate measurements. [Batched indexed fold](gemv4-indexed-fold.md)
