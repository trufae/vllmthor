# GEMV4 · Batched indexed INT8 fold

**Classification** Latency. **Status** Opt-in. **Scope** One-position indexed Q8 folds with width 256, INT8 weights, FP32 scales and BF16 activation, bias and output. The indexed base projection keeps its existing launch configuration. [Projection source](../experiments/runtime/kernels/batch_vocab.py)

In the indexed fold, two stages and three stages produce identical SASS. The tested optimization keeps three stages and the 64-column tile and uses two warps. At batch four on Thor, it reduced the fold from about 65.27 to 57.23 µs in both trials. Seven dependent picks improved by 0.3% to 2.0%. All BF16 and draft-ID checks matched. The timings are GPU graph measurements, with the matched Pocket Mai comparison pending. [Experiment and raw results](../experiments/doc/experiment-indexed-fold.md)

```sh
LIGHT_INDEXED_FOLD_WARPS=2 ./light/run-inkling-light.sh \
  --batch-sessions 4 --batch-shortlist rows --draft-vocab 32768
```

An empty or unset setting selects the four-warp baseline. Hold the INDEX2 lookup mode fixed when comparing. The serial packed fold uses its own [GEMV4 setting](gemv4-q8-fold.md).
