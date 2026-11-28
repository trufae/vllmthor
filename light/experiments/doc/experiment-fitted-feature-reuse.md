# Reuse the target's verification pass when fitting the next proposal

The seven-token prompt-fitted sampler spent 440.14 seconds acquiring anchors and their target activations across 27 completed model calls on three real sdb edits. Scoring the draft spans took another 197.82 seconds. Taking the actual draft steps took 3.71 seconds. Both the fitted sampler and stock DSpark solved one bug, and the fitted sampler took over three times as long across these edits. [Per-attempt phase times](../results/fitted-seven-sdb-phase-costs.json) · [Reviewed edits and timeouts](experiment-trained-proposer.md#first-live-results-for-the-seven-token-prompt-fitted-span)

In the candidate, Light retains a short window of target activations while scoring a proposed span. The last verified output becomes the next draft anchor. Its input consists of the preceding conversation and the accepted portion of the span. Light discards activations from the rejected suffix and checks that cached rows belong to the exact causal prefix. If a continuous window is missing, it obtains a fresh anchor through the ordinary target path. The target still checks every emitted proposal. [Sampler](../../adaptive.py) · [Target activation capture](../../target.py)

A deterministic CPU teacher checked 192 combinations of span, output cap, first or later rejection, EOS and missing capture rows. Every emitted ID matched ordinary sequential generation and every fitting step received the exact predecessor activations. The tests exercised 146 reused anchors and 44 missing windows. These checks cover token accounting and fallback. GPU timing and model-generated answers are pending. [Checks](../check_fitted_feature_reuse.py) · [Result](../results/fitted-feature-logic.json)

On the updated Pocket Mai binary, compare stock DSpark, a fresh seven-token prompt-fitted control and seven-token feature reuse. Run nine fixed requests, five historical sdb/acr edits and twelve repository questions. Record target calls, scored spans, reused anchors, missing windows, accepted prefix lengths, project and reviewed passes, unsupported completion claims, wrong fields, omissions, timeouts and wall time. A lower time on a failed repair does not count as a faster correct result. Compare changed sequences at their first differing input, output or cache count. The fourteen-token arm separately tests increasing the span.

```sh
light/run-inkling-light.sh --fitted-span 7 --sampler fitted --fitted-reuse-features
python3 light/experiments/benchmark.py /tmp/fitted-features.json --engine light --checked-only --unchecked 0 --tokens 512 --repeats 3 --prompt-file light/experiments/results/checked-512.json
```
