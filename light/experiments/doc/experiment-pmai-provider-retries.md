# Pocket Mai retries after a source budget rejection

Two live repository questions on the fixed-seven server exhausted a 3,072-token source budget after useful tool reads. The sdb negative-index question needed 3,103 pinned tokens and the radare2 list question needed 3,087. Light returned HTTP 400 with both numbers and the unchanged model allowance. Pocket Mai reported a second retry with a five-second delay in both tasks. The runs consumed 14.46 and 12.05 CLI seconds respectively and produced no final answer. At 3,584 both returned JSON, with one wrong sdb field and a correct radare2 answer. [Live budgets and factual grades](experiment-symbol-grounding.md#tuning-the-symbol-budget-on-fixed-seven)

To isolate client behavior, the actual Pocket Mai CLI repeated the radare2 task against a local provider. The scripted first call requested the original range from the pinned source. All four runs returned the same file-result hash as the live agent and submitted the same post-read request content. The provider either returned the actual focus error each time or returned a temporary 503 once and then a prescribed success. Each run used fresh client state at the same path.

| Provider response | Pocket Mai retry allowance | Post-read HTTP requests | CLI seconds | Outcome |
| --- | --- | ---: | ---: | --- |
| Same focus-budget 400 | Default, two retries | 3 | 10.16 | Same error three times |
| Same focus-budget 400 | Zero | 1 | 0.13 | Same error once |
| Temporary 503 | Zero | 1 | 0.14 | Error |
| Temporary 503 | Default, two retries | 2 | 5.15 | Second request succeeded |

The two retries for the rejected focus request had the same canonical JSON digest as the first rejected submission. They arrived 5.02 seconds apart. The successful temporary-error control also retried the identical request. These timings measure the client policy with a scripted provider. Generation throughput and task accuracy come from the live trials above. [Provider requests, timings and read hashes](../results/pmai-focus-retries.json) · [Reproduction](../check_focus_retries.py)

Give Light's fixed-budget rejection a distinct machine-readable reason and have Pocket Mai surface that error immediately, including the requested and required focus budgets. A recovery that changes the request could try a larger authorized focus budget. Keep ordinary transient-service retries. The fixed focus budget is a per-request selection setting. Treating it as the model's context window would misstate the capacity available to subsequent turns. This proposal targets avoidable retry time. Correctness still depends on how the next request answers the repository question.
