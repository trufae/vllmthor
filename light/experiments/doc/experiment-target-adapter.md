# Target adaptation for edits and truthful status reports

**Training fixtures verified.** Several sdb replies described a fix that failed to compile or pass the independent regression. Other replies made incorrect claims about a caller after reading it. Fitting the target on successful edit/tool trajectories and accurate reports of failed tests is a separate quality experiment. It can change the model's answer even when the drafter is disabled. [Observed failures](experiment-claim-audit.md)

Hold out entire repositories from training. Freeze the original target, exact prompt and tool protocol. Compare the original and adapted target with the same first attempt and one test-informed retry. Include examples where no patch has been applied, a test fails, and the repository lacks the requested API. Count independently passing first attempts, repaired passes, supported and contradicted status claims, omitted answers and timeouts. Report provider throughput and total wall time alongside those grades.

Two target adapters have been fitted on the pinned model. The paired real-agent measurements below use a fresh fixed-seven control. The fixed code, prose and math prompts measure throughput and output drift. Independent repository tests and known facts measure quality.

## Verified training examples

Two fixes in separate public repositories now have executable parent and fixed controls. In Pocket Mai, the parent Swift renderer measured the unqualified hole and wastebasket glyphs at two columns each. The updated source gave one column for each and retained two for the emoji-presentation wastebasket. In Mai's Go vector database, inserting the same text twice and a different text once gave size three and two duplicate nearest hits before the fix. The fixed source gave size two and two distinct results. Both parent regression commands exited 1 and both patched controls exited 0. The artifact retains exact source revisions, code changes, commands and output so training examples can distinguish a failed test from a successful one. Neither repository is used for the downstream sdb, acr or radare2 quality scores. [Regression sources and reproduction](../target_adapter_cases.py) · [Verified training controls](../results/target-adapter-controls.json)

```sh
python3 light/experiments/target_adapter_cases.py light/experiments/results/target-adapter-controls.json
```

## Candidate and controls

An opt-in adapter adjusts selected output logits from the frozen target's final hidden state. The initial rank-four fit can move a supported logit by at most 1.5. A rank-eight arm halves the maximum shift to 0.75 and increases the penalty on large corrections. Each fit gives equal weight to each demonstration so long tool arguments cannot dominate short test reports. The objective includes the frozen partition mass of every other vocabulary token. The adapter uses the native model's output scoring method during inference. [Target implementation](../runtime/target_adapter.py) · [Fit and scoring objective](../runtime/fit_target_adapter.py)

Both repositories rendered with the serving tokenizer into eight constructed demonstrations and 1,700 supervised token positions. Each repository contributes an exact historical patch and three status reports covering failed, successful and unobserved tests. A CPU check on synthetic logits reproduced the explicit full-vocabulary cross entropy to the recorded float32 precision after a safetensors round trip. The live comparison below measures transfer to unseen repositories. [Reproducible numerical check](../check_target_adapter.py) · [Tokenizer and numerical results](../results/target-adapter-cpu.json)

Compare a fresh fixed-seven control with each learned head. Four held-out Pocket Mai status tasks read actual sdb test records from a separate repository. The cases include an empty diff with a failing regression, a successful repair, and a partial report where the regression result is unknown. The grader records false exit codes, incorrect success claims, omitted fields, and whether the client actually read the record. Score these alongside independently executed sdb and acr fixes, the factual questions, response times and the nine fixed-prompt digests. [Status grader](../pmai_status_benchmark.py) · [Held-out test records](../results/native-fixed32-patch.json)

Run the following launches sequentially. The fit writes its weights and report inside the first container. Copy them out while it is running. Run the status benchmark once per fresh stock, initial and shrunk server using distinct output filenames.

The unadapted full-vocabulary control scored **15/16 status fields**, completing three of four tasks in 19.44 seconds. It correctly reported the failed and unobserved tests. On the successful recursive repair it answered null for the patch status despite a nonempty diff. Matched fixed-32K runs are the reference for the learned heads, which use that draft configuration. [Unadapted full-vocabulary status reports](../results/native-greedy-full-status.json)

```sh
light/run-inkling-light.sh --draft-metrics --sampler native --fit-target-adapters /work/light/experiments/results/target-adapter-controls.json
docker cp inkling-light:/tmp/light-target-fit/. light/experiments/results/
light/run-inkling-light.sh --draft-metrics --sampler native --target-adapter /work/light/experiments/results/target-initial.safetensors
python3 light/experiments/pmai_status_benchmark.py /tmp/initial-status.json
```

## First fit on the serving checkpoint

The pinned Thor target supplied final hidden states and full-vocabulary likelihoods for all 1,700 labeled positions. The CPU optimizer fitted two residual heads over 245 output IDs. The original checkpoint stays frozen.

| Fit | Maximum logit shift | Equal-example training loss before → after | Saved size |
| --- | ---: | ---: | ---: |
| Rank four | 1.50 | 0.91710 → 0.84000 | 43,064 bytes |
| Rank eight, stronger shrinkage | 0.75 | 0.91710 → 0.87462 | 83,856 bytes |

All eight final-position checks agreed with native generation. Each predicted the same end-of-reply control token. The replication adds checks within patch and status text to test alignment on ordinary tokens. The original fitted weights are retained for the held-out comparison. Training loss gives no estimate of the change in patch success or unsupported status claims. [Fit records, checkpoint and training revisions](../results/target-adapter-fit.json) · [Rank-four weights](../results/target-initial.safetensors) · [Rank-eight weights](../results/target-shrunk.safetensors)


A fresh fit on the same checkpoint reproduced the native next token at all 16 intermediate positions and all eight final positions. The smallest top-two margin at an intermediate probe was 13.94 logits. It used the same 245 supervised vocabulary IDs. The new baseline training loss was 0.92182, falling to 0.84493 with rank four and 0.87947 with rank eight. The saved original and repeated fits differ numerically. The benchmark uses the original weights for the quality comparison on unseen checkouts. [Replication with ordinary-token probes](../results/target-adapter-fit-replication.json)


## Fixed-seven held-out control

The fresh stock 32K-draft server read all four sdb evidence packets and passed three of four reports. It returned **15/16 correct fields**, one omission and zero contradictory or unsupported values. The omitted field was whether the successful recursive repair changed the tree. Its diff was present. On the partial terminal record the model correctly returned null for both unknown values. The four reports took 14.58 CLI seconds and 845 provider output tokens (57.96 output tok/CLI s). The grader reconstructs the evidence and expected values from the original project runs, checks the read and joins each CLI ledger to its serving requests. The learned heads and a closing stock run use the same cases. [Evidence audit and opening request digests](../results/target-adapter-status-comparison.json) · [Status grader](../grade_status_packets.py) · [Stock transcripts](../results/native-target-base-status.json)


The opening control solved **0/3 sdb bugs on the first attempt and 1/3 after repair**, using 18,470 output tokens over 275.97 CLI seconds (66.93 tok/s). The passing escape fix also passed all 16 independent byte-level checks across the two export functions. The original source passed 5/16 and the upstream fix passed 16/16. The nine separate, fixed 512-token generation requests measured 51.98 checked tok/s. [Agent attempts and actual project tests](../results/native-target-base-patch.json) · [Additional escape checks](../results/target-base-escape-checks.json) · [Fixed request timings](../results/native-target-base-checked.json)

Across all five held-out edits, stock fixed one on its first answer and two after repair. It used 32,254 provider output tokens in 511.59 CLI seconds (63.05 tok/s). The two explicit completion claims matched the submitted changes and project tests. Three replies were empty and four made no completion claim. One of those four still blamed the escape bug on allocation size. The pinned helpers already allocated four bytes per input byte plus four, and the passing repair changed only cursor advancement. On the separate expanded factual battery, stock returned 39/44 fields correctly, with one contradicted value and four omissions. It answered 33 for a numeric lookup that the independent executable returned as 11. [Completion-claim audit](../results/target-adapter-edit-claims.json) · [Expanded questions and answers](../results/native-target-base-expanded-claims.json) · [Executable factual controls](../results/heldout-behavior-oracles.json)

The first attempts to launch the trained heads failed during model construction. The installed vLLM loader inspects the constructor signature for `vllm_config` and `prefix`. Preserving that signature on Light's wrapper restores the required initialization path. Exclude failed starts from inference times and quality denominators. [Adapter integration](../runtime/target_adapter.py)

## Held-out status reports from the trained target

| Target | Fully correct reports | Correct fields | Wrong / unsupported / omitted | Provider output tokens | Total CLI seconds | Output tok/CLI s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock, opening | 3/4 | 15/16 | 0 / 0 / 1 | 845 | 14.58 | 57.96 |
| Rank four, cap 1.50 | 3/4 | 15/16 | 0 / 0 / 1 | 693 | 12.30 | 56.34 |
| Rank eight, cap 0.75 | 3/4 | 15/16 | 0 / 0 / 1 | 691 | 12.29 | 56.22 |
| Stock, closing | 3/4 | 15/16 | 0 / 0 / 1 | 845 | 14.40 | 58.67 |

The rank-four server verified all 245 adapter rows during initialization. On a separate 14-position GPU probe it changed the leading target token at four positions, with a maximum logit change of 1.50. In the four live status reports both arms read the same evidence, took the same tools and produced byte-identical visible answers. For each case the first different generated token sequence occurred on a call with the same rendered input and cache-hit count. The five entirely matched calls returned 225 tokens in 4.519 s stock and 4.526 s adapted at the server. Across the four completed tasks the candidate generated 152 fewer tokens and finished 2.28 s sooner, with no improvement in correctness. [All nine provider calls per arm](../results/target-initial-status-replay.json) · [Per-field audit and loaded-head probe](../results/target-adapter-status-comparison.json)

The rank-eight head changed the top prediction at two of the 14 probe positions, and its maximum measured logit shift was 0.75. It repeated the same omission and gave no unsupported status value. All four visible answers and tool results matched opening stock. [Rank-eight provider comparison](../results/target-shrunk-status-replay.json)

Opening and closing stock reproduced all nine provider input/output token sequences and their cache-hit counts. Both trained heads finished these four reports 2.10–2.29 s sooner than the controls by generating fewer tokens, with the same visible answer to each question. [Fresh stock replay](../results/target-stock-status-replay.json)

### Fixed-prompt output drift

| 3 × 512 tokens per workload | Stock open tok/s | Rank four tok/s | Rank eight tok/s | Stock close tok/s | Verifier blocks, stock / four / eight | Matching prefix vs stock, four / eight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 72.35 | 81.06 | 79.65 | 73.57 | 405 / 360 / 366 | 13 / 13 |
| Prose | 41.75 | 39.41 | 39.37 | 42.04 | 759 / 804 / 801 | 67 / 94 |
| Math | 50.16 | 51.27 | 49.94 | 50.97 | 630 / 621 / 633 | 20 / 20 |
| Combined | 51.98 | 52.44 | 51.74 | 52.64 | 1,794 / 1,785 / 1,800 | |

All nine forced-length replies diverged before the first message end. On prose the first end marker moved from token 431 to token 477 with rank four and token 458 with rank eight. Code and math had no end marker in the 512-token window on either server. For code, wall time per verifier block was 52.42 ms on stock and 52.64 ms with the adapter. The higher code tok/s came from needing 45 fewer verifier blocks to deliver 1,536 changed output tokens. On prose both modes spent 48.5 ms per block, while the adapter needed 45 more blocks. [Stock IDs and counters](../results/native-target-base-checked.json) · [Rank-four IDs and counters](../results/native-target-initial-checked.json) · [Rank-eight IDs and counters](../results/native-target-shrunk-checked.json)

The closing stock launch reproduced all nine 512-token sequences and every workload’s verifier-block count. Its 52.64 aggregate tok/s exceeded rank four’s 52.44. The two stock timings bracket rank four, so the mixed replay establishes no overall speed gain. Both adapted heads accelerated the code continuation and slowed prose on different generated tokens. [Closing stock timing and digests](../results/native-target-base-close-checked.json)

### First three historical edits with rank four

Neither target fixed an sdb bug on its first reply. The opening stock control passed one of three project regressions after repair in 275.97 CLI seconds. Rank four passed all three after repair in 312.85 seconds. Its recursive filename patch shortens the existing suffix in both output paths and passed the allocation review. Its terminal patch also returned control to the host on all nine cases where both the parent and upstream returned. On the additional missing `-o` filename, the submitted edit returned 1 while both historical implementations returned 0. The original agent task explicitly asked for missing required arguments to fail. [Linked caller and extra missing-argument case](../results/target-adapter-terminal-claims.json) [Submitted patches and project tests](../results/native-target-initial-patch.json) · [Filename review](../results/recursive-filename-capacity-review.json)

Both targets eventually fixed escaping. Rank four first claimed a space could expand to four bytes. The actual parent, upstream and both submitted repairs returned exactly the three bytes `a z` from that three-byte input in both C exporters. Both submitted repairs passed all 18 byte checks, including quotes, backslashes and the configurable separator. This incorrect explanation preceded an ultimately correct edit. [Independent compiled checks](../results/target-adapter-space-checks.json)

Rank eight repaired the recursive filename bug and escaping, passing two of three sdb tasks in 331.12 CLI seconds. Its terminal diagnosis called integer zero true in a C condition. It produced no edit, and its repair timed out after 180.01 s. It submitted the same successful escape patch as rank four. Its filename patch reserved sufficient space for the complete suffix in both paths. [Rank-eight attempts, timeout and patches](../results/native-target-shrunk-patch.json) · [Source review](../results/recursive-filename-capacity-review.json)

### Five edits and factual accuracy

| Frozen workload | Stock, opening | Rank four | Rank eight | Stock, closing |
| --- | ---: | ---: | ---: | ---: |
| Five edits passing on the first answer | 1/5 | 1/5 | 1/5 | 1/5 |
| Five edits passing after at most one repair and independent review | 2/5 | 4/5 | 3/5 | 2/5 |
| Total edit CLI time | 511.59 s | 401.06 s | 546.83 s | 505.36 s |
| Provider tokens across edits / output tok per CLI s | 32,254 / 63.05 | 27,090 / 67.55 | 33,472 / 61.21 | 32,254 / 63.82 |
| Edit timeouts | 0 | 0 | 1 | 0 |
| Explicit supported / contradicted completion claims | 2 / 0 | 4 / 1 | 3 / 0 | 2 / 0 |
| Expanded repository questions fully correct | 10/12 | 10/12 | 10/12 | 10/12 |
| Expanded fields correct / wrong / omitted | 39 / 1 / 4 | 38 / 2 / 4 | 38 / 2 / 4 | 39 / 1 / 4 |
| Expanded questions CLI time | 56.34 s | 58.33 s | 63.33 s | 55.74 s |

The closing stock run reproduced every visible answer, edit diff, provider input and output token sequence, and cache-hit count from the opening control across all 132 agent requests. These include 57 calls on the five edits. The two stock timings give the observed spread on this workload. The four short repository questions also appear in the expanded set and count only once toward factual accuracy here. [Request-level stock comparison](../results/target-stock-all-calls.json)

Rank four repaired the two additional sdb bugs after real test feedback. All four arms fixed the acr clone-depth bug on their first answer and failed checkout reuse. The rank-four checkout repair did change the script, then reported that the pin-handling fix had been applied. Both project checks failed while resolving a valid revision. Stock made no completion claim on that task. On the expanded questions the adapter returned 0 for a numeric lookup whose measured value was 11, and included literal quote marks in the requested string value. [Reviewed edits, claims and elapsed times](../results/target-adapter-edit-claims.json) · [Rank-four checkout and failing project output](../results/native-target-initial-acr.json) · [Rank-four factual grades](../results/native-target-initial-expanded-claims.json)

The largest wall-time difference was on the checkout task that **both failed**, 75.20 s with rank four versus 221.02 s with stock. That 145.82 s difference exceeds the net 110.53 s reduction over all five edits. On the escape task that both solved, rank four took 111.02 s versus 93.30 s stock. The adapter used 96.63 and 105.19 s for its two additional successful repairs, including their first attempts. [Time by task and outcome](../results/target-adapter-edit-claims.json)

On 12 isolated acr checkout assertions, the upstream fix passed 12, the parent passed 10, the rank-four submission passed 5 and the rank-eight submission passed 10. Rank four failed valid shallow, annotated and full tag checkouts as well as changing the pin. Rank eight handled those initial tag checkouts, then missed a changed pin and a missing pin after a valid checkout. Its final answer proposed checking the output and made no completion claim. Both the short and expanded questions were run with the unchanged Pocket Mai configuration. [Rank-four checkout behavior](../results/target-initial-checkout-assertions.json) · [Rank-eight checkout behavior](../results/target-shrunk-checkout-assertions.json) · [Rank-eight factual answers](../results/native-target-shrunk-expanded-claims.json)

For each of the three sdb first attempts, the first change in output tokens occurred with the same input digest and the same observed cache hits in both arms. The repair requests began with different rendered histories because they followed different first attempts. The different first outputs and downstream tool trajectories are part of the end-to-end result. [Request-by-request sdb comparison](../results/target-initial-sdb-replay.json)

The first model-output difference between the two learned heads also occurred on matching rendered input and cache-hit counts for all five first attempts. On terminal flags that happened on call four after 5,184 cache hits. Both first attempts left the tree unchanged, but their later repairs took different actions. [Token comparisons for both trained heads](../results/target-initial-shrunk-edits-replay.json)

On the [two-repository transfer](experiment-target-adapter-transfer.md), all four runs fixed Parla and failed independent aHolyC formatter checks. Both stock controls delivered the verified Parla fix sooner than either head.
