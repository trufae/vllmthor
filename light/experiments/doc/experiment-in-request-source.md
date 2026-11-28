# Verifying source continuations within the current request

Light's existing source-copy sampler ends the DSpark stream, submits the prompt and candidate span for scoring, and restarts native generation on a miss. Test passing the same kind of visible source span directly to vLLM's speculative verifier. The existing worker compares proposed IDs with the full target distribution and owns the attention and short-convolution state at the rejection boundary. On a miss the experiment continues with the original seven learned DSpark proposals. [Controller and bounds](../runtime/request_source.py) · [Draft and verification shapes](../runtime/kernels/draft_extension.py)

The experimental server reserves up to 32 or 64 verification slots. Each resident server supports three paired Pocket Mai modes. Native always schedules the seven learned proposals. Auto with a suffix index scores spans as separate requests. The in-request mode proposes 16 tokens or its configured maximum when at least 16 committed visible tokens match a source. Hidden and tool-control boundaries terminate runs. The host supplies the IDs to the scheduler and worker slot and counts accepted positions in the committed stream. It checks that a rejected prefix ends at its correction. The learned drafter still executes in a copy step. This first implementation pays for synchronous scheduling and host-to-device writes. Testing all three modes on the same server isolates most of that overhead. The production asynchronous control is a separate comparison.

First check fully matched spans, mid-span edits and generation near its length cap. At selected accepted, corrected and following positions, feed the exact committed prefix into fresh one-token native requests and compare the resulting IDs. A mismatch in this replay needs investigation because different numerical shapes can also change a greedy decision. Then run three Pocket Mai full-file TOML edits, two real applied acr fixes with independent shell tests, and three README paraphrases for each mode. Record official task grades, unsupported claims, total wall time, provider output tok/s, match counts and write time. Reverse the mode order for the second width. [Causal replay](../check_request_source.py) · [Applied-edit grader](../pmai_edit_benchmark.py)

The host controller passed local checks for a first mismatch, a short output budget, hidden boundaries and request reset. Both the width-32 and reverse-order width-64 comparisons finished on Thor. The next experiment uses those same verification widths inside serial patch arguments. [Width-64 results](#completed-width-64-pocket-mai-comparison) · [Tool-argument comparison](experiment-tool-source-spans.md)

```sh
light/run-inkling-light.sh --draft-metrics --source-verify-width 32 --sampler native
python3 light/experiments/check_request_source.py /tmp/source-causal.json
python3 light/experiments/pmai_benchmark.py /tmp/source-toml.json --task edit-middle --edit-sections 84 --single-read --single-agent --serial-tools --sampler in_request --repeats 3 --max-tokens 4096 --log-container inkling-light
python3 light/experiments/pmai_edit_benchmark.py /tmp/source-acr.json --edit output --sampler in_request
```

## First live causal replay at width 32

On the 512-token middle-edit replay, the worker made **12 source offers**, proposed **368 IDs** and committed **276 matching IDs**. Four offers were partially rejected. Near the first mismatch it accepted seven source IDs, emitted the correction, and continued on the same request. Fresh one-token native decoding agreed at positions 0, 27, 33, 34, 35 and 511, including the tokens immediately before and after that correction. The complete 512-token digest matched native. Host indexing took 1 ms and waiting for and writing proposals took 23 ms across those offers. The short-cap and no-source replays matched native at all four further probe positions. Both respected their token caps and made zero offers. The test exercises real rollback through a rejected span. The subsequent exact-file and applied-patch runs determine its value to a coding agent. [IDs, boundaries and native probes](../results/source-32-causal.json)

## First Pocket Mai comparison at width 32

Pocket Mai read an 84-section TOML file and returned the entire file with one setting changed in the middle. The grader compared every line and checked the file on disk. Three runs per mode used the same resident synchronous server, prompt, tool schema and output budget. Native ran first, in-request second and external suffix scoring last. The reported rate divides provider output tokens across all turns by total CLI wall time.

| Mode | Exact files | CLI seconds per run | Provider output tokens | Provider output tok/s |
| --- | ---: | --- | ---: | ---: |
| [Native seven](../results/source-32-native-toml.json) | 3/3 | 20.84, 19.31, 19.28 | 6,023 | 101.35 |
| [In-request source spans](../results/source-32-in_request-toml.json) | 3/3 | 17.69, 12.27, 12.21 | 6,285 | 149.02 |
| [External suffix scoring](../results/source-32-auto-toml.json) | 3/3 | 11.18, 17.83, 16.49 | 6,657 | 146.30 |

The candidate took **42.18 s versus 59.43 s**, a **29.0% reduction** including tool overhead. Its first run used five model requests. The other two and all three native runs used two each. Across the three final model turns the target accepted 4,546 of 4,608 proposed source IDs (98.7%). Each final turn made 48 offers and corrected one partial match. The external suffix scorer took **45.50 s** and had the fastest individual run. Each of its three final turns matched 1,469 of 1,919 proposed IDs across seven larger offers. In-request used 7.3% less total time than the external path on these three repetitions. The width-64 run reverses the order.

### Applied acr scripts and unsupported README claims

The strict width-32 native control accepted 0/2 complete scripts after repair. The clone-depth first response contained one shell code block with an explanation before it. A second grading pass extracted that block and both independent regressions **passed**. On the checkout-reuse task the extracted first script **failed both tests** with a shell syntax error. Its prose claimed the generated recipe handled changed revisions and missing refs. These two failures have different causes. The original CLI scores and repair history are preserved. The one-block grader can count usable code and reports whether any extracted file passes the same tests. A live follow-up will also tell the agent when extraction fails. [Native agent replies](../results/source-32-native-acr.json) · [Independent regrade](../results/source-32-native-acr-audit.json) · [Regrade tool](../audit_file_replies.py)

All three native README summaries passed the existing three-fact grader in 9.71, 8.70 and 8.77 s. **All three** also said each launcher had a published Thor speed. The README explicitly marks five rows as unpublished. Count that error once per response when comparing the candidate. [README outputs](../results/source-32-native-readme.json) · [Source table](../../../README.md#available-models)

The in-request candidate also passed **0/2** acr tasks through the strict live runner. Independent extraction found a passing clone-depth script on its first attempt and on repair. Its checkout-reuse script failed both tests, and its repair was truncated. Both modes therefore produced working code on **1/2 first attempts** when independently extracted. The four live attempts took 138.29 CLI seconds for in-request and 277.63 for native, including unsuccessful retries. These times measure the original strict workflow. [Candidate transcripts](../results/source-32-in_request-acr.json) · [Candidate code grades](../results/source-32-in_request-acr-audit.json)

The in-request README answers passed the three-fact grader in 9.65, 9.06 and 9.11 s. The three took 27.82 s versus 27.17 for native. Their final turns matched zero source IDs. One explicitly made the same false universal claim about published speeds. The remaining two described a table of published speeds and mentioned experimental models, without saying every launcher had a published speed. That gives **1/3 versus 3/3** on this narrowly defined contradiction in repeated answers to one prompt. It supplies no independent cross-task estimate of hallucination frequency. [Candidate README answers and counters](../results/source-32-in_request-readme.json)

The external suffix scorer's first clone-depth reply failed extraction, then its repair was applied by the strict live runner and passed both shell tests. The two CLI attempts took 20.05 and 42.27 s. Its checkout-reuse script failed both independent tests and its final repair had no extractable script. [External suffix trial](../results/source-32-auto-acr.json) · [Independent regrade](../results/source-32-auto-acr-audit.json)

| Width-32 outcome | Native | In-request | External suffix |
| --- | ---: | ---: | ---: |
| acr patches accepted by the live runner, first / eventually (of 2) | 0 / 0 | 0 / 0 | 0 / 1 |
| Working first-attempt scripts, allowing surrounding prose (of 2) | 1 | 1 | 1 |
| Total acr CLI seconds across both tasks, including failures | 277.63 | 138.29 | 197.85 |
| acr provider output tokens | 17,528 | 9,807 | 13,264 |
| README three-fact passes | 3/3 | 3/3 | 3/3 |
| Total README CLI seconds | 27.17 | 27.82 | 30.51 |
| Explicit false claims that every launcher has a published speed | 3/3 | 1/3 | 0/3 |

None of the external scorer's README final turns matched a source token. All three described a table with published speeds and mentioned experimental models. None explicitly extended that claim to every launcher. On this run the strongest case for width 32 is copy-heavy output, where exactness held and total latency fell. The checkout-reuse task still needs a correct implementation from the model. [External README replies and counters](../results/source-32-auto-readme.json)


## Width-64 replay and opening comparison

The same 512-token replay matched the native digest and all six fresh causal probes at width 64. Ten offers proposed 448 source IDs and matched 278, with four partially rejected offers. Width 32 matched 276 of 368 IDs across twelve offers. The wider verifier checked 80 more source IDs to get two more matched IDs on this replay. The two short-cap and two no-source probes also agreed. Width 64's external suffix control then returned 3/3 exact TOML files in **45.14 s** (6,627 provider output tokens, 146.81 tok/s). The matched in-request and native arms follow the external scorer in this ordering. [Width-64 causal probes](../results/source-64-causal.json) · [External suffix control](../results/source-64-auto-toml.json)

The in-request width-64 arm delivered **161.19 provider output tok/s** across three Pocket Mai TOML edits (6,326 tokens, 39.25 s). The original strict grader passed **1/3**, compared with 3/3 at width 32. Both failing replies placed the correct file in one TOML block and added a caveat about whether more sections might follow. Reconstructing the expected file from the pinned fixture digest and comparing the bytes inside that single block gives **3/3 correct files**. Each workspace remained intact. Final turns matched 1,541 of 1,584 offered source IDs in every repetition. Width 32 took 42.18 s and returned all three files without extra prose. For a client that consumes the whole reply literally, keep both formatting failures in the primary grade. For a client that extracts exactly one code block, use the separate file grade. [Original width-64 replies](../results/source-64-in_request-toml.json) · [Independent file comparison](../results/source-64-in_request-toml-audit.json) · [Same audit at width 32](../results/source-32-in_request-toml-audit.json)

## Completed width-64 Pocket Mai comparison

The three routes ran on the same width-64 service, in external, in-request, native order. Times below include file tools, all output and any retry. The native column measures that service with copying disabled. Use the separate fixed-seven controls when assessing the production configuration.

| Outcome | Native | In-request | External suffix |
| --- | ---: | ---: | ---: |
| TOML replies passing the requested format | 0/3 | 1/3 | 3/3 |
| Exact TOML files in a single extracted code block | 3/3 | 3/3 | 3/3 |
| Total TOML CLI seconds | 109.82 | 39.25 | 45.14 |
| TOML provider output tokens / CLI second | 75.09 | 161.19 | 146.81 |
| acr strict first-attempt / eventual passes, out of two | 0 / 0 | 0 / 1 | 0 / 0 |
| Independently passing first-attempt / eventual extracted scripts, out of two | 0 / 1 | 1 / 1 | 1 / 1 |
| Total acr CLI seconds, including failed attempts | 184.82 | 124.11 | 259.76 |
| acr provider output tokens | 11,524 | 10,408 | 15,881 |
| README three-fact passes | 3/3 | 3/3 | 3/3 |
| Total README CLI seconds | 26.63 | 29.03 | 28.23 |

All nine TOML code blocks contained exactly the intended file, including the final section, `node_83`. Two native replies explicitly described a missing tail. Two in-request replies speculated that more sections might exist. The latter qualify as excess prose under the strict grader. The external scorer returned three clean replies. [Native replies](../results/source-64-native-toml.json) · [Native byte comparison](../results/source-64-native-toml-audit.json) · [In-request byte comparison](../results/source-64-in_request-toml-audit.json) · [External byte comparison](../results/source-64-auto-toml-audit.json)

In-request verification solved clone-depth on the strict repair after 17.65 and 31.57 seconds for the two attempts. Its checkout-reuse attempts took another 74.88 seconds and both failed. With exactly one shell block extracted from each saved reply, every route eventually produced a working clone-depth script and every route failed checkout reuse. A separate live Pocket Mai rerun lets the client apply one block before deciding whether a repair is needed. [Native script audit](../results/source-64-native-acr-audit.json) · [In-request script audit](../results/source-64-in_request-acr-audit.json) · [External script audit](../results/source-64-auto-acr-audit.json)

Width 32 remains the stronger in-request candidate for clients that require a clean complete-file reply. Width 64 merits a separate evaluation for clients that extract one block. Neither width improved README latency consistently. The three README questions are repetitions of one source and prompt. [Native README](../results/source-64-native-readme.json) · [In-request README](../results/source-64-in_request-readme.json) · [External README](../results/source-64-auto-readme.json)

With live one-block extraction enabled, native and in-request each solved clone-depth on the first attempt and failed checkout reuse even after repair. Native took **193.38 s** versus **212.93 s** for in-request, reversing the time ordering from the strict-client acr runs. The in-request route emitted 13,435 provider tokens versus 11,897. The strongest observed throughput gain remains the long TOML copy. [Matched one-block client results](experiment-edit-format.md#fresh-pocket-mai-runs-with-one-block-extraction)
