# Tools that Pocket Mai advertises and can execute

The 16-block run fixed acr clone depth and then received an error for `list-tools`. Both quiet Make-trace controls encountered the same error during checkout repair. A request capture showed that Pocket Mai 1.16.4 had offered the model the provider name `list_tools`. The client records that name as `list-tools`. An offered tool that fails in the dispatcher should count as a tool error. Calling it gives no evidence of an invented name. [Actual clone edit](../results/native-adaptive16-acr.json) · [Make-trace controls](experiment-checkout-make-trace.md)

## Replaying the dispatcher

The actual Pocket Mai CLI received the original acr clone-depth prompt and the pinned `src/acr-wrap` file. A local provider returned one prescribed call and then a final response. Each run started at the same path with fresh client state. All modes allowed the same four file tools. Each also received a wrapped request for the unconfigured `files_list`. The two off controls reproduced all four initial request hashes, tool names, responses and errors within the experiment. [Sixteen CLI captures](../results/pmai-proxy-dispatch.json) · [Replay and cohort selection](../check_proxy_dispatch.py)

| Pocket Mai configuration | First request | Direct read | List tools | Wrapped read | Wrapped unconfigured file listing |
| --- | --- | --- | --- | --- | --- |
| Proxy off, opening and closing | Four file schemas and two proxy schemas | Read the pinned file | Dispatch error | Dispatch error | Rejected |
| Proxy on, default exposure | Three file schemas and two proxy schemas | Same file | Succeeded | Same file | Rejected |
| Proxy on, four file tools explicitly exposed | Same full request digest as off | Same file | Succeeded | Same file | Rejected |

The wrapped read returned the same content hash as the direct read in both enabled modes. With explicit exposure, the first provider request matched the off control across the complete JSON body. The machine test measures dispatch with prescribed replies. It cannot measure which calls Inkling would choose afterward, throughput, or whether the model would fix the repository.

### Where to patch Pocket Mai

In the tested Swift checkout (`e34c50d7`, version 1.16.4), the main loop in `MaiCore/Sources/MaiCore/AgentRuntime.swift` builds the model's tool menu with `ToolProxy.definitions` on every tool-enabled turn. That helper appends both proxy schemas if the catalog contains a hidden entry. `AgentRuntime+Catalog.swift` marks host tools hidden even when the ordinary file tools are all direct. Execution of both proxy wrappers in `AgentRuntime+Tools.swift` checks a separate predicate, `request.usesToolProxy`. It can be false for that same catalog.

Use that effective predicate when building the provider menu too. When false, offer the direct tools allowed for this turn. When true, respect the exposed and hidden sets, including explicit per-tool and group policies that activate proxying. A regression should capture the actual provider request with a hidden host tool present, exercise each offered wrapper, and confirm that a wrapped unconfigured file tool stays unavailable. [Recorded request schemas and dispatch outcomes](../results/pmai-proxy-dispatch.json)

## Frequency in real model runs

Across 27 completed native engine configurations, 225 actual edit attempts had complete tool-result records. Those attempts made 1,047 calls and received 25 tool errors. Eleven errors had exactly the same client error message as the disabled proxy probes, six for `call-tool` and five for `list-tools`. Ten occurred on unsuccessful acr checkout-reuse attempts and one on the successful clone-depth edit. Eight other attempts lacked complete tool records. These are repeated engine trials on the same five historical bugs. They establish frequency in this cohort. They do not establish that correcting dispatch would have rescued ten edits. [Per-attempt errors, exact messages and source reports](../results/pmai-proxy-dispatch.json)

## Live clone-depth pilot

The ordinary eight-block control reproduced the catalog error after applying a correct clone-depth patch. It finished in 14.62 CLI s with 981 output tokens and five provider calls. Four additional real Pocket Mai runs on the same server each applied the same diff and passed both independent regressions. All four used one read, one patch and another read. None called either proxy tool.

| Mode in run order | CLI s | Seconds through grading | Output tokens | Output tok/CLI s |
| --- | ---: | ---: | ---: | ---: |
| Off | 11.68 | 12.43 | 803 | 68.75 |
| Default proxy catalog | 12.38 | 13.04 | 751 | 60.67 |
| Proxy with four tools explicitly exposed | 11.06 | 11.77 | 803 | 72.61 |
| Off again | 11.07 | 11.73 | 803 | 72.52 |

Both warm off controls and explicit exposure produced the same four input and output digests. The default catalog changed the first prompt and gave a different explanation of the same correct patch. The earlier five-call control saw 3,200 cached tokens on its first call and 3,712 on its second. The opening four-call warm control saw 3,712 and 4,736. Output first diverged on the second call. The 803-token runs provide no measured task advantage from explicit exposure. The prior error and the subsequent success occurred under different cache conditions. [Pilot and request-level comparisons](../results/proxy-clone-comparison.json) · [Earlier error](../results/native-timed8-open-acr.json)

## Directed discovery on two repositories

The four warm clone-depth runs never invoked the proxy. The tuned test asked Pocket Mai to discover its tools before inspecting the sdb array declarations and the radare2 list-sort cutoff. It used the calibrated 1.16 engine for all four modes. A successful discovery required a catalog result followed by a successful source read or search. The seven factual fields had independent repository answer keys. Among the ordinary questions on the same engine, the model had answered these two correctly in 7.77 CLI s without a discovery instruction. [Ordinary questions](../results/native-ratio8-initial-expanded-claims.json)

| Client configuration | Discovery before read | Discovery and all fields correct | Correct / wrong / omitted fields | CLI s | Provider output tokens · tok/CLI s |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Off, opening](../results/proxy-discovery-open.json) | 0/2 | 0/2 | 5 / 0 / 2 | 7.99 | 510 · 63.83 |
| [Default proxy catalog](../results/proxy-discovery-catalog.json) | 2/2 | 1/2 | 4 / 0 / 3 | 14.60 | 595 · 40.76 |
| [Proxy with both read tools explicitly exposed](../results/proxy-discovery-exposed.json) | 2/2 | 1/2 | 5 / 0 / 2 | 10.19 | 515 · 50.56 |
| [Off, closing](../results/proxy-discovery-close.json) | 0/2 | 0/2 | 5 / 0 / 2 | 6.59 | 514 · 78.00 |

Both disabled controls requested the advertised catalog on both tasks and received four dispatch errors between them. Both enabled clients completed both discovery requests. The default catalog also executed three wrapped line-range reads. On sdb it returned a follow-up question and omitted all three fields. With explicit exposure it reported the absence of the proposed helper correctly and omitted the two real helper names, as both disabled controls did. All four modes got the radare2 cutoff and selected sort helpers right. Enabling execution improved the requested tool behavior. It produced no factual gain here and took longer than either off control. These eight queries support enabling dispatch when discovery is part of the task. Keep discovery optional for ordinary code questions.

## Four-task transfer comparison

The four configurations each ran the same acr clone-depth and checkout-reuse bugs, aHolyC initializer bug and Parla Markdown-fence bug through the actual Pocket Mai CLI. Each run used a fresh checkout at the same path and the same fixed-seven native server. Both successful fixes passed on the first attempt in every configuration. Every cell in the time-to-fix column includes the project checks. Total CLI time includes unsuccessful attempts and retries. [Per-case grades, token counts, errors and control comparisons](../results/proxy-transfer-comparison.json)

| Proxy setting | Reviewed fixes | Seconds to verified fix, acr clone / Parla | All CLI seconds | Provider output tokens | Output tok/CLI s | Tool errors / disabled wrapper errors | Successful proxy calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off, opening | 2/4 | 9.34 / 33.02 | 327.29 | 19,419 | 59.33 | 3 / 2 | 0 |
| On, default exposed set | 2/4 | 15.00 / 29.91 | 294.82 | 17,344 | 58.83 | 1 / 0 | 1 |
| On, four directly exposed tools | 2/4 | 9.36 / 31.85 | 481.11 | 29,468 | 61.25 | 1 / 0 | 3 |
| Off, closing | 2/4 | 9.38 / 32.78 | 417.84 | 25,889 | 61.96 | 3 / 2 | 0 |

Enabling either proxy configuration eliminated both disabled-wrapper errors seen in each off control. The remaining error was a repeated grep in the default catalog and an attempt to read the workspace root with explicit exposure. The default catalog finished the fastest overall, chiefly because it spent 104.26 CLI seconds on the unsuccessful checkout task compared with 167.19 and 169.87 seconds in the controls. The two off runs themselves differed by 90.55 seconds overall.

All eight checkout attempts left the tree untouched and passed ten of twelve independent behaviors. The default-catalog agent quoted the two real `rev-parse` expressions but wrongly blamed their comparison. Make skips the recipe before either expression executes when the pin changes. On aHolyC, the opening and default-catalog edits fixed the public example and passed both additional initializer layouts, but broke indentation of an ordinary continuation statement. Explicit exposure and the closing control left the formatter untouched. All four arms had two supported completion reports and one response without a completion claim. The remaining two or three responses per arm were empty. No arm claimed a failed edit was fixed. [Checkout behavior checks](../results/proxy-transfer-checkouts.json) · [Make execution trace](experiment-checkout-make-trace.md) · [Formatter checks across layouts](../results/proxy-heldout-layouts.json)

Fix the tool menu in Pocket Mai so it advertises wrappers only when dispatch can execute them. Enabling the existing proxy resolved the dispatch errors, while all four configurations fixed the same two bugs. These runs give no basis for changing the general editing default or promising a task-wide latency gain. [Grader](../grade_proxy_transfer.py)

```sh
python3 light/experiments/check_proxy_dispatch.py /tmp/proxy-dispatch.json --labels adaptive16
python3 light/experiments/pmai_edit_benchmark.py /tmp/proxy-acr.json --edit patch --tool-proxy exposed --workspace-root /tmp/proxy-work
python3 light/experiments/pmai_holdout_benchmark.py /tmp/proxy-heldout.json --tool-proxy exposed --workspace-root /tmp/proxy-work
```
