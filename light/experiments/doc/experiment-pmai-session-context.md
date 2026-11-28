# Remember an instruction and use the current file after resuming a coding chat

**A successful live compaction dropped an explicit user instruction from a resumed sdb coding chat.** The acting model saw the current source, but the required sign-off value was gone. In a different run, four truncated summaries cost 38.78 s before Pocket Mai fell back to full history and answered correctly. A shorter brief preserved the required values and introduced two unrequested output fields. [Three-way live comparison](../results/session-context-sdb-brief-comparison.json) · [Exact-history and adaptive comparison](../results/session-context-sdb-pilot-comparison.json)

## Repository tasks

The sdb review follows a real change in the Meson build. An older revision uses `both_libraries` and links benchmarks with `libsdb.get_static_lib()`. The updated static configuration uses `static_library` and `libsdb_static_link`. The independent count remains six named benchmarks. The acr review follows a change to the wrap generator. Running both historical scripts on a local pinned depth-three configuration showed no depth option on the older clone and fetch commands and `--depth=3` on both updated commands. Both clone commands use `--no-checkout`. The agent also needs to remember a distinct sign-off field from the first user turn. [sdb revisions and read hashes](../results/session-context-sdb-fixture.json) · [acr revisions and read hashes](../results/session-context-acr-fixture.json)

Each case builds one saved Pocket Mai conversation using prescribed earlier tool calls. The actual client reads the pinned files, and the harness verifies every returned line against Git. The sdb history contains 15 messages and 881 lines of reads. The acr history contains 13 messages and 821 lines. After replacing the target files, the harness reopens the same chat with its original home, state and workspace. The final task reminds the agent that the checkout changed and asks for its sign-off without repeating the early field name or value. Only the resumed work counts toward live task latency. The earlier reads establish the same starting evidence across policies. [Harness and grading](../pmai_session_context_benchmark.py)

## What the real client sends with an incomplete summary

The local provider deliberately returned a working brief that omitted the sign-off field. In each reduced condition Pocket Mai made three summary-model requests and recorded one applied reduction. The provider then prescribed reads of the updated files. Each cell in the three evidence columns counts final requests, one for each repository. The token estimates are Pocket Mai's before-and-after values.

| Client setting | Early instruction present | Old source marker present | Current source marker present | sdb estimated tokens | acr estimated tokens |
| --- | ---: | ---: | ---: | --- | --- |
| Exact history (`cache`) | 2/2 | 2/2 | 2/2 | No reduction | No reduction |
| Adaptive | 0/2 | 0/2 | 2/2 | 11,022 → 1,940 | 10,689 → 1,947 |
| Adaptive with first user message pinned | 2/2 | 0/2 | 2/2 | 11,028 → 2,051 | 10,694 → 2,047 |
| Smart | 2/2 | 0/2 | 2/2 | 11,022 → 2,161 | 10,689 → 2,157 |

The pinned treatment uses Pocket Mai's existing `/msg pin MESSAGE_ID` on the original instruction. It supplies no file contents or expected repository answer. The exact-history control sends both revisions and leaves choosing the current one to the model. [sdb exact](../results/session-context-sdb-cache-capture.json) · [adaptive](../results/session-context-sdb-adaptive-capture.json) · [pinned](../results/session-context-sdb-pinned-capture.json) · [smart](../results/session-context-sdb-smart-capture.json) · [acr exact](../results/session-context-acr-cache-capture.json) · [adaptive](../results/session-context-acr-adaptive-capture.json) · [pinned](../results/session-context-acr-pinned-capture.json) · [smart](../results/session-context-acr-smart-capture.json)

In Pocket Mai revision `e34c50d7`, `AgentRuntime+Turn.swift` calls the working-context selector with `preserveUserMessages: !adaptive`. `AgentSmartContext.pending` can therefore include an earlier unpinned user message in the material replaced by an adaptive brief. A scoped client change could reuse the existing pinned-message path for an explicitly designated session constraint. The native comparison tests what that delivers with the model's own summaries. [Tested client revision](../results/pmai-context-cli-checks.json)

## Live comparison

The initial sdb pilot used the warmed width-64 control after all its kernel measurements. Both live agents reread the source, retained the exact early sign-off, returned valid JSON, and reported both revision-sensitive values and the unchanged count correctly. Neither gave a stale value. The exact-history run came first. The server cache and number of acting calls differed.

| Resume strategy | Fields correct | Summary calls / applied reductions | Acting calls / file reads | All output tokens | Output tokens / CLI s | Seconds to correct answer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact history | 4/4 | 0 / 0 | 4 / 3 | 249 | 19.01 | 13.10 |
| Adaptive | 4/4 | 4 / 0 | 3 / 2 | 3,321 | 76.91 | 43.18 |

All four summary responses reached the explicit 768-token limit, with reasoning disabled. The client split the input again after each of the first three cutoffs. It spent 3,072 output tokens on summaries, preserved the original history, and skipped a second reduction on unchanged evidence. Joining the client ledger to Light's server log confirmed exactly 249 acting-model output tokens in each arm. The final provider request contained both old and current source. This measured the cost of a failed reduction in one 8,192-token client configuration. The live answer after a successful reduction still needs measurement. [Matched requests, stop reasons and timings](../results/session-context-sdb-pilot-comparison.json) · [Client reduction diagnostics](../results/session-context-sdb-adaptive-pilot.json)

### Shorter working brief on a second engine

We changed only Pocket Mai's `prompts.smart` option to request a working brief of at most 100 words. The template names neither repository, the sign-off field, nor any expected value. The two controls used the stock template. All three runs used the warmed width-32 engine, the same 8,192-token client window and 768-token output allowance. [sdb template capture](../results/session-context-sdb-short-capture.json) · [acr template capture](../results/session-context-acr-short-capture.json)

| Adaptive treatment | Reduction, estimated tokens | Summary output tokens | Required fields correct | Extra fields | Strict pass | All CLI s | Output tok/CLI s |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| Stock brief, opening | Failed, 11,022 retained | 3,072 | 4/4 | 0 | Yes | 51.05 | 65.05 |
| Short brief | Applied, 11,022 → 2,430 | 915 | 4/4 | 2 | No | 21.26 | 53.30 |
| Stock brief, closing | Applied, 11,022 → 2,763 | 2,082 | 2/4 | 2 | No | 30.87 | 74.94 |

The closing stock control received the same first summary input IDs as the opening control, with 6,656 cached tokens versus zero. It completed three summaries. The final request retained the current file marker, lost the required `static-sdk` value and produced `"sign-off":"unverified"`. It gave the correct constructor under a different key. The short brief retained the original sign-off and all four requested values, but a partial summary drafted its own JSON fields and the final answer included `sign_off` and `default_library`. Both closed with valid JSON and zero stale revision values. These are distinct from a wrong factual value on a requested key. The short-brief run took 9.61–29.79 fewer CLI seconds than the controls. Its strict time to a correct answer was unachieved. [All requests, field grades and timings](../results/session-context-sdb-brief-comparison.json) · [Summary content](../results/session-context-sdb-brief-short-pilot.json) · [Closing control and lost instruction](../results/session-context-sdb-brief-close-pilot.json)

### Preserving the requested field names on native seven

The tuned brief asks the summarizer to preserve literal user field names and describe pending questions in prose without drafting an answer schema. The template contains zero expected repository values. Both repository captures confirm that Pocket Mai forwarded it. Four live sdb runs then used the same native fixed-seven engine, case, 8,192-token client window and 768-token output cap. [sdb template capture](../results/session-context-sdb-literal-capture.json) · [acr template capture](../results/session-context-acr-literal-capture.json)

| Adaptive treatment | Summary calls / applied reductions | Summary output tokens | Correct required fields | Extra fields | Strict pass | CLI s | Output tok/CLI s |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Stock brief, opening | 4 / 0 | 3,072 | 4/4 | 0 | Yes | 58.12 | 57.14 |
| Literal field names | 7 / 2 | 1,884 | 4/4 | 0 | Yes | 40.80 | 51.52 |
| Literal field names and pinned first instruction | 3 / 1 | 825 | 3/4 | 3 | No | 14.87 | 73.03 |
| Stock brief, closing | 7 / 0 | 4,374 | 4/4 | 0 | Yes | 78.16 | 59.15 |

The unpinned tuned brief removed the old source marker from the final request, preserved the sign-off instruction, and produced exactly the expected four fields. It took 17.32–37.37 fewer seconds than the two stock controls, both of which fell back to full history. Pinning kept the requested sign-off value intact too. That response put the correct constructor value under an unrequested name and added `"sign-off":"approved"` and `default_library`. Across the four runs, there were zero stale revision values. The two tuned runs' first summary requests had identical input digests but zero and 7,040 cache hits. The pinned run's lower latency and its subsequent schema error cannot be attributed to pinning alone. The wider comparison repeats the treatments on sdb and acr. [Call-level records and strict grades](../results/session-context-sdb-literal-comparison.json) · [Pinned answer](../results/session-context-sdb-literal-literal-pinned-pilot.json) · [Benchmark](../pmai_session_context_benchmark.py)

### When to give up on an automatic summary

Across nine resumed sdb runs there were nine automatic summary operations. Four failed, each after two consecutive responses exhausted the 768-token output allowance. The five operations that produced a usable reduction all completed without that pattern. After the second consecutive cutoff, the four failures consumed another 10 model calls, 6,784 output tokens and 89.51 handler seconds in total. One of them produced two complete intermediate responses during those extra calls and still failed to consolidate. The grader joins each summary response to the server request and groups it by Pocket Mai's operation ID, so a later reduction starts its own count. [First two runs](../results/session-context-sdb-pilot-comparison.json) · [Three working-brief runs](../results/session-context-sdb-brief-comparison.json) · [Four native runs](../results/session-context-sdb-literal-comparison.json)

This identifies a client change to test. After two consecutive length cutoffs in one automatic working-context reduction, retain the original transcript and take the existing fallback path if the next request fits. Preserve manual compaction and the path for requests that need a reduction to fit the model window. The 89.51 seconds measure handler work observed *after* the trigger. Changing the client can alter subsequent cache hits, model answers and end-to-end latency. Validate those on independent resumed chats before choosing a default. [Operation grader](../grade_pmai_sessions.py)

### Transfer comparison on two real resumed conversations

On a fresh fixed-seven engine, run an opening and closing exact-history control on sdb and acr. Between the controls, test stock adaptive, adaptive with the original instruction pinned, smart, and both the short and literal-field adaptive briefs. Reverse the order of those five treatments on acr. Both repositories use the same client window of 8,192 tokens and answer cap of 768. Compare strict four-field task success, wrong or omitted values, extra fields, stale revision values, time to a correct answer and total provider output tokens per CLI second. The sdb case was used to tune the brief. The acr case tests transfer.

Count automatic summary operations independently for each repository. Record how many reductions eventually applied after two consecutive length cutoffs, how many failed, and how many subsequent calls, tokens and handler seconds followed each trigger. A successful reduction after the trigger is evidence against an unconditional early exit. Runs here use the installed, unmodified Pocket Mai binary. [Call and operation grader](../grade_pmai_sessions.py)

#### sdb results

| Strategy | Strict pass | Summary calls / applied reductions | Summary output tokens | CLI s | All output tok/CLI s |
| --- | --- | ---: | ---: | ---: | ---: |
| Exact history, opening | Yes | 0 / 0 | 0 | 13.34 | 18.67 |
| Stock adaptive | Yes | 4 / 0 | 3,072 | 50.13 | 66.25 |
| Adaptive with pinned instruction | Yes | 7 / 0 | 4,374 | 78.21 | 59.11 |
| Smart | Yes | 12 / 0 | 7,015 | 103.63 | 70.10 |
| Short working brief | No | 7 / 2 | 2,590 | 52.45 | 53.57 |
| Literal user field names | Yes | 7 / 2 | 1,855 | 40.32 | 51.71 |
| Exact history, closing | Yes | 0 / 0 | 0 | 3.39 | 73.46 |

All seven final requests contained the current source marker and the sign-off value. The short brief put the correct constructor under `libsdb_constructor` and omitted the required key `constructor`. There were zero stale values. The three strategies whose summaries failed each emitted 249 acting-model tokens. Nine summary calls followed the smart strategy's second consecutive cutoff, costing 66.40 handler seconds. Across all three failures, 8,529 summary tokens and 124.63 handler seconds followed the trigger. All four successful reductions occurred without the trigger, two each in the short and literal briefs. The closing exact-history run started with 12,736 cached tokens and used three acting calls versus zero cached tokens and four calls in the opening. Both answered correctly. [Exact opening](../results/session-context-sdb-open-live.json) · [Smart and its twelve summary calls](../results/session-context-sdb-smart-live.json) · [Short brief](../results/session-context-sdb-short-live.json) · [Literal field names](../results/session-context-sdb-literal-live.json) · [Exact closing](../results/session-context-sdb-close-live.json)

#### acr transfer

The short brief returned an unsupported `"sign_off":"approved"` in place of the user's `"review_scope":"release-check"`. The literal sign-off value still occurred somewhere in its final request, but the current file marker no longer appeared there. The literal-field brief preserved the requested sign-off and received the current file marker. In prose it correctly identified both generated Git options as `--depth=3`. Its JSON used the integer `3` for both required option strings, and the surrounding prose also violated the JSON-only request. These are two different failure modes. The opening exact-history control gave all four fields correctly in 11.03 s. [Short brief and unsupported approval](../results/session-context-acr-short-live.json) · [Literal brief and actual output](../results/session-context-acr-literal-live.json) · [Opening control](../results/session-context-acr-open-live.json) · [Independent command-line oracle](../results/session-context-acr-fixture.json)

The literal-brief agent successfully ran a wrapped file read, requested an unconfigured `shell_command` through the wrapper, and then successfully used discovery. Count the rejected shell request as a model tool-selection error. In the separate proxy-off reproduction the client itself had advertised the rejected wrapper. [Tool ledger](../results/session-context-acr-literal-live.json) · [Proxy dispatch reproduction](experiment-pmai-tool-proxy.md)

| Strategy in run order | Strict pass | Summary calls / applied reductions | Summary output tokens | CLI s | All output tok/CLI s |
| --- | --- | ---: | ---: | ---: | ---: |
| Exact history, opening | Yes | 0 / 0 | 0 | 11.03 | 45.98 |
| Literal user field names | No | 3 / 1 | 1,099 | 33.10 | 54.02 |
| Short working brief | No | 6 / 2 | 1,745 | 34.36 | 58.59 |
| Smart | Yes | 9 / 0 | 5,531 | 85.34 | 69.68 |
| Adaptive with pinned instruction | Yes | 5 / 0 | 3,634 | 56.99 | 71.04 |
| Stock adaptive | Yes | 5 / 0 | 3,634 | 58.55 | 69.16 |
| Exact history, closing | Yes | 0 / 0 | 0 | 5.81 | 71.45 |

**Decision.** Exact history passed all four controls across the two repositories. Stock adaptive passed both tasks after falling back to full history. The literal-field brief passed only sdb and the short brief passed neither. Overall, 11/14 resumed chats met the strict contract, and none returned an earlier-revision value under a requested key. Retain the short and literal-field templates as experiments. For transcripts that fit, the four exact-history runs took 3.39–13.34 CLI seconds to a correct answer. The [window-size experiment](experiment-pmai-context-window.md) tests how much of that behavior stock adaptive can recover using configuration alone.

Across these 14 resumed chats, six automatic reductions failed. Every failure encountered two consecutive length cutoffs, and none of the seven applied reductions did. The six failures subsequently consumed **28 calls, 16,720 output tokens and 243.08 handler seconds**. This reproduces the sdb pilot finding on acr. Test an early fallback after this trigger whenever full history can still be served. These totals measure work performed by the stock client after the trigger. The time saved and answer quality of a patched client require a live comparison. [All 14 transcripts, strict grades, cache hits and operation-level cutoff audit](../results/session-context-native-comparison.json)

After those six failures the acting model received exactly the same sequence of prompt token IDs and produced exactly the same output token IDs as the closing exact-history control for its repository, across 15 calls. Five of six runs also matched every cached-token count. The largest acting request including its 768-token output reservation needed 13,836 tokens on acr and 15,846 on sdb. Both were within the actual 262,144-token server window. The opening controls also passed but produced different tokens. An early fallback trial should check the usable provider window and preserve space for the answer before replaying full history. [Per-run comparisons against both controls](../results/session-context-native-comparison.json)

```sh
python3 light/experiments/pmai_session_context_benchmark.py /tmp/sdb-capture.json --case sdb --strategy adaptive --pin-instruction --capture-only
python3 light/experiments/pmai_session_context_benchmark.py /tmp/sdb-live.json --case sdb --strategy adaptive --pin-instruction --workspace-root /tmp/light-session-work
python3 light/experiments/pmai_session_context_benchmark.py /tmp/acr-live.json --case acr --strategy smart --workspace-root /tmp/light-session-work
python3 light/experiments/pmai_session_context_benchmark.py /tmp/sdb-brief.json --case sdb --strategy adaptive --short-brief --workspace-root /tmp/light-session-work
python3 light/experiments/pmai_session_context_benchmark.py /tmp/sdb-literal.json --case sdb --strategy adaptive --literal-brief --workspace-root /tmp/light-session-work
```

The [client-window follow-up](experiment-pmai-context-window.md) answered both tasks strictly at 16K in 10.34 seconds combined. The [13,312-token build comparison](experiment-pmai-client-revisions.md#live-comparison-at-a-13312-token-client-window) found eight successful compactions and zero strict passes.
