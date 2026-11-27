# Coding-agent experiments for Inkling Light on Thor

The next priority is checked inference inside `light/`. Use Pocket Mai as the end-to-end benchmark and hold its prompts, tools and retry policy fixed across engine variants. The [Light experiment requirements](../AGENTS.md) apply to every proposal below.

## Greedy DSpark selection and how far to draft

**Decision.** Keep stock selection and seven proposals as the defaults. The fused Light kernel nearly halved selection time on Thor. It saved 17.6 µs per seven-pick block. The candidate's checked tok/s and time to a passing Pocket Mai patch are still unmeasured. [Kernel](../kernels/selection.py) · [Draft integration](../verified_vocab.py) · [Raw GPU measurements](../results/selection-thor.json)

### Why seven

The checkpoint defines a block of eight positions. One is the known anchor. The draft backbone processes the block together and the local INT8 head projects all seven base-logit rows in one call. In the Markov head each winner becomes the previous token for the next state update. This requires seven successive decisions to generate this checkpoint's full proposal. The target checks the prefix in one batched pass. On an ordinary decode step it can commit the accepted prefix and one target token, up to eight tokens total. The checked-out Inkling speculator rejects adaptive verification and its model constructor enforces seven configured draft tokens. [Checkpoint configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/config.json) · [Inkling speculator](https://github.com/vllm-project/vllm/blob/main/vllm/models/inkling2/speculator.py) · [Inkling draft model](https://github.com/vllm-project/vllm/blob/main/vllm/models/inkling2/nvidia/dspark.py)

### Fusing selection

The candidate computes BF16-rounded addition and softcapping, finds the first maximum within each tile, then reduces the tile winners and returns the mapped target ID. This takes two launches per position. The stock 32K path uses four for softcap, partial and final argmax, and ID lookup. Both use the same shortlist and teacher. [Triton implementation](../kernels/selection.py) · [GPU benchmark](../check_selection.py)

| GPU work for one seven-proposal block | Median µs, repeat run |
| --- | ---: |
| Stock selection, complete | 37.41 |
| Stock softcap / argmax / ID lookup timed separately | 9.64 / 17.97 / 10.34 |
| Fused selection, 128 / 256 / 512 / 1,024 / 2,048 rows per tile | 24.99 / 20.09 / **19.79** / 21.18 / 23.36 |
| INT8 base projection, seven rows together | 293.18 |
| INT8 folded Markov bias, seven separate calls | 164.42 |

Thor ran in MAXN with CUDA 13.0, host Torch 2.13.0+cu130 and Triton 3.7.1. The stock reference used the upstream kernel sources recorded in the raw results. Each median uses 21 shuffled CUDA-event samples on replayed graphs with seeded synthetic inputs. Each graph contains 16 copies for selection and four for projections. The first sweep also favored tile 512, at 19.80 µs versus 37.27 µs stock. Each sweep checked 400 winning IDs, including BF16 saturation and near ties, NaNs, infinities, strided rows, partial tiles and changed inputs and ID maps during replay. A separate hook check changed the real shortlist packing between graph replays on a model stub and recovered the expected three target IDs in stock, fused and audit modes. The production-logit check needs an audit launch. [Both sweeps and individual samples](../results/selection-thor.json)

**Stock end-to-end control.** At checkpoint `c9d0283`, the 32K greedy profile produced 4,608 checked output tokens at **52.73 tok/s** across code, prose and math. Each fixed-ID prompt ran three times after a warmup, 512 tokens each with identical output IDs across its repeats. This rate includes prefill and HTTP time. As a scale estimate, even at one draft block per output token, a saving of 17.6 µs per block would recover about 9 ms per 512 tokens if it translated directly to wall time. [Raw checked IDs and timings](../results/selection-checked-stock.json)

| Stock Pocket Mai 1.16.4, real sdb task | Independent grading | Provider output tokens | Wall time including diagnostic and grading | Output / wall time |
| --- | --- | ---: | ---: | ---: |
| Recursive output filenames | Passed after one repair | 2,791 | 46.85 s | 59.6 tok/s |
| Terminal flags | Failed, repair reached 180 s timeout | 12,851 recorded | 221.33 s | 58.1 tok/s |

The runner reproduced the failures on each parent and checked the upstream fixes. The stock service was already warm. The running container could serve these controls, but this session lacked Docker access to reload its captured graphs with the candidate. The fused/audit Pocket Mai arms, full-target verifier timings and an inference-quality comparison remain open. [Prompts, attempts, tests and timeouts](../results/selection-sdb-stock.json) · [Task provenance](#historical-sdb-bugs-through-pocket-mai)

### Would fewer steps improve throughput?

In a separate archived Thor trace covering 3,578 native blocks, the fraction accepting each successive position was **68.95%, 46.45%, 33.29%, 22.16%, 16.71%, 12.16% and 8.27%**. This was a full-vocabulary probabilistic draft on code, prose and math. The table reuses those seven-step prefixes to price a cut. Its GPU timing column is a separate 32K greedy microbenchmark using fixed synthetic latents, the base and fold INT8 projections and fused selection. [Archived counts and timed prefix samples](../results/selection-thor.json)

| Proposals kept | Expected tokens committed on the archived prefixes | Reduction in whole-block time needed to beat seven | Local projection + selection time on Thor |
| ---: | ---: | ---: | ---: |
| 3 | 2.487 | >19.26% | 387.52 µs |
| 4 | 2.708 | >12.06% | 415.69 µs |
| 5 | 2.876 | >6.63% | 439.55 µs |
| 6 | 2.997 | >2.69% | 467.94 µs |
| 7 | 3.080 | Reference | 493.18 µs |

For a prefix of length `k`, estimated progress is `1 + sum(P(position i is accepted), i=1..k)` on ordinary, nonterminal blocks. Compare that progress divided by the **entire block time**, including draft backbone, recurrent head, target verification and dispatch. Keeping four saved 77.50 µs in the measured head and would require a 12.06% shorter whole block under the archived acceptance mix. The measurements do not establish that four wins. Shorter blocks can also change subsequent anchor positions and expert routing.

**Next depth experiment.** Measure fixed depths four and seven first, including target verification GPU time on the same real coding tasks. Keep the checkpoint's eight-position backbone initially. Capture a four-step Markov path, pass its valid length to the scheduler, and execute a four-proposal target verification. Dropping three IDs after the seven-step graph has run leaves the draft cost in place. For a dynamic trial, choose the depth before graph dispatch using recent accepted-prefix lengths and measured whole-block times. Occasionally run seven to observe late-position acceptance when the controller usually chooses four. Compare to both fixed depths on held-out pmai tasks, including task passes, time to a passing patch and output-ID agreement. The published DISCO method motivates measuring adaptive lookahead on this hardware. [Dynamic Speculation Lookahead](https://arxiv.org/abs/2405.04304)

### Reproducing the comparison

Run the GPU checker in the patched Light image. On the server, `--draft-selection audit` compares both kernels on real logits, follows the stock token trajectory and reports compared/mismatched IDs in `/health`. Use the separate `stock` and `fused` modes for timings. `--draft-metrics` enables native block counts and per-position accepted-token totals. The sdb runner saves their before/after snapshot per task when the server exposes them. Keep the server exclusive during each run. Use identical metrics settings on both timing arms, rotate stock → fused → stock, and warm the same prompts after each restart. [Server options](../server.py) · [Real-repository harness](../pmai_repo_benchmark.py)

```sh
# Inside the patched Light image
python3 /work/light/check_selection.py /tmp/selection-gpu.json

# Start one profile at a time on Thor. Repeat with audit and fused.
light/run-inkling-light.sh --draft-selection stock --draft-metrics

# From the host, once each profile is serving
arm=stock
python3 light/benchmark.py "/tmp/checked-$arm.json" --engine light --checked-only --unchecked 0 \
  --tokens 512 --repeats 3 --prompt-file light/results/checked-512.json
python3 light/pmai_repo_benchmark.py "/tmp/sdb-$arm.json" --repo /home/pancake/prg/sdb \
  --diagnose-first --tasks recursive_output terminal_flags
```

## Other experiments by objective

| Desired result | First choice | Evidence and decision |
| --- | --- | --- |
| More working patches | Apply the smallest requested edit, run an independent test, and give Inkling one repair attempt with the actual failure output. | On two historical sdb bugs, the tuned workflow produced one passing patch and the baseline produced zero. The diagnostic and tool guidance changed together. Keep the workflow experimental pending replication on other repositories. [Real-repository trial](#historical-sdb-bugs-through-pocket-mai) · [Execution feedback](https://arxiv.org/abs/2304.05128) |
| Fewer invented APIs or unsupported repo claims | Retrieve the checked-out definition, signature and a real call site before answering. Record the tool result that supports any claim about tests. | At 128K the focused input passed 4/5 tasks and native full context passed 3/5. This small result motivates a retrieval trial. Measure wrong symbol and signature references, unsupported claims and whether the agent answers questions for which evidence exists. [128K retest](long-context.md#checked-128k-retest-on-the-optimized-server) · [RepoCoder](https://aclanthology.org/2023.emnlp-main.151/) |
| Higher draft acceptance on newly written code | After measuring the fixed-vocabulary kernel, test refreshing some of the 32K rows from recently committed tokens. | On a saved 512-token code trace, refreshing reduced positions outside the shortlist from 61 to 32. Widening the fixed shortlist to 49K still missed 61. Time the refresh on Thor and count how many extra proposals the teacher accepts. [Token replay](#two-experiments-that-can-be-sized-from-the-saved-traces) |
| Lower agent latency today | Use checked source copying when returning a complete edited file. Let the main Pocket Mai agent choose tools with `--tool-agent -`. | Copying completed one exact edit in 6.84 s versus 16.66 s with native DSpark. In a separate 53-tool comparison, inheriting the main role took 18.45 s versus 35.05 s with a separate role. The README summary saw essentially no copy benefit. [Edit timings](pmai.md#output-beyond-512-tokens) · [Tool-role comparison](pmai.md#why-the-tool-role-matters-with-the-full-swift-configuration) |

**Proposed comparison with repository retrieval.** Compare the current workflow, test feedback alone, symbol retrieval alone and both together on the same held-out repository tasks. Give every arm the same wall-time and tool-call budget. Keep the acceptance tests hidden from the agent and give it a separate diagnostic test it can run. Record first-attempt passes, eventual passes, time, and claims contradicted by the checkout or tool log. This tells us which intervention earns its cost and whether combining them helps.

## Patch–test–repair trial

### Historical sdb bugs through Pocket Mai

The repository benchmark exports the parent of each fix into a fresh workspace. Pocket Mai can grep, read ranges and patch files. The runner builds the edited C file in a separate checkout, executes a CLI diagnostic, and grades it with the upstream regression script and the existing database deletion test. A pass requires a changed target file, an otherwise intact workspace, a successful agent exit and passing checks. Both unmodified parents failed their diagnostics and upstream regression scripts. Both reference fixes passed. [Runner](../pmai_repo_benchmark.py) · [Terminal option regression](https://github.com/radareorg/sdb/commit/070d0bd5e3f78a15535a9e0aa602c8ff34a4067e) · [Recursive filename regression](https://github.com/radareorg/sdb/commit/105c54560e8a23b7699112fad5bc7416aa20fbe1)

- **Terminal flags.** The parent printed the version followed by usage and exited with status 1. The public diagnostic checks `sdb -v`. The upstream script also checks help, error handling, base64 and JSON output.
- **Recursive output.** On a real `.sdb.txt` input, the parent generated `palette.sdc` where the build expected `palette.c`. The public diagnostic checks the local output files. The upstream script also exercises `SDB_OUTPUT_DIR`, compiles and runs the generated C and queries the resulting database.

The baseline asks for a patch and supplies the real diagnostic after a failure. The tuned workflow also puts the original failure in the first prompt and names the available navigation and patch tools. On the first baseline terminal-flags run the agent searched for unavailable tools and ran into the output cap. Each profile has the same seven-turn, six-tool-call, 2,048-token-per-turn and 180-second-per-attempt limits. Only the public diagnostic can trigger a repair. The upstream regression outputs stay outside the chat.

| Historical sdb workflow | Terminal flags | Recursive filenames | Total task time | Provider output / wall time |
| --- | --- | --- | ---: | ---: |
| First patch only | Fail | Fail | 160.14 s | 8,783 tokens / 54.8 tok/s |
| Add one repair with the failing diagnostic | Fail | Fail | 313.93 s | 18,295 tokens / 58.3 tok/s |
| Give the reproduction and file-tool guidance up front, then allow one diagnostic repair | Fail | Pass on repair | 132.62 s | 8,140 tokens / 61.4 tok/s |

Times are summed across both tasks, including unsuccessful attempts, builds and the public diagnostics. The tuned arm includes the cost of obtaining the initial diagnostics. Provider counts include reasoning and tool calls across all turns. Grading with withheld regression tests and preparing the reference snapshots are outside the timed path. Each case ran once per profile on the same running Thor, in opposite orders with fresh workspace paths. The engine's caches could warm between runs. [Baseline records](../results/patch-sdb.json) · [Tuned records](../results/patch-sdb-tuned.json)

**Decision.** Keep the tuned workflow experimental. On recursive filenames, the first tuned attempt only inspected the sources. Its repair changed `src/tool.c` and finished the task in **50.36 s** including the first attempt. Reapplying the saved diff to a fresh parent checkout reproduced the passing CLI, generated-C and database checks. On terminal flags, both tuned attempts spent their tool budgets inspecting the file and left it unchanged after **82.26 s**. All four baseline CLI invocations exited successfully and also left their target files unchanged. The evidence supports checking the diff and executing the tests before reporting success. Two defects in one project leave the effect on general coding performance open.

Reproduce with a local clone containing the pinned commits, a C compiler, GNU Make, Pocket Mai and a running Light server. The second command reverses case order.

```bash
python3 light/pmai_repo_benchmark.py /tmp/sdb-baseline.json --repo /path/to/sdb
python3 light/pmai_repo_benchmark.py /tmp/sdb-tuned.json --repo /path/to/sdb --diagnose-first --tasks recursive_output terminal_flags
```

### Synthetic SQL control

Swift Pocket Mai reads two files and applies a real patch to `report.sql` in a fresh workspace. The four SQLite reports cover invoice totals across a one-to-many join, merging intervals, historical prices and downtime inside a reporting window. Each has two independent databases with explicit expected rows. The harness runs the edited query on both. It grades the on-disk result, the CLI exit status and whether the agent preserved the schema and workspace contents. [Harness](../patch_benchmark.py) · [Fixtures and expected rows](../fixtures/patch-repair.json)

A failing diagnostic triggers exactly one additional CLI attempt in each of two branches. Both resume the same saved conversation from the same failed file. The control learns that the test failed. The feedback branch also receives the diagnostic input, expected rows and actual rows or SQLite error. The held-out input and grade stay outside both conversations. A diagnostic pass ends the workflow even if the held-out grade fails. The harness supplies test feedback between CLI runs.

With checked Light running locally and `pmai` on the path, reproduce the two orders from the repository root.

```bash
python3 light/patch_benchmark.py /tmp/patch-repair.json
python3 light/patch_benchmark.py /tmp/patch-repair-reverse.json --tasks outage_minutes asof_price coverage_islands invoice_totals
```

Each CLI attempt gets up to five model turns, four tool calls, 1,536 output tokens per turn and 150 seconds. The two retry branches have equal budgets. Each workflow's time includes the common first attempt and any retry it actually uses, including unsuccessful attempts and diagnostic grading. The offline held-out grade and experiment bookkeeping are excluded. [Forward order](../results/patch-repair.json) · [Reverse order](../results/patch-repair-reverse.json)

| Workflow on synthetic SQL cases | Passed both tests, two runs of four tasks | Total workflow time | Solved tasks/hour |
| --- | ---: | ---: | ---: |
| Stop after first patch | 4/8 | 220.06 s | 65.4 |
| One retry told only that the test failed | 6/8 | 328.19 s | 65.8 |
| One retry with diagnostic input, expected rows and actual output | 6/8 | 295.86 s | 73.0 |

Both retries recovered the same two additional cases. The diagnostic-feedback branch used 32.33 fewer seconds in total. On both interval attempts the diagnostic-feedback patch passed its visible test and failed the held-out test. The grader treats intervals ending at 20 and starting at 21 as separate. The natural-language request said “touching integer intervals”, which leaves room for a different interpretation. These are four synthetic cases repeated in separate orders. The counts measure patch behavior on those cases.

## Measured starting point

| Workload | Observed result | What it tells us |
| --- | --- | --- |
| Return a complete 84-section TOML file with one changed setting | Best warm CLI runs reached 272.0 provider-output tok/s in 6.84 s with copying and 111.7 tok/s in 16.66 s with native DSpark on the same server. Both used one read, returned the same visible file and counted 1,860 output tokens. | A 2.44× improvement for this edit. The oracle checked the printed file and that the original stayed intact. An applied patch with passing tests is a separate task. [Copy runs](../results/pmai-edit-single-read.json) · [Native runs](../results/pmai-edit-single-read-native.json) |
| Read and summarize the README | Best warm CLI runs took 9.08 s on Light and 9.04 s on optimized stock. Light's final turn made zero copy attempts. Another summary passed the keyword grader while implying that all listed models had a published Thor speed. | Copying offers little leverage on a paraphrase. A file read and three matching facts can coexist with an invented claim. [Timings and example](pmai.md#standard-readme-results-on-this-thor) · [Grader](../pmai_benchmark.py) |
| Generate 512 tokens from fixed prompt IDs | Across code, prose and math, checked Light reached 51.5 tok/s and optimized stock 54.3. On the code prompt alone they reached 72.4 and 81.1 tok/s. Each arm ran three repetitions per prompt. | General checked decode has room to improve. The 2,024 tok/s result used the unchecked fitted draft. That path also failed all five focused 256K-source tasks. [Checked records](../results/checked-512.json) · [Stock records](../results/isolated-optimized.json) · [Quality by mode](long-context.md) |

On six strict tasks run twice, checked copying and native DSpark each passed 6/12 attempts. Both passed the executable Python cases. At 128K, focused evidence passed 4/5 tasks and full-context Inkling passed 3/5. The focused model still returned 72 for a calculation whose correct result was 96. These observations motivate different tests for instruction following, missing evidence, and mistakes made with the evidence in hand. [Strict outputs](../results/adaptive-quality-span512.json) · [Long-context retest](long-context.md#checked-128k-retest-on-the-optimized-server)

## What the current implementation spends time on

The local health endpoint on 2026-11-27 matched the checked profile at checkpoint `c9d0283`. Chat uses temperature zero, full-target checking, greedy seven-proposal DSpark, a 32,768-row draft vocabulary, small-route alignment, serial tools and a 512-token maximum copy span. The raw endpoint defaults to native DSpark. The 262,144-token window includes up to 8,192 output tokens by default. The engine serves one GPU request at a time with 16 GiB of BF16 KV, a 2,048-token scheduler budget, 32,768-token prefix checkpoints and decode-only CUDA graphs. [Launcher](../run-inkling-light.sh) · [Server settings](../server.py) · [Engine configuration](../target.py)

| Path | Implementation detail that matters for the next experiment |
| --- | --- |
| Target and MoE | Inkling's 24 physical layers make 48 visits per token. On SM110, Light uses the Triton short convolution and residual-mix fallback, the Triton DSpark cache writer, and stable MoE row alignment ahead of Humming's NVFP4/MXFP8 expert GEMMs. The small-route kernel uses one launch for up to 64 eligible flattened routes. At 8 routes and block size 64 it took 1.50 µs versus 2.95 µs. At 64 routes it took 2.67 versus 3.00 µs. The vision FA2 patch is a compatibility fix in the shared launcher. Light loads the language model only. [Thor patches](../../inkling-thor.py) · [Small-route kernel](../kernels/routes.py) · [Timing by shape](../results/small-route-alignment.json) · [Model architecture](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| Native draft | Row-scaled INT8 draft weights feed low-row-count BF16 dot products with FP32 accumulation. The greedy shortlist gathers base and Markov projection rows into fixed-address buffers for graph replay. It draws from control tokens, frequent prompt IDs and common tokenizer ranges. Full Inkling still scores its full vocabulary. [Q8 kernel](../../inkling_kernels/gemv_q8.py) · [Draft modifications](../../inkling_kernels/draft.py) · [Vocabulary selection](../verified_vocab.py) |
| Source verifier | The sampler indexes recent prompt tokens, stores the last occurrence of each anchor, and starts offering 48-token spans after a 32-token visible-text match. It can double the span to 512. Each check opens a vLLM scoring request using cached-prefix reads and suffix prompt log probabilities. Python compares teacher winners, commits through the first correction when allowed, then resumes. Automatic tool decisions and arguments stay on native Inkling. The optional eight-token source-consensus GPU table was slower on the README and is off. [Sampler](../adaptive.py) · [Scorer](../target.py) · [Consensus experiment](sampling.md#cache-aware-scoring-and-native-proposals) |
| Conversation-fitted draft | A separate path fits hidden features and packs 2,048 of 9,216 MLP neurons and 12,288 vocabulary rows. Its Triton score/reduction applies a repetition penalty and picks winners on device. Short agreement probes still released malformed Python in the loose mode. The numeric checker can regenerate the whole answer, so this path needs an incremental exact verifier to compete as a coding drafter. [Draft and fit](../draft.py) · [Shortlist kernels](../kernels/shortlist.py) · [Numeric checker](../repair.py) · [Executable trial](sampling.md#let-the-fitted-draft-write-unverified-text) |

## Two experiments that can be sized from the saved traces

**Recover tokens the draft cannot currently propose.** I replayed the selection order in `DraftVocabulary.prepare` on the first checked repetition of each 512-token workload. The rolling variant uses the same 32,768 slots. Every 64 committed tokens, it takes controls first, then distinct IDs from the last 256 committed tokens in most-recent-first order, then fills from the original prompt shortlist. Each refresh sees only the preceding output. Counts below include repeated occurrences. [Selection code](../verified_vocab.py) · [Prompt and output IDs](../results/checked-512.json)

| Output positions outside the draft vocabulary | Fixed 32,768 rows | Fixed 49,152 rows | Rolling 32,768 rows |
| --- | ---: | ---: | ---: |
| Code, 512 positions | 61 | 61 | 32 |
| Prose, 512 positions | 44 | 33 | 36 |
| Math, 512 positions | 86 | 78 | 46 |

Coverage is a prerequisite for a matching proposal. Some of these positions would be supplied by the teacher anyway. To find the speed benefit, time an incremental row update, record the first mismatch at each draft depth, and measure committed tokens per millisecond. Repacking six full tensors on each refresh could consume the gain. Keep control IDs pinned and preserve graph buffer addresses. [Gather implementation](../verified_vocab.py)

**Price a faster copy verifier before building one.** On one matched middle-edit replay at cap 512, 1,469 of 1,919 proposed positions matched across seven copy checks. Of 4.77 seconds wall time, 1.57 s was in those checks and 3.17 s in native stream calls. Halving the measured check time alone would give about 3.99 s, a 1.20× improvement on this request. At cap 1,024 the sampler still made seven checks and still matched 1,469 positions, while scoring 2,175. A better source boundary or faster native generation can address costs that raising the cap cannot. The sampler's `target_passes` counts a whole native stream as one entry. Actual native verification steps require engine counters. [Matched replay](../results/pmai-edit-span-replay.json) · [Counter implementation](../adaptive.py)

An earlier native streaming benchmark recorded 3,101 accepted draft tokens from 1,546 seven-token proposals, about 2.01 accepted drafts plus one teacher token per step. At constant step time, increasing average progress from 3.01 to 4 tokens would give about 1.33× decode throughput. This is a sensitivity estimate. More verified positions can increase the union of routed experts and the cost of the step. Record both quantities on the same coding trace before choosing a new draft architecture. [Local counter deltas](../results/environment.json) · [Same-model expert traffic analysis on RTX](https://huggingface.co/blog/inkling-2-mini-inference-hillclimb)

## Directions and decision criteria

“Now” means the existing engine or saved traces can support a small controlled trial. “Prototype” means a serving or client change. “Research” means training, a new backend, or a change to the target's numerical behavior. Each gain below is a hypothesis for Thor.

| Order | Direction | First experiment and deciding measurement |
| --- | --- | --- |
| Now | **Measure solved work and unsupported claims** | Extend the existing CLI fixtures with held-out repositories, new functions, real patch application, stale API examples and questions whose answer is absent. Check symbols and signatures against the checkout, tests against actual exit status, and factual statements against file spans. Count formatting failures separately. Report first-attempt pass rate, unsupported claims per checkable claim, and solved tasks per total wall hour including failures. [Current grader](../pmai_benchmark.py) · [SWE-bench](https://arxiv.org/abs/2310.06770) · [CodeHalu](https://arxiv.org/abs/2405.00253) |
| Now | **Emit a small edit, apply it and test it** | Where the user wants a file changed, compare returning a whole file against a structured replacement with an exact old-text precondition. Have the client check uniqueness, apply it in a fixture checkout and run an independent test. Allow one correction using the actual diagnostic. Score final tree, regressions and seconds to green. Keep whole-file output for requests that explicitly require it. [SWE-agent](https://arxiv.org/abs/2405.15793) · [Execution feedback](https://arxiv.org/abs/2304.05128) |
| Now | **Use one tool-decision role and budget by task** | Start with Pocket Mai's `--tool-agent -`. With 53 tools, the paired role experiment took 18.45 s with the inherited role and 35.05 s with a separate role. Sweep reasoning effort and output budget for reads, edits and multi-file questions. A 128K tool fixture exhausted 64 tokens and succeeded with 256. Report exact calls, time to first correct call, reasoning tokens and unfinished turns. [Role comparison](pmai.md#why-the-tool-role-matters-with-the-full-swift-configuration) · [Budget retest](long-context.md#checked-128k-retest-on-the-optimized-server) |
| Now | **Make long context cheaper to reuse** | Keep stable instructions, tool order and snapshot prefix. Append changed-file evidence with explicit revision IDs and test an edit near the beginning of the snapshot. Compare native cold prefill, warm prefix reuse and focused retrieval at matched evidence recall. One historical 256K cold read took 283 s, while five native follow-ups took 1.09–2.92 s. Track cached tokens, TTFT, peak unified memory and stale answers. [Local cache evidence](long-context.md) · [RadixAttention](https://arxiv.org/abs/2312.07104) |
| Prototype | **Ground answers in current definitions and test results** | Extend the current 896-character lexical passages with symbol definitions, imports, call sites and revision-tagged spans. Against the same token budget, compare lexical selection, symbol expansion and an oracle that supplies the correct passages. Where evidence is missing, let the agent read another file or report uncertainty. A correct snippet followed by wrong arithmetic calls for an executable calculation. Measure evidence recall, wrong API claims, unnecessary abstentions and latency. [Current selector](../context.py) · [RepoCoder](https://aclanthology.org/2023.emnlp-main.151/) |
| Prototype | **Refresh the verified draft vocabulary** | Compare fixed 32K, fixed 49K and incremental 32K on novel code, especially identifiers introduced by the generated code. Begin with a 64-token refresh and a 256-token history from the replay above. Measure gather time, first rejection by position, native committed tokens per target step and verified tok/s. [Draft vocabulary](../verified_vocab.py) |
| Prototype | **Choose source proposals by expected time saved** | Compare the current last-match table with a request-local suffix index over file reads and committed visible output. Rank ambiguous matches by continuation frequency and file location. Shorten offers near an edited hunk. Attempt a copy when expected native time avoided exceeds lookup, verification and restart cost. Replay head/middle/tail edits, repeated helpers and paraphrases. Keep the native tool and reasoning boundaries. [CopySpec](https://aclanthology.org/2025.emnlp-main.1337/) · [SuffixDecoding](https://suffix-decoding.github.io/) · [Dynamic lookahead](https://arxiv.org/abs/2405.04304) |
| Prototype | **Keep the source verifier inside one request** | Prototype full-vocabulary argmax and a device-side first-mismatch reduction. Return accepted length and correction ID in place of Python logprob dictionaries. Commit or discard attention KV **and convolution state** at the same causal boundary. Compare token IDs, stops and streamed tool envelopes on cache hits, first-token misses and end-of-budget cases. Measure check time and whole-request time. [Current scorer](../target.py) · [vLLM's per-pass cache layout](https://vllm-project.github.io/2026/11/20/inkling2-mini.html) |
| Prototype | **Optimize the expensive SM110 kernel on the actual trace** | Profile the seven-step Markov walk, full target head, Humming expert GEMMs, alignment and convolution fallback separately at native decode and copy-verification shapes. If draft-head traffic dominates, try keeping Markov projection tiles resident across steps. If the target dominates, test SM110 convolution/residual fusion or a tiled full-head argmax. Compare launch count, DRAM bytes, numerical agreement and end-to-end time. The published persistent-head implementation evaluated H100/B200. [Weights That Stay](https://arxiv.org/abs/2611.00506) · [Thor patches](../../inkling-thor.py) |
| Prototype | **Constrain tool arguments and strict replies at the right boundary** | Light already validates automatic calls and constrains required/named arguments. Try tag-triggered constraints after native tool selection, cache compiled schemas and validate paths or enum values against the current workspace and tool results. For explicit JSON or digits-only replies, test a response grammar. Measure wrong-but-valid calls separately from parse failures, plus time to first valid call. [Current tool path](../chat.py) · [XGrammar-2](https://arxiv.org/abs/2601.04426) |
| Prototype | **Compare native verification policies and upstream kernels** | Establish a matched no-copy baseline for full probabilistic DSpark drafting versus full greedy and 32K greedy, with the same greedy target. Record acceptance at positions 1–7 and the union of experts touched per verification. A cost-aware verifier could score a prefix of the fixed block. That needs engine support. The published Inkling runtime trial rejected shorter draft lengths as a startup flag. Stage an updated backend behind the same SM110 checks. [DSpark](https://arxiv.org/abs/2607.05147) · [Same-model RTX experiment](https://huggingface.co/blog/inkling-2-mini-inference-hillclimb) |
| Research | **Train a better proposer for novel code** | Fit a small coding-specific head on teacher-verified trajectories with identifiers, diffs and tool JSON. Compare stock DSpark, the existing fitted head used only for verified proposals, and an offline distilled head on unseen repositories. Try request-local online updates only if agreement falls over long answers and their training cost is recovered. Report accepted positions by depth, weight/update cost, peak memory and checked task throughput. [EAGLE-3](https://arxiv.org/abs/2503.01840) · [Test-Time Speculation](https://arxiv.org/abs/2605.09329) |
| Research | **Improve the target when it has the evidence and still fails** | Compare one test-informed retry with a target adapter trained on successful edit/tool trajectories and truthful failure reports. Use frozen repository splits and independent tests. A sampled second patch is a separate arm that needs real target sampling support. Light's API currently accepts temperature zero only. Report first-pass success, success under a fixed total budget, unsupported claims and general-task regressions. [SWE-Gym](https://arxiv.org/abs/2412.21139) · [CodeMonkeys](https://arxiv.org/abs/2501.14723) |
| Research | **Trade memory or loop depth for speed** | Benchmark lower-precision attention KV against BF16, preserving convolution state precision, across 8K, 128K and 256K contexts. Separately evaluate the variable-loop research checkpoint on easy and hard tasks. Its nondefault loop depths require a different drafting plan because DSpark taps fixed layer visits. Measure memory, TTFT, decode tok/s, cross-file recall and task success for each variant. [KIVI](https://arxiv.org/abs/2402.02750) · [Variable-loop checkpoint support](https://vllm-project.github.io/2026/11/20/inkling2-mini.html) |
| Research | **Serve multiple coding agents** | The service holds a GPU lock, one live stream and shared mutable draft buffers. Prototype per-request shortlist, adapter and stream state before trying batching. Test 1, 2 and 4 active sessions under mixed prefill/decode lengths. Measure aggregate solved tasks/hour, single-user p95 and cross-session isolation. A faster aggregate can come with a slower editor response. [Service state](../service.py) · [Engine](../target.py) · [Prefix-aware serving](https://arxiv.org/abs/2312.07104) |

## How to decide what ships

1. **Use two controls.** Replay identical rendered IDs against native DSpark on the same Light server to isolate a decoder change. Use optimized stock in a separate session to judge the whole deployment. Pin snapshot, engine build, power mode, tool schemas, fixture, effort and output budget. Rotate A/B order and report cold, prefix-warm and kernel-warm conditions. [Fixed-ID harness](../benchmark.py) · [CLI harness](../pmai_benchmark.py)
2. **Pair speed with an independent oracle.** Cross repository boundaries between tuning and evaluation. Include novel implementations, full-file edits, applied patches, automatic tools, grounded summaries and absent-evidence questions. Report p50 and p95 latency with sample counts, timeouts and paired uncertainty across tasks. Separate visible output, reasoning and tool tokens. Attribute unsupported factual claims, wrong state, false test reports, format errors and incomplete tasks separately. Report evidence coverage alongside abstentions.
3. **Make a decision on both axes.** For decoder-only changes, require faster checked decoding and comparable completion quality on each workload, including strict outputs and protocol boundaries. Full-vocabulary target checks establish agreement with the scoring pass. BF16 and batch shape can alter greedy ties across paths, and Inkling can agree with its draft on a wrong answer. For grounding or agent changes, compare solved tasks per hour and unsupported claims at the same wall-time budget. A solution that emits fewer tokens can win that comparison.
