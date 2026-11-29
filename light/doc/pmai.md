# Using Pocket Mai with Inkling Light

Point Swift Pocket Mai’s Chat Completions provider at `http://127.0.0.1:8001/v1` and select `inkling-light`. The examples use `vllm` as the local provider ID. The `--tool-agent -` option makes the selected chat model handle tool decisions too. Every client that omits a generation field inherits Light’s startup value, including a separately configured tool agent.

## Start Light with a longer output budget

From the repository root, start one instance with `./light/run-inkling-light.sh`. Its defaults are a 262,144-token context window, up to 8,192 output tokens per model turn, checked responses, and four concurrent requests. You can specify the context and output budget explicitly.

```bash
./light/run-inkling-light.sh --context 262144 --kv-cache-gib 16 \
  --max-tokens 8192 --unchecked 0 --check-tokens all --repair-passes 0
```

Then run an ordinary tools-enabled prompt.

```bash
pmai -a main --model vllm::inkling-light --tool-agent - --progress 'sumarize the readme'
```

### Save the same setup inside Pocket Mai

The `--tool-agent` flag selects which model decides which tools to call. With `-`, the current chat model chooses tools and writes the final answer. Pocket Mai executes those calls under the chat’s existing permissions. In the Swift REPL, `/model` manages that assignment. `/set tool.calling` controls the tool-call format.

```text
/model -chat vllm::inkling-light
/model -tool -
/model
```

The first command selects Light for chat. The second saves inheritance for tool decisions. If Light is already your chat model, only the second command is needed. The last command displays the saved selections. Look for `Chat: vllm::inkling-light` and `tool: current agent`. These slash commands persist in the active Pocket Mai configuration.

Tool definitions travel in the normal request body. The client needs no custom headers or Light-specific fields. Inspect the running defaults with the following command. A missing `generation_defaults` field identifies an older server process.

```bash
curl -fsS http://127.0.0.1:8001/health | jq '{context, generation_defaults}'
```

| Desired text behavior | Startup flags to use with `--max-tokens 8192` |
| --- | --- |
| Stream draft text immediately | `--batch-sessions 0 --unchecked 511 --check-tokens 0 --repair-passes 0` |
| Apply one repair sweep before returning text | `--unchecked 511 --check-tokens 0 --repair-passes 1 --repair-gap 2.0` |
| Require full Inkling’s greedy answer (default) | `--check-tokens all --repair-passes 0` |
| Check only proposals at most 64 tokens long | `--batch-sessions 0 --check-tokens 64 --repair-passes 0` |
| Generate every token with full Inkling | `--unchecked 0` |

`--unchecked 511` controls how often the teacher revisits the separately fitted draft. Generation can continue across many such intervals. `--seed-tokens` controls how many initial tokens the teacher writes (default 1). The 512 in the original benchmark was a chosen output length. A small test window of 8,192 tokens or less defaults to at most 128 output tokens. In the health response, `check_tokens: null` means require a teacher-greedy response. Ordinary chat with the default profile keeps only native proposals and source-copy positions verified by full Inkling.

The context window is shared by instructions, tool schemas, history, framing and the output reservation. A client may override the server’s output default with `max_tokens` or `max_completion_tokens` on chat requests. By default, Light stops at the end of the first native tool-call block, validates the arguments and returns `finish_reason: "tool_calls"`. Pocket Mai executes that call and supplies its result before another decision. Set the standard field `parallel_tool_calls: true` or launch with `--parallel-tool-calls` to allow several calls in one turn. Named and required choices use the single-call constrained path. [Thor benchmark results](../experiments/doc/results.md)

### When a tool turn or compaction hits its limit

Older Light builds could return `The client requested a single tool call` when the model proposed two calls, or `Tool call reached the output limit before the end of the model turn` when a reply filled the output budget. Both could trigger identical provider retries. The serial decoder now ends generation at the first complete call. At an output cutoff, Light checks the original tool JSON before releasing any call. An incomplete batch yields a normal `finish_reason: "length"` response with token usage and zero callable functions. If this persists, ask for a smaller edit per tool call or raise the client's per-turn output cap. The Light log includes `max_tokens`, `completion_tokens`, `reasoning_tokens` and `finish_reason` for distinguishing an output cutoff from a large input.

In the reported chat, the Swift client retried a tool decision twice with the same input. The request inherited Light's serial default. Replaying the stored messages and eight tool schemas on the repaired endpoint returned HTTP 200 with one `run_shell` call. The replay omitted some runtime-injected instructions. A separate live test returned one lookup, accepted its result and then returned the second lookup on the following turn.

After the serial-call fix, Swift `pmai` 1.16.3 listed the directory, read the README and produced a grounded summary in **11.38 s**. Light counted 711 completion tokens across three requests, or **62.5 tok/s** over the whole CLI task. This was one verification run. The warm benchmark series below used repeated runs. [Recorded task and tool results](../experiments/results/pmai-serial-recovery.json)

With a dedicated `/model -tool` assignment, the Swift selector keeps the latest two tool-call batches intact. Older eligible file reads become references that identify how to read them again. User instructions, pinned evidence, errors and call/result associations survive. The primary uses its configured context strategy and the saved transcript keeps the original evidence. In a six-file CLI fixture, the selector's last request fell from **12,995 to 5,759 prompt tokens** with the same reasoning setting and tools. Real Swift file tools performed the reads, a local test provider supplied a repeatable sequence of decisions, and the live Light endpoint counted both rendered requests. The primary received all six file bodies.

Compaction has its own output limit. When a long transcript produces a partial summary, Swift can split the source and consolidate complete summaries within the configured cap. A failed part leaves the original history available. With a 32,768-token declared window, the installed Swift CLI used four summaries and one consolidation for a synthetic 247 kB transcript on Light. The consolidated summary contained all three designated decision identifiers and the saved chat retained every original message. Inside `pmai`, `/model` shows the active compact and tool assignments, and `/set ctx.strategy` shows the primary’s history policy. After a binary upgrade, exit the CLI and run `pmai --resume` from the same directory to continue the saved chat. [Live test results](../experiments/results/pmai-serial-recovery.json)

## Where these settings live in config.json

The Linux setup used for these tests keeps agent profiles in `~/.config/pmai/config.json` and project settings in `.pmai/settings.json`. To inspect the model and overrides for the main agent and a separate tool agent named `task-tool`, run

```bash
jq '.agents[] | select(.id == "main" or .id == "task-tool") |
    {id, provider, model, additional: .options.additional}' ~/.config/pmai/config.json
```

Omit Light-specific fields to inherit the server defaults. To override a profile in Pocket Mai, put the fields inside the agent’s `options.additional`. For example, this is the **value of `additional`** for a checked override with room for 16,384 output tokens.

```json
{"max_tokens": 16384, "check_tokens": null, "repair_passes": 0}
```

On a server launched with `--batch-sessions 0`, set `"unchecked": 511`, `"check_tokens": 0`, and `"repair_passes": 0` for unchecked text. For one repair set `"repair_passes": 1` and `"repair_gap": 2.0`. Keep sibling options such as `reasoningEffort` and `includeStreamUsage`. Starting a fresh chat picks up the edit. Remove the override keys to inherit the server profile again.

This installation maps the tool-decision role to `task-tool`. A captured tools-enabled `pmai -a main` run used that agent’s generation options. Set the override on both `main` and `task-tool` when you want it on both paths. Setting it at server startup covers them both automatically. To pin a particular configuration file, use `pmai --config PATH -a main`. The `--print-config` command prints an example configuration.

## Client changes supported by the coding trials

The current executable on PATH is built from `969efcb8`. It passed direct CLI checks for the proxy menu, read-only function lookup, permanent versus transient errors and pinned instructions on resume. The table below describes what motivated those fixes on earlier builds. [Updated executable and tests](../experiments/doc/experiment-pmai-client-upgrade.md)

The original benchmark CLI reported 1.16.4 at checkout `e34c50d7`. It already includes commit `a4cbe8d1` for compact tool discovery schemas and per-request usage reporting. Fix the advertised tool menu first. The newer local Swift build ends repeated automatic summary attempts when the original request fits, replaces unchanged repeat reads with references and gives the model edit receipts with command outcomes. Both binaries report 1.16.4. Their hashes differ. Real CLI replays verified all three features in the newer build and reproduced the tool-menu and fixed-budget retry bugs there. On the clone-depth regression the newer client skipped one post-patch read and completed the same passing diff in 11.24 s versus 13.65–14.26 s for the installed controls. The kernel benchmarks used the installed binary. [Model-driven edit comparison](../experiments/doc/experiment-pmai-live-edit-receipts.md) [Build comparison and reproducible results](../experiments/doc/experiment-pmai-client-revisions.md)

| Area | Evidence | Client action |
| --- | --- | --- |
| Tool advertisement and dispatch | With the proxy disabled, the provider received `list_tools` and `call_tool`, but the client rejected both. Eleven of 25 tool errors across 1,047 actual calls matched this failure. Both enabled configurations eliminated the two disabled-wrapper errors seen in each off control. All four configurations fixed the same two of four repository bugs. | Fix the menu and dispatcher to use the same effective tool policy. Test advertised discovery and wrapped calls in both modes, including an unconfigured tool. Existing users who need discovery can enable the proxy and explicitly expose their working tools. [Dispatcher replay and live discovery](../experiments/doc/experiment-pmai-tool-proxy.md) |
| Identical retries after a fixed-budget rejection | Two live questions failed after a follow-up read exceeded the supplied focus budget. A real CLI replay sent the identical rejected payload three times in 10.16 s. A temporary 503 recovered on a retry. | Surface a deterministic focus-limit error immediately and preserve transient retries. A recovery can change the request when the caller allows a higher budget. [Live evidence and four client replays](../experiments/doc/experiment-pmai-provider-retries.md) |
| Repeated reads and searches | Across 788 successful reads with complete arguments and result hashes, 31 repeated the same tool, arguments and result before any possible intervening write. They occurred in 23 failed attempts, including 24 repeat calls on acr checkout reuse. Pocket Mai already limits identical calls. | The newer build returns the earlier result’s call ID and remaining tool allowance on an unchanged repeat. A file edit, a new search scope, or removal of the earlier result from the acting context needs fresh evidence. Measure saved calls and correct patches. [All 31 calls](../experiments/results/pmai-repeat-reads.json) · [Search traces](../experiments/doc/experiment-checkout-make-trace.md) · [Tool menu on each turn](../experiments/doc/experiment-agent-budgets.md#tool-availability-after-five-reads) |
| Patch and test reporting | Across eight saved sdb/acr records, a line-formatted diff with the file tool exposed yielded 8/8 correct reports in 26.19 s. The ordinary controls achieved 6/8 and 5/8 in 33.67 and 30.22 s. All settings had zero wrong assertions. The original diff reached the provider in full. | The newer Swift build now supplies a compact receipt with changed paths, diff lines and observed command exits. Preserve an explicit unknown for unrun checks. The measured gain was fewer omitted facts on these eight records. [Packet captures and forty status questions](../experiments/doc/experiment-status-evidence.md) |
| Explicit end of a complete file | Both clients already signal a partial read. On the complete 3,460-byte file, ordinary agents repeatedly supplied the right code block but falsely claimed it was truncated. A short EOF marker removed these claims in 2/2 runs and produced a usable passing acr script on its first response. | Pilot the short marker on confirmed complete plain-text reads from offset zero. [Live and scripted results](../experiments/doc/experiment-pmai-read-eof.md) |
| Function lookup | Four failed `files_get_function` calls supplied a byte offset as the declaration line. The real CLI reproduced all four errors and returned the exact pinned bytes on all four retries with just path and name. | Recover unique names in the read tool and return the actual declaration line. Use the existing disambiguation for duplicate names. Measure whether this also improves the final answer. [Four replayed lookups](../experiments/doc/experiment-function-reads.md#recovering-a-read-when-a-byte-offset-is-supplied-as-a-line) |
| Retrying a failed edit | The outer benchmark skipped one retry after a blank answer and an unchanged tree. Each arm solved 1/3 edits. The two ordinary controls spent 134.35 and 67.49 seconds on that particular retry. A broader retrospective rule that stopped after every untouched first attempt would have lost three reviewed fixes in the prespecified cohort. | Keep the narrow rule optional for an automated runner that can inspect the diff and run the regression. This concerns the decision to launch another repair after a failed task. Pocket Mai's own tool-turn recovery is a separate mechanism. [Live comparison](../experiments/doc/experiment-empty-repair.md#live-pocket-mai-retry-comparison) |

Both wider tool-loop configurations fixed 1/2 acr bugs, as did both ordinary controls. Neither used the sixth available call. In the broader cohort, 88/177 attempts spent the entire allowance on reads without changing the tree. A reserve-one-edit-call reminder shortened the verified acr clone fix to 8.82 s from 11.93–14.19 s in two controls. Every arm still solved only one of the two acr bugs. [Live tool limits](../experiments/doc/experiment-pmai-tool-limits.md) · [Last-call experiment](../experiments/doc/experiment-last-tool-call.md)

**Long sessions showed a cost worth fixing.** In one real resumed sdb chat, exact history and adaptive both gave all four correct fields. Adaptive took 43.18 s versus 13.10 s after four summary calls exhausted their 768-token allowance. It then reused the original history. Across nine automatic summary operations for that chat, all four failures and none of the five successful reductions had two consecutive cutoffs. The four failures spent another 89.51 handler seconds after that point. The newer Swift build ends an automatic reduction there when the projected request fits its client budget. The measured time is a retrospective estimate of avoidable summary work. [Live request records](../experiments/doc/experiment-pmai-session-context.md#when-to-give-up-on-an-automatic-summary)

**Report an empty final answer explicitly.** In the nine matched engine runs, 17 of 80 zero-exit edit attempts printed no answer. Seven ended at the output limit and ten ended on tool calls, four of which changed the diff. All seventeen failed independent review. Expose the last provider stop, the client loop outcome and known tool effects so an automated caller can grade or recover the actual work. On the separate two-revision sdb snapshot task, raising the answer budget from 384 to 768 changed 0/4 to 4/4 and nearly halved total CLI time. [Edit outcomes](../experiments/doc/experiment-pmai-empty-exit.md) · [Answer budgets](../experiments/doc/experiment-snapshot-answer-budget.md)

Foreground edit requests also reached repeated output limits. In 195 matched historical edit attempts, 29 hit two consecutive 2,048-token cutoffs. All 29 ultimately failed their project regression. Work after the second cutoff took 801.90 handler seconds. One agent did apply a patch after the trigger, and none of 45 independent formatter and renderer attempts triggered. This supports a dedicated foreground recovery trial on long repairs. Its latency and effect on correct edits still need measurement. [Per-attempt outcomes](../experiments/doc/experiment-agent-budgets.md#consecutive-output-limits-during-a-foreground-edit)

Pocket Mai already defaults to adaptive context and offers smart retention, tool-result reduction and durable compaction. The installed CLI passed its scripted smart-context and 32K chunked-compaction tests, including resuming retained history. A separate interactive clear-and-continue test timed out twice waiting for confirmation. All three clear commands passed when the test waited 250 ms before typing each input. [CLI checks, installed binary and source revision](../experiments/results/pmai-context-cli-checks.json)

The two-repository test completed 14 real resumed chats. All four exact-history controls answered correctly in 3.39–13.34 s. Stock adaptive took 50.13 s on sdb and 58.55 s on acr and answered both correctly after fallback. The literal-field summary passed sdb and failed acr. The short brief failed both and produced an unsupported `"sign_off":"approved"` on acr. All six failed reductions and none of the seven applied reductions encountered two consecutive length cutoffs. Continuing after the trigger consumed 28 model calls, 16,720 output tokens and 243.08 handler seconds. After fallback, all six runs reproduced the complete acting-model prompt and output token sequences of their closing exact-history control. The largest request including output space used 15,846 of 262,144 server tokens. The newer client’s two-cutoff fallback worked in prescribed replays. On eight live 13,312-token sessions summaries all completed within their limit, so the fallback never fired and every final answer missed the contract. This motivates preserving user-specified fields and literals independently of summary text. [Strict task grades and operation counts](../experiments/doc/experiment-pmai-session-context.md#transfer-comparison-on-two-real-resumed-conversations)

On two real coding questions, retaining complete function results in Light reduced some contradicted values, but all three runs still scored 0/2 on the exact task and the retention run took longer. This finding concerns Light's input selection. The planned snapshot experiment compares layouts in fresh conversations and answers a different question. [Function retention outcomes](../experiments/doc/experiment-function-reads.md#matched-results-on-stock-seven) · [Snapshot design](../experiments/doc/experiment-snapshot-reuse.md)

One live stock adaptive summary dropped the early sign-off value from the next model request. The agent substituted `"sign-off":"unverified"` and returned only two required fields under their requested names. A shorter brief retained all four values but introduced two extra keys. On native seven, asking the summarizer to keep literal field names yielded an exact answer in 40.80 s, versus 58.12 and 78.16 s for stock controls. Pinning the original message preserved its sign-off but another field was renamed, so the 14.87 s pinned reply failed strict grading. Use the existing pin for an explicit durable instruction. On the acr transfer, neither brief produced a strictly correct answer. The original-history controls passed on both repositories. [Live and scripted session comparisons](../experiments/doc/experiment-pmai-session-context.md)

## Keeping instructions across long coding sessions

For the two tested histories, the existing interactive settings `/set ctx.window 16384` and `/set ctx.strategy adaptive` avoided compaction. The server had room for both the actual prompt and the 768-token response allowance. If a project constraint must survive automatic compaction, pin its original user turn with `/msg pin MESSAGE_ID`. In two resumed repository replays, the newer Swift client then sent both the pinned instruction and a fresh read of the changed source to the final model request. A later reduction dropped the instruction on sdb when it was unpinned. With stock adaptive context and a 16,384-token client window the two resumed agents answered correctly in 4.49 and 5.85 seconds without compaction. At 13,312 all eight agents missed the strict contract after a successful summary, including both pinned trials. Across five distinct full-history requests the client underestimated actual input by 1,116–2,048 tokens. Testing a provider-calibrated estimate and an explicit output reserve would address fit decisions near a real limit. On six further direct-reader trials, adding a tool grammar still yielded zero strict passes. The tested live client and the newer local build both identify as 1.16.4. [Client revisions and hashes](../experiments/doc/experiment-pmai-client-revisions.md) · [Live resumed chats](../experiments/doc/experiment-pmai-session-context.md) · [Token estimate and output reserve](../experiments/doc/experiment-pmai-context-window.md#client-estimate-versus-actual-model-input) · [Direct-reader grammar](../experiments/doc/experiment-resumed-tool-menu.md#tuning-the-direct-reader-with-lights-native-tool-grammar)

## How much context Pocket Mai spends on tools

I ran fresh `pmai` chats with **“What is 2+2? Reply with the digit only.”** on this Thor. The user message and reply framing alone took 30 tokens. With tools enabled, the messages and framing consumed 623 tokens before adding any tool schemas. The remaining cost depends on which definitions Pocket Mai includes on every request.

| Pocket Mai configuration | Schemas sent | Tokens added by tool definitions | Total input tokens |
| --- | ---: | ---: | ---: |
| Tool proxy off | 34 | 9,222 | 9,845 |
| Earlier 1.16.2 build, six direct tools plus discovery and dispatch | 8 | 4,659 | 5,282 |
| Read and grep direct, other enabled tools proxied | 4 | 2,414 | 3,037 |
| Only read direct, other enabled tools proxied | 3 | 1,921 | 2,544 |
| All enabled tools behind discovery and dispatch | 2 | 890 | 1,513 |
| `--no-tools` comparison | 0 | 0 | 172 |

I counted each captured request with Light’s Inkling chat renderer, then rendered its same messages again with the schemas removed. Light’s live `usage.prompt_tokens` confirmed the 5,282, 3,037, 1,513 and 172 totals. Disabling tools also changes Pocket Mai’s system instructions. Fresh projects, installed tools and longer histories can produce other totals.

For code navigation, start with read and grep direct. In `~/.config/pmai/config.json`, add the following **two fields to the `main` agent object**, next to `toolNames` and `toolGroupNames`. Keep the existing tool allowlist and approvals.

```json
{
  "useToolProxy": true,
  "proxyExposedTools": ["files_read", "files_grep"]
}
```

This saved 2,245 input tokens per initial request (43%). `"proxyExposedTools": []` saved 3,769 (71%). Pocket Mai sends `list_tools` for discovery and `call_tool` for dispatch. Discovery can add a model round trip. For editing-heavy sessions, add `files_patch` to the direct list to avoid wrapping frequent patches inside another JSON call. To restore Pocket Mai’s built-in direct set, remove `proxyExposedTools` and keep `useToolProxy` enabled.

You can also change a single tool’s exposure in an interactive Pocket Mai session. For example, `/tools proxy run_shell` moves the shell behind discovery, `/tools direct files_read` keeps read directly available and `/tools inherit run_shell` restores its inherited exposure. `/tools show run_shell` shows the effective setting. An explicit per-tool policy wins over its group or default exposure.

## The smaller Swift proxy

The earlier 1.16.2 build put names and description excerpts for up to 40 tools inside the description of `list_tools`. Swift Pocket Mai commit `a4cbe8d1` uses a fixed discovery description for catalogs larger than six. For smaller catalogs it includes just the tool names. Full matches and their parameters are available when the model calls `list_tools`. The tool-policy CLI smoke test exercised discovery, hidden tools, approvals and actual dispatch.

| Same prompt, same project | Earlier Swift CLI | Compact Swift CLI |
| --- | ---: | ---: |
| Six direct tools plus proxy | 5,282 | 4,742 |
| Read and grep plus proxy | 3,037 | 2,429 |
| Pure proxy | 1,513 | 879 |

The pure proxy’s two schemas fell from 890 to **256 tokens**. The other **623 tokens** are messages and chat framing. To use the local server with your existing tool settings, run

```bash
pmai -a main --model vllm::inkling-light --tool-agent - --progress
```

## Earlier eager-teacher measurements

I ran the Swift CLI through a local timing proxy to the checked 256K server. The file fixture contained `apricot`. Each successful run had to send the correct `files_read` arguments, execute the read, and print that word. The file-read comparison used a narrowed tool catalog. Named runs preselected `files_read`, and automatic runs let Light pick it. The clock test preselected a tool whose only legal arguments were `{}`. [Measurements and per-turn results](../experiments/results/pmai-tools.json)

| Best observed checked result | Time to completed call | Argument tokens/s | CLI start to correct printed answer |
| --- | ---: | ---: | ---: |
| Automatic file read | 1.20 s for 12 tokens | 10.0 | 1.54 s |
| Named file read | 0.823 s for 12 tokens | 14.6 | 1.15 s |
| Named clock with fixed `{}` | 0.0054 s for 1 token | 185 nominal | 1.76 s |

The clock’s argument object has one possible value, so Light can return it without model sampling. For an open file path, the teacher must generate valid JSON. Repeated automatic file-read workflows took 1.54–11.63 s in one series. These are observed timings on this host. A broader automatic tool catalog also produced prose in place of a requested file read in an earlier unchecked test.

For a coding check I asked for a Python interval-merging function with three runnable assertions, with read and grep directly available. Checked Pocket Mai made two requests with **2,472 and 2,465 input tokens**. They took **2.99 s and 2.17 s**. The CLI printed an 18-token promise to verify the code and exited after **5.31 s**, or **3.4 final-answer tokens/s**. It supplied neither the function nor the tests. Completing a real coding task remains a quality and routing issue as well as a throughput issue.

On a separate fixed-length control with **3,013 input tokens**, the checked Light server returned **128 tokens in 8.21 s (15.6 tok/s)** on the repeat. The optional numeric draft-verification path took **10.10 s (12.7 tok/s)** and preserved two proposed tokens before regenerating. This comparison exposed a mismatch in the old numeric checker. The current numeric checker regenerates with the teacher from the original prompt and reports the length of the matching draft prefix. Use the default `--check-tokens all` for ordinary stateless teacher-greedy output.

Normal optimized vLLM measured **54.3 tok/s** on the historical warm 512-token benchmark. Its verified speculative decoder can accept several proposals per teacher step. The original Light profile used an eager teacher for checked text and performed a separate routing pass for tools. Pocket Mai can also make a separate tool-decision request before producing the answer displayed in the terminal. The historical **2,024 tok/s** measured unchecked emitted tokens. In a tools-enabled unchecked coding turn, Light emitted 8,192 tokens at about 855 tok/s on one model request, but the one-turn Pocket Mai run produced no visible final answer. The README experiment below measures how much of this gap native speculative decoding closes. [Benchmark conditions](../experiments/doc/results.md)


## Comparing Pocket Mai stats to server logs

Use `/stats show vllm:inkling-light` in the patched Swift CLI. **Last completion ID**, **Last request tokens** and **Last request wall speed** describe one provider call. Light writes the same completion ID and token counts to its container log. For a streamed request, enable `includeStreamUsage` so Pocket Mai gets the server's final counts. Light includes `prompt_tokens_details.cached_tokens` when the answer forward provides the count.

```bash
docker logs --since 5m inkling-light 2>&1 | rg 'Light chatcmpl-'
```

Light's `handler_s` runs from handler entry through producing the answer. `route_s` is the model's tool-selection time and `answer_s` includes text or argument generation. Client wall time also includes transport and any wait before the handler runs. In Pocket Mai, **Last output speed** uses the first to last content chunks when pacing is observable. For a single buffered response it falls back to request wall time. A message footer can combine several calls. The rankings in `/stats` combine historical requests for that provider and model.

One matched native call was `chatcmpl-4bb7a0ab83774666863ca2fbe4a375ba`. Both sides counted 5,034 input tokens, 599 output and 4,992 cached. Swift measured 7.954 s from request start to completion (75.31 tok/s). The Light handler measured 7.938 s (75.46 tok/s). Swift measured 7.703 s from first content to last content, giving 77.76 tok/s with the same output numerator. Its separate `receivedTextTokens` field is a client estimate. The usage field `outputTokens` is the provider count. The optional `--log-container inkling-light` benchmark flag compares the exact counts by completion ID and saves both clocks. [Matched request records](../experiments/results/pmai-readme-local16k-native.json)

Stock vLLM's **Avg generation throughput** aggregates engine activity across its reporting interval. On the first stock README run here, the final request produced 603 tokens in 8.97 seconds (67.2 tok/s). The whole three-request Swift CLI run produced 688 tokens in 22.42 seconds (30.7 tok/s). A stock engine log interval during these runs showed 55.3 tok/s. Each rate uses a different time span.

Use `--home` as well as `--state` to isolate benchmark accounting. Early exploratory sessions on this host used temporary chat state but shared the regular model-usage ledger. The README benchmark gives each run a private Pocket Mai home and chat state. [README benchmark client](../experiments/pmai_benchmark.py)

Swift’s proxy and per-request usage patch is commit `a4cbe8d1` in the Swift Pocket Mai repository on this host. The focused CLI proxy and request-accounting checks passed. The complete MaiCore run passed 517 of 518 tests. The managed-skill metadata test also failed on its own with `.outsideRoot`. The production Light integration checks passed for streaming, tool routing, context budgeting, concurrent request isolation and conversation replay.

## Reproduce the checked README task

The benchmark submits exactly `sumarize the readme` to Swift Pocket Mai. Both servers get the same source README, three read-only file tools, low reasoning effort, a 1,024-token limit per turn and automatic tool choice. Each repetition starts the CLI with a new private home and chat history. Within each server session the GPU prefix cache can warm across runs. Scoring requires a successful file read and a final answer about the contents. The script records the actual calls, answer, usage and elapsed time after every run.

```bash
python3 light/experiments/pmai_benchmark.py /tmp/light-readme.json
```

To compare stock, stop Light, start the stock Inkling launcher alone, then use its port and model ID.

```bash
python3 light/experiments/pmai_benchmark.py /tmp/stock-readme.json --url http://127.0.0.1:8000/v1 --model inkling-mini
```

For closely matched runs use the same directory with a copy of the repository README and pass `--workspace /path/to/fixture` to both commands. The absolute working directory is part of Pocket Mai's instructions and can change the generated answer. The CLI task rate divides the output of **all** model turns, including tool arguments and reasoning, by the time from process start to exit. The final request rate divides just that request's provider-reported completion tokens by its client wall time. Time to the correct printed answer includes file execution and remains comparable when two answers have different lengths.

## Standard README results on this Thor

Every accepted run used Swift Pocket Mai, executed a directory listing and a README read, and returned a summary containing the main source facts. These are the fastest warm completed runs in each series. The first run after launch is excluded. The stock launcher used its original 127,536-token window and Light used 262,144. Both used the same fixture, read tools, effort, output budget and client build. Compiled-kernel caches were warm for the final Light measurements. Completed-task times include all model calls, file access and the CLI.

| Server and tool framing | Best complete task | Provider output across task | Output / CLI wall | Output / final request wall |
| --- | ---: | ---: | ---: | ---: |
| Stock custom-kernel Inkling, default automatic tools | 9.04 s | 688 | 76.1 tok/s | 77.2 tok/s |
| Stock, explicitly serial tools | 9.86 s | 776 | 78.7 tok/s | 80.3 tok/s |
| Light native tool protocol, full probabilistic draft, serial tools | 8.47 s | 599 | 70.7 tok/s | 71.3 tok/s |
| Light native tool protocol, full greedy draft, serial tools | 8.51 s | 599 | 70.4 tok/s | 71.1 tok/s |
| Light with 16K local draft rows, serial tools | 8.08 s | 599 | 74.2 tok/s | 74.1 tok/s |
| Light with 32K local draft rows and small-route alignment, parallel tools allowed | 9.09 s | 684 | 75.3 tok/s | 75.4 tok/s |
| Light native sampler, 32K local draft rows, small-route alignment, serial tools | 7.98 s | 599 | 75.1 tok/s | 75.4 tok/s |
| Light checked source copying, 128-token proposal cap | 8.02 s | 599 | 74.7 tok/s | 74.8 tok/s |
| **Running Light defaults, 512-token proposal cap** | **9.08 s** | **693** | **76.4 tok/s** | **76.8 tok/s** |

On the running defaults Light and stock finished within 0.04 s of each other. An earlier Light launch generated 599 tokens for the entire task and finished 11.3% sooner than stock. Neither launch made a source-copy attempt in the summary. The variation in answer length across launches matters more here than the proposal cap. Three fixed 512-token workloads using identical saved prompt IDs measured **51.5 verified tok/s for Light** and **54.3 for stock**, including client wall time. The old constrained router scored 0/3 because it promised to inspect the repo and then stopped. The 128-cap summary passed the read and grounding checks and still incorrectly implied every listed model had a published Thor speed. [Stock repeat](../experiments/results/pmai-readme-stock-repeat.json) · [Stock serial](../experiments/results/pmai-readme-stock-serial.json) · [Light native](../experiments/results/pmai-readme-final.json) · [128 cap](../experiments/results/pmai-readme-production.json) · [Running defaults](../experiments/results/pmai-readme-span512.json) · [Fixed-length Light control](../experiments/results/checked-512.json) · [Failed router](../experiments/results/pmai-readme-dspark.json)

## Checked edits through Swift file tools

Pocket Mai read `workers.toml`, changed one setting in its printed answer and preserved the 23 relay sections. Both servers passed all three attempts, including the check that the file on disk stayed unchanged. Each CLI run started with a fresh conversation. The two warm runs on the running default took 2.74 and 2.54 s. The two stock runs took 5.07 and 4.56 s. The table shows the fastest warm result for each server.

| Server | CLI wall | All provider output / CLI wall | Final request output / request wall |
| --- | ---: | ---: | ---: |
| Stock custom-kernel Inkling, default tools | 4.56 s | 512 tokens, 112.3 tok/s | 469 tokens, 117.8 tok/s |
| Stock custom-kernel Inkling, explicitly serial tools | 4.54 s | 512 tokens, 112.8 tok/s | 469 tokens, 119.4 tok/s |
| Light, 128-token source proposal cap | 2.56 s | 545 tokens, 212.8 tok/s | 502 tokens, 265.0 tok/s |
| Light, running defaults | 2.54 s | 545 tokens, 214.2 tok/s | 502 tokens, 262.9 tok/s |

The full teacher accepted 399 of 400 source proposals in the final turn of the 128-cap run. The running defaults completed the edit **1.79× as fast** as stock in the best warm runs. The visible files were identical apart from the requested setting. Provider output also includes reasoning and framing, which accounts for different counts on identical file contents. [Stock](../experiments/results/pmai-edit-stock.json) · [Stock serial](../experiments/results/pmai-edit-stock-serial.json) · [Light at 128](../experiments/results/pmai-edit-production.json) · [Running defaults](../experiments/results/pmai-edit-span512.json)

### Output beyond 512 tokens

The longer fixture contains 84 relay sections. Asking for a single 32 KiB `files_read` produced a valid call and an exact printed file in **3/3** attempts on the running server. The fastest complete CLI run returned **1,860 provider tokens in 6.84 s (272.0 tok/s)**. Its final answer turn returned 1,808 tokens in 6.19 s, including 194 reasoning tokens. Native DSpark on the same server needed **16.66 s (111.7 tok/s)** end to end. In those warm runs both modes produced the same visible answer hash, the same completion counts, and used exactly one file tool. [Checked source-copy run](../experiments/results/pmai-edit-single-read.json) · [Native comparison](../experiments/results/pmai-edit-single-read-native.json)

The middle-edit variant changes `workers` only in `relay.node_42`. It exercises a disagreement inside a proposed copy. Checked Light completed both attempts exactly, with a best CLI wall time of **8.71 s** versus **17.03 s** for native DSpark. Across the trials the agent chose different tools at times. With no instruction about the read size, a separate 84-section top-edit series at the 128-token cap reached **475.3 tok/s** on a correct 1,660-token final request and **265.1 tok/s** across four model turns. During a later launch some runs added prose outside the code fence. These fail the strict oracle even when the file inside the fence is correct. [Middle edit](../experiments/results/pmai-edit-middle-auto.json) · [Middle edit native](../experiments/results/pmai-edit-middle-native.json) · [128-cap long edit](../experiments/results/pmai-edit-long-production.json) · [Later cap sweep](../experiments/results/pmai-edit-long-span512.json)

```bash
python3 light/experiments/pmai_benchmark.py /tmp/pmai-edit.json --task edit-config --edit-sections 84 --max-tokens 4096 --single-read --log-container inkling-light
python3 light/experiments/pmai_benchmark.py /tmp/pmai-middle.json --task edit-middle --edit-sections 84 --max-tokens 4096 --log-container inkling-light
```

## Why the tool role matters with the full Swift configuration

The broader configuration on this host listed 53 tool names on the main agent and used the proxy. Tests used a private copy of that configuration with all model roles pointing at the local server. A terminal harness immediately approved a workspace directory listing and reading `README.md`. Both profiles made exactly those calls and gave a summary grounded in the returned file.

| Tool-decision role | Model requests | Provider output across the task | CLI wall | All output / CLI wall | Final request alone |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inherit main with `--tool-agent -` | 3 | 1,323 | 18.45 s | 71.7 tok/s | 1,219 in 15.00 s, 81.3 tok/s |
| Separate with `--tool-agent vllm::inkling-light` | 4 | 2,761 | 35.05 s | 78.8 tok/s | 1,359 in 16.18 s, 84.0 tok/s |
| Inherit main, 128-token source proposal cap | 3 | 1,394 | 20.41 s | 68.3 tok/s | 1,284 in 15.58 s, 82.4 tok/s |
| **Inherit main, running defaults** | **3** | **1,375** | **17.98 s** | **76.5 tok/s** | **1,265 in 14.91 s, 84.9 tok/s** |

A separate tool agent can produce prose after file reading, then hand control to the main agent to generate the user-facing answer again. Inheriting the main agent removed one full generation. To save that behavior in a config with a normal local main agent, set its `provider` to `vllm`, its `model` to `inkling-light` and remove the optional `tool` entry from the top-level `taskAgents` object. Keep other role assignments as desired. The experiments left the saved config intact. [Inherited role](../experiments/results/pmai-readme-configured-inherit.json) · [Separate role](../experiments/results/pmai-readme-configured-separate.json)

An earlier noninteractive full-catalog run with approval mode `ask` denied every proposed tool because it had no terminal. It produced a fallback explanation without reading the file. A manual approval run succeeded and its wall time included the operator’s delay. The isolated read-only benchmark and the automated terminal comparison avoid charging different approval delays to the model. [128 cap](../experiments/results/pmai-readme-configured-production.json) · [Running defaults with the full catalog](../experiments/results/pmai-readme-configured-span512.json) · [Denied control](../experiments/results/pmai-readme-configured.json) · [Interactive control](../experiments/results/pmai-readme-configured-interactive.json)
