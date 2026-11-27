# Using Pocket Mai with Inkling Light

Point Swift Pocket Mai’s Chat Completions provider at `http://127.0.0.1:8001/v1` and select `inkling-light`. The examples use `vllm` as the local provider ID. The `--tool-agent -` option makes the selected chat model handle tool decisions too. Every client that omits a generation field inherits Light’s startup value, including a separately configured tool agent.

## Start Light with a longer output budget

From the repository root, start one instance with `./light/run-inkling-light.sh`. Its defaults are a 262,144-token context window, up to 8,192 output tokens per model turn, and checked responses. The equivalent explicit command is

```bash
./light/run-inkling-light.sh --context 262144 --kv-cache-gib 16 \
  --max-tokens 8192 --unchecked 511 --check-tokens all --repair-passes 0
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
| Stream draft text immediately | `--unchecked 511 --check-tokens 0 --repair-passes 0` |
| Apply one repair sweep before returning text | `--unchecked 511 --check-tokens 0 --repair-passes 1 --repair-gap 2.0` |
| Require full Inkling’s greedy answer (default) | `--check-tokens all --repair-passes 0` |
| Check only proposals at most 64 tokens long | `--check-tokens 64 --repair-passes 0` |
| Generate every token with full Inkling | `--unchecked 0` |

`--unchecked 511` controls how often the teacher revisits the separately fitted draft. Generation can continue across many such intervals. `--seed-tokens` controls how many initial tokens the teacher writes (default 1). The 512 in the original benchmark was a chosen output length. A small test window of 8,192 tokens or less defaults to at most 128 output tokens. In the health response, `check_tokens: null` means require a teacher-greedy response. Ordinary chat with the default profile keeps only native proposals and source-copy positions verified by full Inkling.

The context window is shared by instructions, tool schemas, history, framing and the output reservation. A client may override the server’s output default with `max_tokens` or `max_completion_tokens` on chat requests. In default serial mode, Light stops at the end of the first native tool-call block, validates the arguments and returns `finish_reason: "tool_calls"`. Pocket Mai executes that call and supplies its result before another decision. Set the standard field `parallel_tool_calls: true` or launch with `--parallel-tool-calls` to allow several calls in one turn. Named and required choices use the single-call constrained path. [Thor benchmark results](results.md)

### When a tool turn or compaction hits its limit

Older Light builds could return `The client requested a single tool call` when the model proposed two calls, or `Tool call reached the output limit before the end of the model turn` when a reply filled the output budget. Both could trigger identical provider retries. The serial decoder now ends generation at the first complete call. At an output cutoff, Light checks the original tool JSON before releasing any call. An incomplete batch yields a normal `finish_reason: "length"` response with token usage and zero callable functions. If this persists, ask for a smaller edit per tool call or raise the client's per-turn output cap. The Light log includes `max_tokens`, `completion_tokens`, `reasoning_tokens` and `finish_reason` for distinguishing an output cutoff from a large input.

In the reported chat, the Swift client retried a tool decision twice with the same input. The request inherited Light's serial default. Replaying the stored messages and eight tool schemas on the repaired endpoint returned HTTP 200 with one `run_shell` call. The replay omitted some runtime-injected instructions. A separate live test returned one lookup, accepted its result and then returned the second lookup on the following turn.

After the serial-call fix, Swift `pmai` 1.16.3 listed the directory, read the README and produced a grounded summary in **11.38 s**. Light counted 711 completion tokens across three requests, or **62.5 tok/s** over the whole CLI task. This was one verification run. The warm benchmark series below used repeated runs. [Recorded task and tool results](../results/pmai-serial-recovery.json)

With a dedicated `/model -tool` assignment, the Swift selector keeps the latest two tool-call batches intact. Older eligible file reads become references that identify how to read them again. User instructions, pinned evidence, errors and call/result associations survive. The primary uses its configured context strategy and the saved transcript keeps the original evidence. In a six-file CLI fixture, the selector's last request fell from **12,995 to 5,759 prompt tokens** with the same reasoning setting and tools. Real Swift file tools performed the reads, a local test provider supplied a repeatable sequence of decisions, and the live Light endpoint counted both rendered requests. The primary received all six file bodies.

Compaction has its own output limit. When a long transcript produces a partial summary, Swift can split the source and consolidate complete summaries within the configured cap. A failed part leaves the original history available. With a 32,768-token declared window, the installed Swift CLI used four summaries and one consolidation for a synthetic 247 kB transcript on Light. The consolidated summary contained all three designated decision identifiers and the saved chat retained every original message. Inside `pmai`, `/model` shows the active compact and tool assignments, and `/set ctx.strategy` shows the primary’s history policy. After a binary upgrade, exit the CLI and run `pmai --resume` from the same directory to continue the saved chat. [Live test results](../results/pmai-serial-recovery.json)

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

For unchecked text set `"check_tokens": 0` and `"repair_passes": 0`. For one repair set `"check_tokens": 0`, `"repair_passes": 1` and `"repair_gap": 2.0`. Keep sibling options such as `reasoningEffort` and `includeStreamUsage`. Starting a fresh chat picks up the edit. Remove the override keys to inherit the server profile again.

This installation maps the tool-decision role to `task-tool`. A captured tools-enabled `pmai -a main` run used that agent’s generation options. Set the override on both `main` and `task-tool` when you want it on both paths. Setting it at server startup covers them both automatically. To pin a particular configuration file, use `pmai --config PATH -a main`. The `--print-config` command prints an example configuration.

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

I ran the Swift CLI through a local timing proxy to the checked 256K server. The file fixture contained `apricot`. Each successful run had to send the correct `files_read` arguments, execute the read, and print that word. The file-read comparison used a narrowed tool catalog. Named runs preselected `files_read`, and automatic runs let Light pick it. The clock test preselected a tool whose only legal arguments were `{}`. [Measurements and per-turn results](../results/pmai-tools.json)

| Best observed checked result | Time to completed call | Argument tokens/s | CLI start to correct printed answer |
| --- | ---: | ---: | ---: |
| Automatic file read | 1.20 s for 12 tokens | 10.0 | 1.54 s |
| Named file read | 0.823 s for 12 tokens | 14.6 | 1.15 s |
| Named clock with fixed `{}` | 0.0054 s for 1 token | 185 nominal | 1.76 s |

The clock’s argument object has one possible value, so Light can return it without model sampling. For an open file path, the teacher must generate valid JSON. Repeated automatic file-read workflows took 1.54–11.63 s in one series. These are observed timings on this host. A broader automatic tool catalog also produced prose in place of a requested file read in an earlier unchecked test.

For a coding check I asked for a Python interval-merging function with three runnable assertions, with read and grep directly available. Checked Pocket Mai made two requests with **2,472 and 2,465 input tokens**. They took **2.99 s and 2.17 s**. The CLI printed an 18-token promise to verify the code and exited after **5.31 s**, or **3.4 final-answer tokens/s**. It supplied neither the function nor the tests. Completing a real coding task remains a quality and routing issue as well as a throughput issue.

On a separate fixed-length control with **3,013 input tokens**, the checked Light server returned **128 tokens in 8.21 s (15.6 tok/s)** on the repeat. The optional numeric draft-verification path took **10.10 s (12.7 tok/s)** and preserved two proposed tokens before regenerating. This comparison exposed a mismatch in the old numeric checker. The current numeric checker regenerates with the teacher from the original prompt and reports the length of the matching draft prefix. Use the default `--check-tokens all` for ordinary stateless teacher-greedy output.

Normal optimized vLLM measured **54.3 tok/s** on the historical warm 512-token benchmark. Its verified speculative decoder can accept several proposals per teacher step. The original Light profile used an eager teacher for checked text and performed a separate routing pass for tools. Pocket Mai can also make a separate tool-decision request before producing the answer displayed in the terminal. The historical **2,024 tok/s** measured unchecked emitted tokens. In a tools-enabled unchecked coding turn, Light emitted 8,192 tokens at about 855 tok/s on one model request, but the one-turn Pocket Mai run produced no visible final answer. The README experiment below measures how much of this gap native speculative decoding closes. [Benchmark conditions](results.md)


## Comparing Pocket Mai stats to server logs

Use `/stats show vllm:inkling-light` in the patched Swift CLI. **Last completion ID**, **Last request tokens** and **Last request wall speed** describe one provider call. Light writes the same completion ID and token counts to its container log. For a streamed request, enable `includeStreamUsage` so Pocket Mai gets the server's final counts. Light includes `prompt_tokens_details.cached_tokens` when the answer forward provides the count.

```bash
docker logs --since 5m inkling-light 2>&1 | rg 'Light chatcmpl-'
```

Light's `handler_s` runs from handler entry through producing the answer. `route_s` is the model's tool-selection time and `answer_s` includes text or argument generation. Client wall time also includes transport and any wait before the handler runs. In Pocket Mai, **Last output speed** uses the first to last content chunks when pacing is observable. For a single buffered response it falls back to request wall time. A message footer can combine several calls. The rankings in `/stats` combine historical requests for that provider and model.

One matched native call was `chatcmpl-4bb7a0ab83774666863ca2fbe4a375ba`. Both sides counted 5,034 input tokens, 599 output and 4,992 cached. Swift measured 7.954 s from request start to completion (75.31 tok/s). The Light handler measured 7.938 s (75.46 tok/s). Swift measured 7.703 s from first content to last content, giving 77.76 tok/s with the same output numerator. Its separate `receivedTextTokens` field is a client estimate. The usage field `outputTokens` is the provider count. The optional `--log-container inkling-light` benchmark flag compares the exact counts by completion ID and saves both clocks. [Matched request records](../results/pmai-readme-local16k-native.json)

Stock vLLM's **Avg generation throughput** aggregates engine activity across its reporting interval. On the first stock README run here, the final request produced 603 tokens in 8.97 seconds (67.2 tok/s). The whole three-request Swift CLI run produced 688 tokens in 22.42 seconds (30.7 tok/s). A stock engine log interval during these runs showed 55.3 tok/s. Each rate uses a different time span.

Use `--home` as well as `--state` to isolate benchmark accounting. Early exploratory sessions on this host used temporary chat state but shared the regular model-usage ledger. The README benchmark gives each run a private Pocket Mai home and chat state. [README benchmark client](../pmai_benchmark.py)

Swift’s proxy and per-request usage patch is commit `a4cbe8d1` in the Swift Pocket Mai repository on this host. The focused CLI proxy and request-accounting checks passed. The complete MaiCore run passed 517 of 518 tests. The managed-skill metadata test also failed on its own with `.outsideRoot`. The production Light integration checks passed for streaming, tool routing, context budgeting, concurrent request isolation and conversation replay.

## Reproduce the checked README task

The benchmark submits exactly `sumarize the readme` to Swift Pocket Mai. Both servers get the same source README, three read-only file tools, low reasoning effort, a 1,024-token limit per turn and automatic tool choice. Each repetition starts the CLI with a new private home and chat history. Within each server session the GPU prefix cache can warm across runs. Scoring requires a successful file read and a final answer about the contents. The script records the actual calls, answer, usage and elapsed time after every run.

```bash
python3 light/pmai_benchmark.py /tmp/light-readme.json
```

To compare stock, stop Light, start the stock Inkling launcher alone, then use its port and model ID.

```bash
python3 light/pmai_benchmark.py /tmp/stock-readme.json --url http://127.0.0.1:8000/v1 --model inkling-mini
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

On the running defaults Light and stock finished within 0.04 s of each other. An earlier Light launch generated 599 tokens for the entire task and finished 11.3% sooner than stock. Neither launch made a source-copy attempt in the summary. The variation in answer length across launches matters more here than the proposal cap. Three fixed 512-token workloads using identical saved prompt IDs measured **51.5 verified tok/s for Light** and **54.3 for stock**, including client wall time. The old constrained router scored 0/3 because it promised to inspect the repo and then stopped. The 128-cap summary passed the read and grounding checks and still incorrectly implied every listed model had a published Thor speed. [Stock repeat](../results/pmai-readme-stock-repeat.json) · [Stock serial](../results/pmai-readme-stock-serial.json) · [Light native](../results/pmai-readme-final.json) · [128 cap](../results/pmai-readme-production.json) · [Running defaults](../results/pmai-readme-span512.json) · [Fixed-length Light control](../results/checked-512.json) · [Failed router](../results/pmai-readme-dspark.json)

## Checked edits through Swift file tools

Pocket Mai read `workers.toml`, changed one setting in its printed answer and preserved the 23 relay sections. Both servers passed all three attempts, including the check that the file on disk stayed unchanged. Each CLI run started with a fresh conversation. The two warm runs on the running default took 2.74 and 2.54 s. The two stock runs took 5.07 and 4.56 s. The table shows the fastest warm result for each server.

| Server | CLI wall | All provider output / CLI wall | Final request output / request wall |
| --- | ---: | ---: | ---: |
| Stock custom-kernel Inkling, default tools | 4.56 s | 512 tokens, 112.3 tok/s | 469 tokens, 117.8 tok/s |
| Stock custom-kernel Inkling, explicitly serial tools | 4.54 s | 512 tokens, 112.8 tok/s | 469 tokens, 119.4 tok/s |
| Light, 128-token source proposal cap | 2.56 s | 545 tokens, 212.8 tok/s | 502 tokens, 265.0 tok/s |
| Light, running defaults | 2.54 s | 545 tokens, 214.2 tok/s | 502 tokens, 262.9 tok/s |

The full teacher accepted 399 of 400 source proposals in the final turn of the 128-cap run. The running defaults completed the edit **1.79× as fast** as stock in the best warm runs. The visible files were identical apart from the requested setting. Provider output also includes reasoning and framing, which accounts for different counts on identical file contents. [Stock](../results/pmai-edit-stock.json) · [Stock serial](../results/pmai-edit-stock-serial.json) · [Light at 128](../results/pmai-edit-production.json) · [Running defaults](../results/pmai-edit-span512.json)

### Output beyond 512 tokens

The longer fixture contains 84 relay sections. Asking for a single 32 KiB `files_read` produced a valid call and an exact printed file in **3/3** attempts on the running server. The fastest complete CLI run returned **1,860 provider tokens in 6.84 s (272.0 tok/s)**. Its final answer turn returned 1,808 tokens in 6.19 s, including 194 reasoning tokens. Native DSpark on the same server needed **16.66 s (111.7 tok/s)** end to end. In those warm runs both modes produced the same visible answer hash, the same completion counts, and used exactly one file tool. [Checked source-copy run](../results/pmai-edit-single-read.json) · [Native comparison](../results/pmai-edit-single-read-native.json)

The middle-edit variant changes `workers` only in `relay.node_42`. It exercises a disagreement inside a proposed copy. Checked Light completed both attempts exactly, with a best CLI wall time of **8.71 s** versus **17.03 s** for native DSpark. Across the trials the agent chose different tools at times. With no instruction about the read size, a separate 84-section top-edit series at the 128-token cap reached **475.3 tok/s** on a correct 1,660-token final request and **265.1 tok/s** across four model turns. During a later launch some runs added prose outside the code fence. These fail the strict oracle even when the file inside the fence is correct. [Middle edit](../results/pmai-edit-middle-auto.json) · [Middle edit native](../results/pmai-edit-middle-native.json) · [128-cap long edit](../results/pmai-edit-long-production.json) · [Later cap sweep](../results/pmai-edit-long-span512.json)

```bash
python3 light/pmai_benchmark.py /tmp/pmai-edit.json --task edit-config --edit-sections 84 --max-tokens 4096 --single-read --log-container inkling-light
python3 light/pmai_benchmark.py /tmp/pmai-middle.json --task edit-middle --edit-sections 84 --max-tokens 4096 --log-container inkling-light
```

## Why the tool role matters with the full Swift configuration

The broader configuration on this host listed 53 tool names on the main agent and used the proxy. Tests used a private copy of that configuration with all model roles pointing at the local server. A terminal harness immediately approved a workspace directory listing and reading `README.md`. Both profiles made exactly those calls and gave a summary grounded in the returned file.

| Tool-decision role | Model requests | Provider output across the task | CLI wall | All output / CLI wall | Final request alone |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inherit main with `--tool-agent -` | 3 | 1,323 | 18.45 s | 71.7 tok/s | 1,219 in 15.00 s, 81.3 tok/s |
| Separate with `--tool-agent vllm::inkling-light` | 4 | 2,761 | 35.05 s | 78.8 tok/s | 1,359 in 16.18 s, 84.0 tok/s |
| Inherit main, 128-token source proposal cap | 3 | 1,394 | 20.41 s | 68.3 tok/s | 1,284 in 15.58 s, 82.4 tok/s |
| **Inherit main, running defaults** | **3** | **1,375** | **17.98 s** | **76.5 tok/s** | **1,265 in 14.91 s, 84.9 tok/s** |

A separate tool agent can produce prose after file reading, then hand control to the main agent to generate the user-facing answer again. Inheriting the main agent removed one full generation. To save that behavior in a config with a normal local main agent, set its `provider` to `vllm`, its `model` to `inkling-light` and remove the optional `tool` entry from the top-level `taskAgents` object. Keep other role assignments as desired. The experiments left the saved config intact. [Inherited role](../results/pmai-readme-configured-inherit.json) · [Separate role](../results/pmai-readme-configured-separate.json)

An earlier noninteractive full-catalog run with approval mode `ask` denied every proposed tool because it had no terminal. It produced a fallback explanation without reading the file. A manual approval run succeeded and its wall time included the operator’s delay. The isolated read-only benchmark and the automated terminal comparison avoid charging different approval delays to the model. [128 cap](../results/pmai-readme-configured-production.json) · [Running defaults with the full catalog](../results/pmai-readme-configured-span512.json) · [Denied control](../results/pmai-readme-configured.json) · [Interactive control](../results/pmai-readme-configured-interactive.json)
