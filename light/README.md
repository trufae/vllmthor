# Inkling Light

Light serves text and function calls on the Jetson AGX Thor with up to four concurrent requests by default. For coding agents, keep the default of seven greedy DSpark proposals per block (`--draft-depth 7`). Full Inkling 2 Mini verifies them and can verify longer spans copied from the prompt during edits. For text-only experiments, Light can also fit a compact decoder to the current conversation using Inkling’s own weights and hidden states. That decoder can write hundreds of tokens between full-model evaluations. [Depth benchmark results](experiments/README.md#experiment-results) · [Startup and tuning](doc/intro.md)

The [production kernel and quality results](experiments/doc/experiment-production-selection.md) cover the measured defaults, the eight-block adaptive option for test-informed repairs, and the tradeoffs against stock vLLM.

The [optimization review](optimizations/README.md) lists kernel changes by finding ID, with their measurements, rollout status and reproduction commands.

**Checked Swift Pocket Mai** completed the standard `sumarize the readme` task in 9.08 s on the earlier single-request profile, including a directory listing and file read. Stock Inkling’s best repeat was 9.04 s. On a TOML edit, Light finished in 2.54 s versus 4.56 s for stock and reproduced every requested line. Full Inkling verifies proposed output and makes the tool decisions. [Swift timings and setup](doc/pmai.md) · [Source-copy and draft experiments](experiments/doc/sampling.md)

**With Light alone on the Thor, the unchecked decoder emitted 2,024 tokens/s and one repair pass emitted 655 tokens/s** on warm 512-token requests. The optimized baseline ran alone at 54.3 tokens/s on the same inputs, giving 37.3× and 12.1× speedups for emitted text. Correctness was scored in separate natural-stop tests. Unchecked generation failed all five 256K-source tasks. With focused sources and full-answer checking, it passed four, including a Python function that passed ten cases. The native full target reused 262,144 input tokens across follow-ups, bringing latency down to 1.09–2.92 seconds after the initial cold read. [Throughput](experiments/doc/results.md) · [256K outcomes](experiments/doc/long-context.md)

## Experiment notes

Evaluate each Light experiment through Pocket Mai on real repository tasks. The [experiment requirements](AGENTS.md) describe tuning and recording the comparison, and the [experiment log](experiments/README.md) links the measurements.

- [Pocket Mai setup and tool measurements](doc/pmai.md) covers launch defaults, output budgets and reducing the prompt cost of tool schemas.
- [Adaptive drafting for code edits](experiments/doc/sampling.md) reports source verification, exact file comparisons and failure modes.
- [Results and quality](experiments/doc/results.md) covers throughput, correct answers, tool calls and measurement conditions.
- [How the small model is fitted and cached](doc/decoder.md) describes the teacher, the learned weights, CUDA kernels and memory footprint.
- [Large-context coding and conversation](experiments/doc/long-context.md) describes native attention, evidence selection, stale information and measured outcomes.
- [What is innovative](doc/novelty.md) compares Light with published work. The [coding-agent research roadmap](experiments/README.md) ranks experiments for checked throughput, grounded answers and time to a passing patch.

## Run on Thor

On Thor, run one inference engine at a time. After the previous engine exits, the repository’s `sys_cache_cleaner.sh` can reclaim Linux page cache in unified memory. It loops, so stop it before launching the next engine. The following command starts Light in the foreground from the repository root.

```bash
./light/run-inkling-light.sh
```

Light uses its own container, a read-only checkpoint mount, and loopback port 8001. It uses an existing Inkling container’s checkpoint mount when available, falling back to `$HOME/.cache/huggingface`. Set `HF_CACHE` to a populated host cache to select one explicitly. The target, draft and tokenizer come from the same cached Inkling snapshot. The launcher reuses the repository’s Thor compatibility checks inside Light’s container. Initial loading, GPU compilation, and warmup take a few minutes on this machine.

```bash
curl -s http://127.0.0.1:8001/health
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-light","messages":[{"role":"user","content":"Which city is the capital of Kenya?"}],"max_tokens":32}'
```

The chat endpoint supports streaming and non-streaming greedy generation, text conversations, automatic and named function calls, and subsequent tool-result messages. The normal launch provides 256K (262,144 tokens) shared by the rendered input and the requested output. Chat uses the full available input window by default, including agent instructions and tool schemas. The GPU scheduler runs up to four requests together and queues additional work. `LIGHT_PORT`, `LIGHT_CONTAINER` and `LIGHT_IMAGE` override the host port, container name and image respectively. The launcher accepts `--revision SNAPSHOT` and `--context N`. The default target reserves 16 GiB for its shared KV cache. Use `./light/run-inkling-light.sh --context 4096` for a small test with a 2 GiB KV cache. To reproduce the experiment with 262,144 **source** tokens plus room for framing and the answer, use `--context 266240`. Stop this experiment with `docker stop inkling-light`. The long-context test suite defaults to 131,072 source tokens. Select `--tokens 262144` to repeat the original 256K experiment.

Use `--batch-sessions 0` to run the single-request server for fitted decoding, unchecked drafts, or repair passes. Startup settings such as `--teacher eager` and `--adaptive-depth-window` select that mode automatically when capacity is omitted.

### Run the experimental kernels

The Thor bootstrap installs the patched shared kernels inside the container at startup. The experimental launcher sets and forwards the runtime flags. Run either command from the repository root.

```bash
./light/run-experimental.sh
./light/run-experimental.sh --batched
```

The serial launch uses the `transpose8` packed INT8 draft fold on eligible shapes. The batched launch uses four sessions with indexed shortlist rows, the two-warp indexed fold and fused winner lookup. Both enable sorting once for eligible small routes and shared route chunks, with packed boundary selection on the small-route fallback. Set `LIGHT_SMALL_ROUTE_SORT_ONCE=0` to exercise packed boundary selection on shapes that would otherwise use the single-sort kernel. Both commands forward server arguments, such as `--context 8192`. The [optimization review](optimizations/README.md) records the scope and measurements of each variant.

The experimental container defaults to `inkling-light-experimental` and serves the same model on port 8001. Run `./light/stop.sh` to stop containers started by the experimental launcher, including ones named with `LIGHT_CONTAINER`. The repository-root stop script manages all project servers.

### One server for coding and patch repairs

Pocket Mai uses one Light server for the whole session, including retries after a failed test. Both launch configurations serve `inkling-light` at `http://127.0.0.1:8001/v1`. Pocket Mai runs the file tools. In the repair benchmarks, a separate test runner checks the edit and gives Pocket Mai the diagnostic for the next turn. [Pocket Mai repair benchmark](experiments/pmai_repo_benchmark.py)

```text
Test runner             Pocket Mai                         Light on Thor
                        |--- task and available tools ---->|
                        |<-- file tool call ---------------|
                        |    runs tool in the checkout     |
                        |--- tool result ----------------->|
                        |<-- next tool call or answer -----|
checks the edited tree  |                                  |
  if a test fails ----->|--- diagnostic and repair task -->|
                        |<-- next tool call or answer -----|
```

**For everyday coding**, use the default launch above. DSpark proposes up to seven tokens per block and full Inkling verifies them. For copy-heavy edits, the default chat sampler can also propose longer spans from the source and verify them against the same target.

**For a workload dominated by test-informed repairs**, stop the running Light instance and start the same server with adaptive depth.

```bash
./light/run-inkling-light.sh --sampler native --adaptive-depth-window 8
```

The controller starts each model request at seven proposals. After eight stable decode blocks it tries four, then uses the number of tokens committed and the time per block to choose between four and seven. The `8` counts blocks in the observation window. This choice happens inside a request. A failed project test reaches the model as input on a later turn. [Depth controller](experiments/runtime/adaptive_depth.py)

With test feedback, adaptive depth solved 3/5 edits in each of two runs. Fixed seven solved 2/5. On two independent repositories both solved 1/2, and fixed seven delivered the successful fix 2.45 seconds sooner. [Matched coding results](experiments/doc/experiment-matched-coding-outcomes.md) · [Independent repository tests](experiments/doc/experiment-dspark-depth-transfer.md)

The launcher uses kernels from `light/kernels/`, the shared `inkling_kernels/` directory and the vLLM image. The default batched draft also uses `light/experiments/runtime/kernels/batch_vocab.py` for its per-request vocabulary. The kernel inventory lists their purposes and locations, with the GPU launches recorded for native decode and source verification. [Kernel inventory](KERNELS.md)

### Connecting a chat agent

Use the OpenAI-compatible **Chat Completions** API at `http://127.0.0.1:8001/v1` with model `inkling-light`. Text can be a string or an array of text parts. Light accepts named `reasoning_effort` values such as `low` and passes them to Inkling’s native prompt renderer. The default effort is `none`. Plain chat uses the direct text channel. With checked automatic tools, Inkling can reason, produce text, or choose a tool using its native protocol.

```bash
curl -N http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-light","messages":[{"role":"user","content":"What is 2+2?"}],"stream":true,"reasoning_effort":"low","stream_options":{"include_usage":true}}'
```

The stream starts with the assistant role. Stateless checked text streams as the teacher verifies it. Numeric draft checking and repair buffer their result. In single-request mode, `unchecked: 511`, `check_tokens: 0`, and `repair_passes: 0` stream draft blocks as they become available. A function call arrives with its call ID, index, name and validated JSON arguments. When requested, a usage event follows the finish reason and precedes `[DONE]`.

### Control the speed and quality tradeoff

| Request field | Default | Effect |
| --- | ---: | --- |
| `max_tokens` | 8,192 on the 256K server | Output reservation per turn. An explicit request value overrides the startup default. Short test contexts of 8,192 or less default to at most 128 output tokens. |
| `unchecked` | 0 with batching, 511 in serial DSpark or eager mode | Maximum consecutive draft tokens before reading the full prefix with Inkling and generating a fresh anchor. Set 0 for full-target greedy decoding. A refresh conditions on the text already written. |
| `seed_tokens` | 1 | Generate this many initial tokens with full Inkling before switching to the draft. |
| `repair_passes` | 0 | Run up to eight parallel repair sweeps on the proposed text. Each sweep sees the previous sweep’s context. |
| `repair_gap` | 2.0 | A repair site opens when the target’s best token exceeds the proposed token by this many logits. Smaller values permit more edits. |
| `check_tokens` | All (`null`) | Require teacher-greedy text at any length. Stateless requests with repair off generate that text directly with the teacher. A numeric threshold checks the whole proposal when it fits. Set 0 for unchecked drafting. |
| `conversation` | unset | Reuse and update a bounded local adapter under this caller-supplied key. The client supplies the message history. |

These settings control computation and disagreement with Inkling. Factual error probability requires measurement for the task. A target check can reproduce an error that Inkling itself would make.

The raw endpoint accepts chat text, plain continuation text with `"chat":false`, or a list of native token IDs. It returns token IDs, raw framing, target and draft token counts before repair, repair substitutions, checked prefix length, timings and cache hits. `ignore_eos` is for fixed-length throughput measurements. Normal requests stop naturally. Run Light with `--batch-sessions 0` for the repair example below.

```bash
curl -s http://127.0.0.1:8001/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The main difference between a queue and a stack is","chat":false,"max_tokens":128,"unchecked":63,"repair_passes":1,"conversation":"data-structures"}'
curl -s -X DELETE http://127.0.0.1:8001/conversations/data-structures
```

### Function calls

```bash
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-light","messages":[{"role":"user","content":"Find the current weather in Lisbon."}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Fetch the current weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}],"tool_choice":"auto","max_tokens":256}'
```

The application receives `message.tool_calls` with the function name and JSON-encoded arguments. It can run the function and send its result in a `role: tool` message with the matching `tool_call_id`. Light supports `auto`, `none`, `required`, and named function choices. With tools declared, `auto` uses Inkling’s native tool decision for both text and calls. The server defaults to `parallel_tool_calls: false` and stops at the first complete call, validates its arguments, and returns it. Set `parallel_tool_calls: true` to allow a batch. Required calls with several possible names use constrained selection. Named calls skip selection.

On the named and required paths, for a closed schema with at most 64 valid combinations of required enum, constant or boolean fields, Light constructs the legal argument objects and asks Inkling only at token positions that distinguish them. For open arguments, full Inkling decodes under a JSON grammar. The server validates a completed object against the supplied schema before returning a call. If the output limit cuts a call short, Light returns `finish_reason: "length"` and omits the unfinished call. A completed call with invalid arguments produces an error. The text speed settings apply to assistant text. Measure functions in wall time to a correctly selected call with correct values. A syntactically legal city can still be the wrong city.
