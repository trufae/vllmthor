# Running and tuning Inkling Light

Light serves the model `inkling-light` at `http://localhost:8001/v1` with a default 256K context window and up to four concurrent requests. Set speed, quality and output defaults at startup, or override individual fields per request. For tools-enabled coding with an 8,192-token output budget, see the [Pocket Mai setup](pmai.md).

On the earlier single-request profile, Swift Pocket Mai read a TOML file and returned the requested one-line edit exactly in **2.54 s**, or **214 provider-output tok/s** across the CLI task. Stock took **4.56 s** at **112 tok/s**. On `sumarize the readme`, Light took **9.08 s** at **76.4 tok/s** and stock took **9.04 s** at **76.1 tok/s**. With the installed 53-tool configuration and the main agent handling tool choices, Light's 1,265-token final request reached **84.9 tok/s**. These are single-client measurements on this Thor. [Swift results and reproduction](pmai.md)

Start the server from the vllmqwen checkout. In another terminal, run Swift Pocket Mai from the repository you want it to read. These examples assume its local provider is named `vllm`.

```bash
./light/run-inkling-light.sh
# In a second terminal
pmai --model vllm::inkling-light --tool-agent - --progress 'sumarize the readme'
```

For a longer measured edit, Pocket Mai read 84 TOML sections in one call and returned the complete edited file. Light reached **272 tok/s end to end** and passed all three attempts. The comparable native DSpark workflow took 16.66 s for the same printed answer, versus 6.84 s with source copying. [Long-edit results](pmai.md#output-beyond-512-tokens)

For a dedicated server handling test-informed patch repairs, the measured adaptive configuration is `./light/run-inkling-light.sh --sampler native --adaptive-depth-window 8`. It uses the observed time and accepted tokens to choose four or seven proposals per block. On five matched edits it solved three after test feedback versus two for fixed seven. On separate repositories both solved one of two, and fixed seven delivered the successful fix sooner. The ordinary launch uses fixed seven and checked source copying. [Matched repair results](../experiments/doc/experiment-matched-coding-outcomes.md) · [Transfer tasks](../experiments/doc/experiment-dspark-depth-transfer.md)

With an explicit `answer_schema`, Light shares the compiled constraint across changes to its root display title. Set `ignore_grammar_title: false` to retain separate constraints for such titles. A data property named `title` is still constrained. [Grammar results](../experiments/doc/experiment-grammar-title-cache.md)

The checked profile uses DSpark with greedy proposals, 32,768 common and prompt-local draft vocabulary rows, and a single-launch alignment kernel for at most 64 expert routes. The full model verifies using its entire vocabulary. Chat uses `sampler: "auto"` to try source spans after 32 matching visible tokens. The span begins at 48 and grows on agreement up to `--copy-max-tokens 512`. This cap applies to one proposal. A reply can use many proposals. The raw endpoint defaults to native DSpark. Use `--sampler native` to force it on both endpoints. [Source-copy measurements](../experiments/doc/sampling.md)

Equivalent startup flags are `--context 262144 --max-tokens 8192 --teacher dspark --draft-sampling greedy --draft-vocab 32768 --decode-alignment small --no-parallel-tool-calls --check-tokens all --copy-max-tokens 512`. Use `--draft-vocab 0` for full-vocabulary drafting, `--decode-alignment stock` for the original router kernels and `--parallel-tool-calls` to allow multiple calls per generated turn. Triton and CUDA compiler caches persist in the `inkling-light-kernels` Docker volume. Override its name with `LIGHT_KERNEL_CACHE`. [Swift client measurements](pmai.md)

## 1. Pick a speed and quality profile

| Profile | Fields to send with each chat request | Measured result on Thor |
| --- | --- | --- |
| **Fastest draft** | `seed_tokens: 1`, `unchecked: 511`, `check_tokens: 0`, `repair_passes: 0` | **2,024 emitted tok/s** with Light alone. The earlier run measured **1,805 tok/s**. |
| **One repair pass** | `seed_tokens: 1`, `unchecked: 511`, `check_tokens: 0`, `repair_passes: 1`, `repair_gap: 2.0` | **655 emitted tok/s** with Light alone. The earlier run measured **736 tok/s**. |
| **Checked answer** | Set `check_tokens` equal to the output budget, or launch with `--check-tokens all` and omit the field. | Light returns full Inkling’s greedy answer. A numeric threshold also measures the draft’s matching prefix. **6/6** short tests passed, versus **3/6** unchecked and **4/6** with one repair. |
| **Full Inkling inside Light** | `unchecked: 0` | Full-target greedy decoding. Use it for difficult turns or to diagnose whether the draft caused an error. |

The historical draft measurements used the eager teacher. The launcher defaults to checked text and an 8,192-token output budget. In normal chat the teacher verifies DSpark proposals and any eligible source copies as generation proceeds. Launch with `--batch-sessions 0` to use a fitted draft, unchecked text, or repair passes. A numeric threshold can exercise verification of the separately fitted draft in that mode. The headline draft rates came from warm, single-client requests with short prompts and exactly 512 generated tokens. On five practical 256K-source tasks, unchecked generation passed **0/5**. Focused context plus full-answer checking passed **4/5**. [Throughput measurements](../experiments/doc/results.md) · [Long-context results](../experiments/doc/long-context.md)

## 2. Start, stop, and connect

From the repository root, with the Thor GPU free, start the foreground server.

```bash
./light/run-inkling-light.sh
```

The default is **262,144 tokens shared by input, tool schemas, framing, and output**, with **16 GiB reserved for the teacher KV cache**. Allow a few minutes for startup and warmup. Check readiness from another terminal.

```bash
curl -fsS http://localhost:8001/health
```

Use `--context 4096` for lightweight testing. To match the isolated benchmark’s launch configuration exactly, use `./light/run-inkling-light.sh --teacher eager --context 266240 --kv-cache-gib 16`. That slightly larger window also fits 262,144 **source** tokens plus a question and answer. `HF_CACHE` selects the host checkpoint cache and `LIGHT_PORT` overrides port 8001. Stop Light with `docker stop inkling-light`. Run one inference engine at a time. If you use `sys_cache_cleaner.sh` between engines, stop its loop before launching the next one. [Launcher guide](../README.md)

## 3. Use it from your agent

Select the **OpenAI-compatible Chat Completions** provider. Set the base URL to `http://localhost:8001/v1` and the model to `inkling-light`. The requested tool mode determines which decoder runs.

| Request | How Light generates the reply |
| --- | --- |
| No tools, or `tool_choice: "none"` | Uses the text generation settings. The default verifies the reply. On a serial server, set `unchecked: 511`, `check_tokens: 0`, and `repair_passes: 0` for unchecked text. |
| Tools with `tool_choice: "auto"` (the usual agent request) | Inkling generates the turn, including any reasoning and tool arguments. The default sampler can copy and verify source spans in visible text. The unchecked draft interval and repair settings have no effect on this path. |
| Named tool or `tool_choice: "required"` | Returns one schema-validated call. Light selects among finite argument combinations where possible and uses grammar-constrained generation for open arguments. |

Start Light with `--batch-sessions 0` to stream unchecked text with this request.

```bash
curl -N http://localhost:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "inkling-light",
    "messages": [{"role": "user", "content": "Explain how a Python LRU cache works."}],
    "temperature": 0,
    "max_tokens": 512,
    "stream": true,
    "stream_options": {"include_usage": true},
    "seed_tokens": 1,
    "unchecked": 511,
    "check_tokens": 0,
    "repair_passes": 0
  }'
```

For the **~650 tok/s profile**, change `repair_passes` to `1`. Unchecked text can stream as Light generates draft blocks. Stateless checked text with repair off streams tokens as the teacher verifies them. Numeric draft checking and repair buffer the answer until verification finishes. Light validates each complete tool call before sending it to the client. In the OpenAI Python SDK, put Light’s custom fields in `extra_body`, for example `extra_body={"unchecked": 511, "check_tokens": 0, "repair_passes": 1}`. Use the same fields in your agent’s custom request-body settings.

For a one-line reproduction of the historical draft workload, launch with `--teacher eager` and run the following twice. The second request benefits from warm kernels and prefix reuse. Curl prints wall time and the response contains the measured completion count.

```bash
curl -fsS -w '\nwall_seconds=%{time_total}\n' http://localhost:8001/generate -H 'Content-Type: application/json' -d '{"prompt":"Explain how a Python LRU cache works.","max_tokens":512,"ignore_eos":true,"unchecked":511,"check_tokens":0,"repair_passes":0}' | sed -E 's/"token_ids":\[[^]]*\]/"token_ids":"omitted"/'
```

Divide 512 by `wall_seconds` for the rate on that prompt. The published 2,024 figure aggregates three fixed-length workloads, and normal tool-enabled chat stops at natural turn boundaries. The README benchmark in the Pocket Mai guide measures an actual agent reading a file.

## 4. Measure it on your machine

With only Light running, run these commands from the repository root.

```bash
python3 light/experiments/benchmark.py /tmp/light-speed.json \
  --engine light --tokens 512 --repeats 3 --unchecked 511 --repair-gap 2.0

python3 light/experiments/quality.py /tmp/light-quality.json --engine light
```

The first command measures **both** speed profiles, warms each prompt shape, and reports returned tokens divided by client wall time. It uses `/generate` with `ignore_eos: true` to force 512 output tokens. Normal chat stops naturally, so a ten-token answer spends a much larger fraction of its time reading the prompt and fitting the draft. The recorded machine was a Jetson AGX Thor in MAXN power mode. For a slow request, `/generate` reports `target_s`, `prepare_s`, `draft_s`, `repair_s`, `check_s`, and `cached_prompt_tokens` so you can see where the time went. [Benchmark client](../experiments/benchmark.py)

## Normal vLLM versus Light

The stock launcher uses the small DSpark model to propose tokens and full Inkling, the teacher, to verify them. Light keeps that verifier and gives DSpark a prompt-specific vocabulary. During an edit, Light can also take a long continuation directly from the source file and ask the teacher to check many positions in one pass. This saves full-model reads when most of a file stays the same. The teacher still generates tool decisions and arguments. A separate experimental mode fits a small decoder from the teacher’s prompt hidden states, selects 2,048 of 9,216 neurons per draft layer, and uses a 12,288-token vocabulary. Its roughly 285 MiB of hot projection weights can generate quickly between teacher visits. Errors from one unchecked block can propagate to later blocks. Both modes keep the teacher resident. [How the decoder learns](decoder.md) · [Source-copy trials](../experiments/doc/sampling.md)

## Getting better results in practice

- **For coding and agent actions**, use checked chat or `unchecked: 0` for the final answer. Run code tests and validate tool arguments. Tool selection and argument generation use full Inkling, so the 2,024 and 655 tok/s figures apply to assistant text. Measure tools by time to the **correct call with correct arguments**.
- **For a middle ground**, try `unchecked: 63` to refresh the draft more often, or lower `repair_gap` to let a repair pass change more tokens. A refresh continues from what was already written. A full check can replace a wrong suffix. You can also use `check_tokens: 64` to fully check answers up to 64 tokens and skip that check on longer answers. Benchmark these settings on your own prompts before assuming a particular speed or accuracy.
- **For 256K coding sessions**, keep the repository snapshot and tool definitions in a stable prefix, then append each new question. In the long-context run, the first cold read took **283 seconds**. Five full-target follow-ups reused at least 262,144 cached tokens and finished in **1.09–2.92 seconds**. For repeated questions about one codebase, prefix reuse delivered the largest practical latency improvement we measured. [Cache and timing results](../experiments/doc/long-context.md)
