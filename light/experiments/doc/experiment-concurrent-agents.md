# Serving one, two and four Pocket Mai sessions

The original service serialized GPU work and started vLLM with a single sequence. The draft vocabulary, fitted draft buffers and several request counters are mutable in that mode. Batching uses request-local state and dispatches overlapping requests to the scheduler. [Service lock](../../service.py) · [Engine and stream state](../../target.py) · [Draft buffers](../../draft.py)

Start with an isolated native path. Send unique prompts, repository revisions, tool results and filenames to concurrent sessions. Check cancellation and reissue during another request. Compare each answer, tool call and counter with its own session and verify the on-disk diff using independent regressions. Turn on per-request draft/copy state only after the native isolation check passes.

Benchmark one, two and four real Pocket Mai processes in separate workspaces. Interleave a short edit with a long read. Compare the serial server under the same arrival schedule with actual batching. Record aggregate solved tasks/hour, per-client median and p95 latency with sample counts, time to first token, peak memory, cross-session claims and independently passing patches. The full-vocabulary, masked-shortlist and indexed-shortlist candidates are implemented. The larger matrix across arrival rates, queue delays and heads is pending.

## Implemented comparison

The experimental server uses one vLLM scheduler on its owning thread. Each admitted request has its own token queue, finish reason, cache counters and cancellation. A single engine step can return output for several requests. The masked version indexes a private shortlist for each physical request-state slot. The tuned Q8 kernel reads only the quantized weight rows in that slot's sorted prompt vocabulary. The seven-step Markov head maps each winning local row back to a full-vocabulary token. The captured graph reads the worker's slot mapping on each replay, including after completion, cancellation and slot reuse. [Dispatcher](../runtime/batch.py) · [Request-local projections](../runtime/kernels/batch_vocab.py)

A CPU scheduler check delivered five interleaved streams, cancelled one and admitted a fresh request. The GPU projection check compares base and recurrent rows with separately packed Q8 calls at one, two and four requests, then changes slot order under graph replay. The live canary asks eight independent chats for different short identifiers, disconnects a long stream and checks which request was aborted. Its IDs and token deltas supplement the independent Pocket Mai results. [Projection check](../check_batch_vocab.py) · [HTTP isolation check](../check_batch_sessions.py)

The same two acr patches, sdb negative-index question and radare2 sort question run with one, two or four real Pocket Mai clients. Each CLI owns a separate checkout and state directory. End-to-end job and batch times include setup and independent tests. The report also retains CLI time, provider output tokens, first-token latency at the backend, peak CUDA allocator bytes, lowest available system memory and the number of different sessions returning tokens in a step. Compare capacity one with multiple arrivals, then actual capacity two and four. Compare the full-head, mask and indexed-row implementations and tune idle admission delay at four clients. The original serial server bookends the suite. [Real-client benchmark](../pmai_batch_benchmark.py)

```sh
light/run-inkling-light.sh --batch-sessions 4 --draft-vocab 32768 --batch-shortlist rows --sampler native
python3 light/experiments/check_batch_sessions.py /tmp/isolation.json
python3 light/experiments/pmai_batch_benchmark.py /tmp/four-clients.json --clients 4
```

## First live two-client run

On a capacity-two full-vocabulary native server, Pocket Mai answered two held-out repository questions in **13.03 s** including process startup and grading. Both CLIs completed five provider calls. The worker returned tokens for **two distinct sessions in the same step 37 times**. This is actual overlapping inference on Thor. The two processes emitted 571 provider output tokens, **43.81 tok/s in aggregate** over the whole interval. Median time from backend submission to its first output was 1.35 s across ten calls. The p95 was 2.93 s. The matched serial client runs are reported below. [Complete agent outputs and scheduler counters](../results/batch-smoke-full-clients2.json)

Pocket Mai answered all four fields of the radare2 sorting question correctly. On sdb it correctly described the difference in negative-index normalization, then answered **0** for the numeric accessor where the pinned checkout returns **11**. That gives 1/2 fully correct tasks and 7/8 factual fields. An independent C program built against the pinned checkout returned `33 11` for the string and numeric accessors. [Compiled oracle, revision and source](../results/claim-sdb-negative-oracle.json) On the separate isolation probe, the server returned each of four distinct identifiers exactly in both rounds, with zero foreign identifiers and eight different response IDs. Disconnecting a long stream aborted one backend request and the other clients completed. [Live isolation and cancellation](../results/batch-smoke-full-isolation.json)

The private-shortlist Q8 kernel also matched independently packed Q8 **element for element in all 12 checks** on Thor. The cases covered 2,304-wide base and 256-wide recurrent projections, one, two and four requests, and changes of slot mapping under the same captured graph. At four requests the 32K base projection took 1,327 µs per replay and the recurrent projection 70 µs. These are isolated kernel durations. The candidate still needs its real-agent comparison with full and masked heads. [Projection equality and timings](../results/batch-indexed-q8.json)

## Same two questions on the serial server

The comparison used the same full greedy vocabulary and the same two Pocket Mai tasks, tools and output budgets. Each run made ten provider calls. Both clients finished in every run. Every configuration correctly described the 24/25-element sort boundary and incorrectly returned zero for the sdb numeric accessor. The compiled oracle returns 11. The shared grade is one completely correct answer out of two and seven correct fields out of eight.

| Server and arriving clients | Total wall seconds | Provider output tokens | Aggregate provider tok/s |
| --- | ---: | ---: | ---: |
| Batched capacity two, two clients | 13.03 | 571 | 43.81 |
| Serial server, two clients | 19.44 | 877 | 45.12 |
| Serial server, one client at a time | 14.67 | 590 | 40.23 |
| Serial server, two clients again | 15.96 | 750 | 46.98 |

With two arrivals, batching finished 18.4% to 33.0% sooner than the serial runs. It also generated 179 to 306 fewer tokens. The observed speedup combines scheduling and different completion lengths. The two serial controls produced a higher aggregate token rate. A fresh capacity-two repeat with two, one and two arrivals and the larger patch workload will test how much of the latency result replicates. [Batched run](../results/batch-smoke-full-clients2.json) · [First serial pair](../results/batch-smoke-serial-clients2.json) · [Sequential arrivals](../results/batch-smoke-serial-clients1.json) · [Second serial pair](../results/batch-smoke-serial-clients2-repeat.json) · [Executable sdb oracle](../results/claim-sdb-negative-oracle.json)

Use the same `--workspace-root` for the remaining serial and batched controls. Each task and repetition gets its own checkout path, reused across arrival rates and kernel configurations. The earlier two-question pilots used different paths. [Client driver](../pmai_batch_benchmark.py)

## Four-request default on Thor

Run the serial server and then the default server, one at a time. Both use the `c9d0283` Inkling 2 Mini snapshot, a 262,144-token context, seven greedy DSpark proposals, a 32,768-token draft vocabulary, and checked source copying for chat. The default server uses one indexed INT8 shortlist per request. Pocket Mai 1.16.4 runs the same two acr edits and the two factual questions about radare2 sorting and sdb array access from the same workspace paths. The respective case revisions are in each report. The serial server was already warm, and the default server ran the HTTP isolation check before the timed trial.

```sh
# On the serial server started with ./light/run-inkling-light.sh --batch-sessions 0
python3 light/experiments/pmai_batch_benchmark.py /tmp/batch-serial.json --clients 4 --workspace-root /tmp/light-batch-workspaces

# On the server started with ./light/run-inkling-light.sh
python3 light/experiments/check_batch_sessions.py /tmp/batch-isolation.json
python3 light/experiments/pmai_batch_benchmark.py /tmp/batch-default.json --clients 4 --workspace-root /tmp/light-batch-workspaces
```

| Server with four arriving clients | Wall time | Provider output tokens | Aggregate tok/s | Tasks passed |
| --- | ---: | ---: | ---: | ---: |
| Serial | 161.38 s | 9,427 | 58.41 | 2/4 |
| Four concurrent requests | 196.92 s | 11,370 | 57.74 | 2/4 |

Both runs completed all four tasks. The clone-depth edit passed public and hidden tests on the first attempt in each run, and both sorting answers were exact. Both runs gave `0` for the sdb numeric accessor where the oracle gave `11`. The checkout-reuse fix failed in both modes after test feedback. That case used 8,184 output tokens in 161.36 s on the serial run and 9,910 tokens in 196.84 s on the four-request run. The timing includes fixture setup, model and tool calls, and grading. [Serial run](../results/batch-default-four-serial.json) · [Four-request run](../results/batch-default-four-rows.json)

The worker returned tokens for all four sessions in 17 steps, with 152 two-session steps and 61 three-session steps. Median time from backend submission to first tokens was 0.54 s over 24 calls. The isolation check got all eight identifiers exactly, with unique reply IDs, zero foreign identifiers, and one backend abort on disconnect. Four is the default for checked serving. The single matched trial demonstrated overlap and tied on grades. Its total elapsed time rose by 35.53 s, mostly on the checkout-reuse case after the other requests had finished. [HTTP isolation check](../results/batch-default-four-isolation.json)

In a separate Pocket Mai run, the default server verified 1,558 of 1,563 proposed source-copy tokens. The returned TOML matched all 84 expected sections and the requested edit byte for byte. The strict reply grade failed because Pocket Mai added a false truncation note. [Source-copy check](../results/batch-default-four-source-copy.json)

```sh
python3 light/experiments/pmai_benchmark.py /tmp/batch-source-copy.json --task edit-config --edit-sections 84 --max-tokens 4096 --single-read --single-agent --serial-tools --log-container inkling-light --repeats 1
```
