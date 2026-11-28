# Does KV prefix reuse change a greedy Pocket Mai answer?

Two stock launches received the same opening user message for the pinned acr checkout-reuse bug and the same absolute checkout path. Both failed their first attempt. The launch that previously served sdb and factual questions took 86.42 s and emitted 5,029 tokens. The fresh acr-only launch took 50.66 s and emitted 2,968. Their first model calls each received 3,614 prompt tokens and produced 45 tokens. The prior-workload launch reported 512 cached input tokens and the fresh launch reported zero. On their second calls both received 4,840 tokens with 3,584 cached. They produced 1,469 and 75 tokens respectively on that call. Different prior workloads can affect more than the prefix cache. The historical runs recorded lengths and visible answers. They did not record exact model input or hidden output token IDs. [Per-call stock logs and ledger checks](../results/humming-stock-launch-history.json)

## Four repeated questions on one server

Pocket Mai asked the same four repository questions twice on the rolling-32K server with stock tiles. The opening rendered token IDs matched for each pair. Both passes answered all 14 fields correctly, with identical final replies. Total CLI time fell from 20.73 to 17.27 s on the later pass. Two pairs also reproduced the model's reasoning and tool token IDs on every call. Two diverged while processing an identical input. These repeats occurred at different points in the benchmark with intervening requests. The controlled trial below isolates the cache intervention. [Per-call input and output digests, timings and cache hits](../results/pmai-rolling-repeated-facts.json)

| Question | First model call with different output IDs | Cached input tokens on that call, early / late | Total provider output tokens, early / late |
| --- | --- | ---: | ---: |
| sdb array count | All four calls matched | — | 280 / 280 |
| sdb numeric accessor declaration | Call 1 | 512 / 1,600 | 272 / 290 |
| radare2 list iterator | All five calls matched | — | 417 / 417 |
| radare2 list append | Call 2 | 1,600 / 4,352 | 221 / 261 |

## Controlled test

Use the same fixed-seven, fixed-32K stock server with one serial client. Before the first model call for each task, clear the idle engine's prefix cache. Prime it with 513 or 2,049 tokens. In the shared condition the first 512 or 2,048 match the actual rendered request. In its control the first token differs, preventing a cache hit along that prefix. The last primer token differs from the real request in both cases. The measured client then runs the full original prompt using the normal target and tools. The driver checks the reported number of cached tokens and the exact input digest on that request. Record the priming time separately from the total CLI time that includes it. [Local experimental hook](../runtime/cache_probe.py) · [Pocket Mai driver](../pmai_cache_benchmark.py)

Tune on checkout reuse with both prefix lengths and repeat the opening control last. Test the 512-token condition on acr clone depth, the sdb negative-index behavior and the sdb stack. Reverse condition order across the held-out tasks. Compare first-pass and repaired fixes, on-disk diffs, contradicted claims, incorrect factual values and omissions. For each model call retain its input and output ID digests as well as prompt, cached, completion and reasoning token counts. Matching full input digests alongside different model output digests identifies a real change in generation. The observed cache-hit count establishes whether each conditioning attempt worked.

```sh
light/run-inkling-light.sh --sampler native --draft-metrics --probe-prefix-cache
python3 light/experiments/pmai_cache_benchmark.py /tmp/controlled-cache.json --workspace-root /tmp/light-cache-cases
```

## Controlled checkout-reuse results

The first pair completed on one stock server. Both opening requests had the same 3,614 token IDs. The primer changed the reported opening cache hit from zero to exactly 512. Both openings produced the same 45 output IDs and requested the same file operation. On the second call, both received the same 4,840 token IDs with 3,584 cached. Their model outputs differed at this call, with lengths of 75 and 68. Subsequent tool inputs diverged. This localizes the change to model generation before a difference in the client inputs. [Primer receipts, request digests and individual answers](../results/pmai-controlled-cache.json)

Both first read `src/acr-wrap` and received the same tool result digest. At the second model call the zero-hit run searched for both `acr-wrap` and `Changed pin`. The 512-hit run searched for `acr-wrap` alone and then repeated the identical search. Even though the second tool results had the same digest, the assistant's differing arguments entered the subsequent conversation.

| Opening cache hit | First / eventual pass | Total output tokens | Total CLI s | CLI s excluding primer | Provider tok/CLI s |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 of 512 | Fail / fail | 5,807 | 98.72 | 98.03 | 58.82 |
| 512 of 512 | Fail / fail | 11,471 | 197.53 | 197.19 | 58.07 |
| 2,048 of 2,048 | Fail / fail | 5,807 | 97.52 | 96.74 | 59.55 |
| 0 of 2,048 | Fail / fail | 5,807 | 97.98 | 97.17 | 59.27 |
| 0 of 512, closing repeat | Fail / fail | 5,807 | 97.61 | 97.29 | 59.49 |

Each configuration made six provider calls on the first attempt and six on repair. In the opening zero-hit run the repair changed the script and claimed to resolve the pinned checkout. The independent test still found the old revision. In the 512-hit run the repair emitted 8,312 tokens and finished with both an empty reply and an empty diff. The two reported generation rates were similar. The larger token count accounted for most of the longer elapsed time.

The 2,048-hit run, its zero-hit control and the closing zero-hit repeat reproduced the opening control's exact input and output IDs on **all twelve** provider calls, including the incorrect repair. On this task the longer cache hit preserved the trajectory and the shorter hit changed it. The server used a 2,048-token prefill scheduling budget. The experiment measured cache hits and token digests. It did not trace the individual prefill kernels, so chunk boundaries remain a possible explanation.

The zero-hit repair changed the generated Git commands and explicitly reported leaving the Make target declaration alone. Once the checkout directory existed, Make could skip the directory target and its new pin comparison. The upstream fix adds that target to `.PHONY` and retains fetched revisions under local refs. That fix stayed outside the agent workspace. [Candidate diff and changed-pin test](../results/pmai-controlled-cache.json) · [Pinned upstream fix](https://github.com/radareorg/acr/commit/3898457e5ff818941a9ea03eb8477854128b3bf1)

## Transfer to three held-out tasks

All eleven Pocket Mai runs attained their requested cache-hit count. Opening input IDs matched across conditions for each of the four tasks. The held-out pairs used the same 512-token primer design, reversing order between tasks. [Complete controlled runs](../results/pmai-controlled-cache.json)

| Held-out task | Zero hits, tokens / CLI s | 512 hits, tokens / CLI s | Independent result |
| --- | ---: | ---: | --- |
| acr clone depth | 945 / 14.74 | 656 / 10.64 | Both first attempts passed. Both diffs moved depth-flag setup ahead of recipe generation. |
| sdb negative array index | 261 / 5.89 | 595 / 12.50 | Zero hits gave no values. The 512-hit reply supplied three correct fields and one wrong numeric value, 0 instead of 11. |
| sdb empty stack and delegation | 261 / 7.25 | 261 / 7.35 | Both omitted all four fields. Every input and output digest matched across their five provider calls. |

The clone-depth runs first diverged on call two with 3,712 cached tokens on both sides. The negative-index runs diverged on the opening call. The compiled sdb probe confirms the string value `33`, numeric value 11 and difference in index normalization. [Execution oracle](../results/heldout-behavior-oracles.json)

Counting each task once, the opening zero-hit conditions completed one of four tasks in 126.60 CLI s, versus one of four in 228.02 s at 512 hits. Their provider rates were 57.46 and 56.94 output tok/s. The checkout-reuse failure dominated the extra time. The same cache treatment made a correct clone-depth edit faster, replaced four missing fields with three correct and one wrong on the index question, and left the stack answer identical. Keep cache reuse available. Record cache history and repeat the control before attributing an agent's answer or duration to a kernel change.
