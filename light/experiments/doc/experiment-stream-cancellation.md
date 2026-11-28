# Releasing the serial inference worker after Pocket Mai times out

Across 24 actual Pocket Mai attempts on the prompt-fitted seven-token server, five CLI attempts timed out. Between each timed-out client's last billed reply and the next client's first billed request, the serial server logged one more completed tool call. Those five calls generated **6,547 tokens in 536.85 handler seconds** outside the clients' completed usage totals. Part of that work occurred while the original clients were still waiting. The full 536.85 s cannot be treated as recoverable time. [Per-request timestamps, tokens and finish reasons](../results/fitted-seven-unbilled.json)

| Timed-out attempt | Minimum time from CLI exit until Light logged the unbilled reply |
| --- | ---: |
| sdb terminal flags, first | 0.54 s |
| sdb escaping, first | 43.01 s |
| sdb escaping, repair | 0 s lower bound |
| acr checkout reuse, first | 37.99 s |
| acr checkout reuse, repair | 21.86 s |

Each interval is conservative. The client started before its first billed reply finished. Adding its full measured CLI duration to that reply's timestamp gives an upper bound on its exit. The audit joins each surrounding request group by completion ID and verifies token totals against its Pocket Mai ledger. These five gaps arose in serial runs on one GPU. Four have positive lower bounds totalling over 103 seconds. [Timestamped server events](../results/fitted-seven-request-timings.txt) · [Audit](../check_unreported_calls.py) · [Real fixes and factual outcomes](experiment-trained-proposer.md)

In the serial native chat loop, hidden reasoning and an unfinished tool call can produce many GPU blocks without yielding visible answer text to the HTTP response. A proposed per-request option, `stream_heartbeat_ms`, yields an SSE comment at a bounded interval while generating those blocks. This gives the event loop an opportunity to handle the closed connection. The candidate keeps the same model inputs and target checks. The interval sets the time between opportunities to yield. A long prefill or a synchronous target step may exceed it.

With a simulated clock, replaying the same 2,785 generated tokens produced a byte-identical `files_patch` call with heartbeats disabled, at 250 ms (24 comments) and at 1,000 ms (six). A separate 2,000-token trace hit its original length limit in all three settings, with 15 and three comments at the two intervals. The replay checks the token parser and outgoing payload. [Replay results](../results/stream-heartbeat-transport.json)

On the real CLI, interrupt a coding request on the pinned sdb exporter, then immediately ask a second agent a graded repository question with the same heartbeat setting. Try ordinary streaming, 250 ms, 1,000 ms and ordinary streaming again. Log the opening and closing of the first stream, whether it finished generating, the stop reason and tokens if it did, and elapsed time through the second agent's answer. Confirm that the first request actually opened before counting an interruption. Use a collector-engine pilot and transfer to stock DSpark with both sdb and radare2 questions. [Runner](../pmai_stream_cancel_benchmark.py)

## First four interruptions on the collector engine

All four CLI processes hit the 1.3 s cutoff with one open stream. Every interrupted stream finished its tool call. The following sdb question passed all three required fields four times. Its five provider calls produced the same input and output IDs and 338 output tokens in every run. [Joined client and server measurements](../results/cancel-collector-comparison.json) · [Server receipts](../results/cancel-collector-receipts.txt)

| Heartbeat | Interrupted call / cached input tokens | Tokens in completed tool call | Stream closed after CLI exit | Wall through graded follow-up | Follow-up output tok/handler s |
| --- | --- | ---: | ---: | ---: | ---: |
| Disabled, opening | First / 0 | 59 | 0.821 s | 7.07 s | 57.72 |
| 250 ms | Second / 3,392 | 68 | 0.283 s | 4.97 s | 78.18 |
| 1,000 ms | Second / 3,584 | 64 | 0.130 s | 4.72 s | 79.84 |
| Disabled, closing | Second / 3,584 | 64 | 0.158 s | 4.77 s | 79.66 |

Only the 1,000 ms and closing trials matched the interrupted request's input IDs, output IDs and cached-token count. Their follow-up cache counts also matched throughout. The 0.05 s wall difference is a single pair. Both finished generating after the CLI exited. The opening control had a cold first request and the timeout landed on an earlier tool call. None of the four reached a long patch like the original 1,399-token timeout.

The next trial supplies the two exact `escape` definitions from the same pinned sdb checkout and gives Pocket Mai only the patch tool. A three-second cutoff targets the first proposed edit. Compare both heartbeat intervals between disabled controls, record whether the model finished and how many heartbeat comments Light emitted, and grade the next sdb answer. Repeat on stock after the broader client comparison.

```sh
python3 light/experiments/pmai_stream_cancel_benchmark.py /tmp/cancel-250.json --workspace-root /tmp/cancel-trials --heartbeat 250 --question sdb-count
python3 light/experiments/pmai_stream_cancel_benchmark.py /tmp/cancel-patch.json --workspace-root /tmp/cancel-trials --heartbeat 250 --timeout 3 --patch-ready
```
