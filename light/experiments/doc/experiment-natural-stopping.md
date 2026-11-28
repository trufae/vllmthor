# Fixed-length throughput and time to the end of a reply

The usual checked benchmark forces 512 generated tokens per request. It measures throughput at equal output length. A coding agent also cares when the model finishes its answer. One Inkling prose response ended its first message at token 431, leaving 81 more tokens in the fixed-length timing. Those extra tokens can change the output digest even when the first answer is identical.

## First-message comparison on saved runs

Compare each sequence against the same prompt and repetition from the fresh, seven-proposal stock launch. Hash the IDs before the first `<|end_message|>` (200010) or native EOS `<|content_model_end_sampling|>` (200006). Keep the original full digest, the kind of terminator and the number of tokens after it. If an older report retained only a digest, another recorded sequence with the same hash can recover the tokens. A different hash also proves the first messages differ whenever the known side used all 512 tokens without a terminator. In the remaining ambiguous cases the grader records an unknown. [Grader](../grade_response_boundaries.py) · [28-launch audit](../results/fixed-response-boundaries.json)

| Candidate vs stock | Full 512-token matches | Through first-message boundary | What changed |
| --- | ---: | ---: | --- |
| Code-ranked shortlist, 256, 1,024 or 4,096 rows | 9/9 each | 9/9 each | Same fixed-prompt answers at every size. The 4,096-row real repair still failed. |
| Adaptive four/seven, eight-block window | 1/9 | 4 same, 5 different | All three prose replies matched stock through 430 tokens. Only the forced tail differed. Three math and two code replies differed within the first answer. |
| MXFP8 gate/up 8×64×128 | 9/9 | 9/9 | All 132 real Pocket Mai provider requests also matched stock token for token. |
| MXFP8 gate/up 8×128×64 | 3/9 | 3 same, 6 different | Code matched. All three prose replies reached the cap without a message end. All three math replies took a different path. |

The stock code and math replies both used all 512 tokens without a message end. The LRU code passed the executable checks. The math reply gave correct numerical examples but left the requested alternative proofs unfinished. The changed 8×128×64 math reply used an incomplete primality check for 211. These grades distinguish textual differences that matter to the user from differences after a reply has finished. [Code grades](../results/fixed-code-semantics.json) · [Math reviews](../results/fixed-math-review.json) · [Real Pocket Mai comparison](../results/mxfp8-gate-preserve-agent-replay.json)

## Native EOS timing

Run the same saved prompt IDs with `--natural-stop` to allow the raw inference endpoint to stop at native EOS. The flag preserves the 512-token maximum and records actual output length, finish reason, HTTP wall seconds and output tokens per second on every repetition. The chat path supplies the end-message token when generating a direct text reply. With tools available in automatic mode, serial generation ends early when a tool-call envelope closes. An ordinary text reply on that automatic route can continue until native EOS or the length cap. Compare real CLI and request-handler times on independently graded tasks for the user-facing result. The fixed-length timing cannot recover elapsed time at an earlier message boundary. [Chat generation and stopping rules](../../chat.py)

The completed 8×128×64 run reached the length cap on 9/9 requests. All nine output sequences matched its forced-length run. Allowing native EOS gave 50.60 vs 50.68 checked tok/s. The median HTTP times were 7.06 s for code, 13.35 s for prose and 9.96 s for math. This tile gains no earlier termination on these prompts. The stock and 1,024-row comparisons below used the same stopping rule. [Natural-stop timings](../results/natural-stop-mxfp8-k64.json) · [Forced-length timings](../results/native-mxfp8-gate-k64-checked.json)

In the opening stock run, the three prose replies each ended at **432 tokens**. The 430 text tokens, message end and native EOS exactly matched the corresponding forced prefix. Median prose HTTP latency was **10.64 s** with natural stopping and **12.31 s** in the earlier forced-length stock launch. The MXFP8 candidate needed 13.35 s to reach its cap on prose, 25.5% longer than natural stock. Code and math still reached 512 on stock. Across all nine stock requests, natural generation used 4,368 tokens in 83.20 s (52.50 tok/s). The earlier 512-token replay used 4,608 tokens in 88.57 s (52.02 tok/s). [Natural stock](../results/natural-stop-heldout-stock-open.json) · [Forced stock](../results/native-code-prior-stock-checked.json)

At 1,024 ranked rows all nine naturally stopped outputs matched opening stock token for token. The candidate delivered the same 4,368 tokens in **76.57 s at 57.05 tok/s**, up 8.67% over opening stock. Median code, prose and math HTTP times were 5.70, 10.49 and 9.33 s. The two real held-out edits took longer in total and each configuration produced one reviewed fix. [Natural 1,024-row timing](../results/natural-stop-heldout-1024.json) · [Real edit grades](experiment-shortlist-heldout-edits.md)

```sh
python3 light/experiments/grade_response_boundaries.py /tmp/first-message.json \
  --control light/experiments/results/native-code-prior-stock-checked.json light/experiments/results/native-*-checked.json
python3 light/experiments/benchmark.py /tmp/natural-stop.json --engine light --checked-only \
  --unchecked 0 --tokens 512 --repeats 3 --prompt-file light/experiments/results/checked-512.json --natural-stop
```

The scheduled comparisons use 8×128×64, fresh stock, 1,024 ranked rows and closing stock. Each configuration receives one warm-up per prompt followed by three timed repetitions. [Real edits paired with the shortlist runs](experiment-shortlist-heldout-edits.md)

Closing stock reproduced every opening token, finish reason and output length. It took 83.98 s for 4,368 tokens (52.01 tok/s). The 1,024-row shortlist was 8.67% faster in tok/s than opening stock and 9.68% faster than closing stock. Most of the time saved came from code: median response time was 5.70 s, versus 7.01 and 7.10 s. Median prose time changed only from 10.64–10.72 to 10.49 s. This establishes a throughput gain at matched natural lengths on these three prompts. Both stock controls still finished the two real repository edits sooner. [Closing control](../results/natural-stop-heldout-stock-close.json) · [Held-out edit comparison](experiment-shortlist-heldout-edits.md)
