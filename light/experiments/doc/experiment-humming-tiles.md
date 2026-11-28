# Tuning the NVFP4 expert projections on Thor

The real Pocket Mai decode trace spent 206.40 ms of a 531.72 ms GPU-busy interval in Humming expert projections running alone. Test the gate/up projection (`w13`) and down projection (`w2`) independently. The stock tile is 8×256×64 in M, N and K. All variants keep eight-row routing alignment and the existing accumulation policy. The experimental schedule applies only to small batches on NVFP4 layers. [Decode trace](experiment-sm110-profile.md) · [Schedules](../runtime/kernels/expert_tiles.py)

## Layer microbenchmark

On the actual first layer of checkpoint `c9d0283`, eight input tokens each select eight experts. A narrow pool reached 16 distinct experts in both projections. A broad pool reached 52 for gate/up and 50 for down. These are seeded synthetic routes. Each cell is the median in microseconds over nine rotated batches of twelve CUDA graph replays. Lower is faster. [Benchmark](../check_expert_tiles.py) · [Raw timings and BF16 differences](../results/sm110-expert-tiles.json)

| Projection and pool | Stock | 8×128×128 | 8×128×64 | 8×64×128 |
| --- | ---: | ---: | ---: | ---: |
| Gate/up, narrow | 258.48 | 260.11 | 259.12 | **252.05** |
| Gate/up, broad | 858.51 | 816.34 | 845.27 | **815.58** |
| Down, narrow | 148.89 | **147.77** | 152.02 | 157.70 |
| Down, broad | 402.49 | 405.64 | **396.00** | 399.04 |

The 8×64×128 gate/up tile reduced time by 2.5% on narrow routes and 5.0% on broad routes. Every alternative down tile regressed on at least one distribution. With K=128, gate/up changed 27 or 31 of 147,456 BF16 elements and down changed 12 or 13, depending on routing. The largest absolute difference was 0.0078125. With K=64 every measured result matched stock exactly. Greedy target choices can change at close logits, so each end-to-end arm compares output IDs and tests the actual patches.

## Agent comparison

Compare stock/stock, 8×128×128 on both projections, and 8×64×128 on gate/up with stock down. The tuned pair minimizes the geometric mean of the two time ratios for each projection. The two initial server measurements follow below. Use a fresh fixed seven-proposal server for each, warm the same nine checked requests, reproduce the three sdb bugs and grade the four repository questions. Record time including failed edits, observed unsupported claims, patch passes and verified tok/s. The synthetic timing result alone does not justify changing the shipping tile. [Shared control and workload commands](experiment-verified-vocabulary.md)

```sh
docker exec inkling-light python3 /work/light/experiments/check_expert_tiles.py /tmp/tiles.json
light/run-inkling-light.sh --sampler native --draft-metrics --expert-tiles n64k128/stock
```

## Common 8×128×128 tile on both projections

The first full server produced **50.66 checked tok/s** versus **50.35** for the opening stock control. Across nine requests it needed 1,833 target verification blocks versus 1,794 for stock. **All nine fixed-prompt output digests changed.** The isolated BF16 differences propagate to greedy decisions on this workload. The 0.6% throughput difference includes the different token sequences. [Fixed prompts and counters](../results/native-tiles-initial-checked.json) · [Stock control](../results/native-fixed32-checked.json)

| Pocket Mai outcome | Stock | Common tile |
| --- | ---: | ---: |
| Initially passing sdb patches | 0/3 | 1/3 |
| Eventually passing sdb patches | 1/3 | 1/3 |
| Total patch seconds, including failures | 317.37 | 261.09 |
| Correct / wrong / omitted factual fields | 14 / 0 / 0 | 14 / 0 / 0 |
| Four factual tasks, seconds | 21.36 | 19.85 |

The common tile solved generated escaping on the first attempt in 52.57 s, with a working on-disk diff and an empty final answer. On recursive output, its first diff failed to compile. The repair fixed the declaration but still failed the public filename check. Terminal flags took 179.83 s and produced no change. Stock solved a different bug, so the table supplies no paired time to the same successful patch. Keep the stock schedule for now. The gate/up-only comparison remains scheduled. [Agent transcripts and independent tests](../results/native-tiles-initial-patch.json) · [Factual grades](../results/native-tiles-initial-claims.json)

## Gate/up-only tuning

Using the 8×64×128 gate/up tile and stock down projection reached **53.61 checked tok/s**, 6.5% above the opening stock control and 5.8% above the common-tile arm. Code, prose and math reached 73.89, 41.20 and 55.10 tok/s. All nine output digests differed from stock. The target used 1,743 verification blocks and accepted 1.65 draft IDs per block. The different greedy sequences affect the timing. [Tuned fixed-prompt records](../results/native-tiles-tuned-checked.json)

| Pocket Mai outcome | Stock | Common tile | Gate/up only |
| --- | ---: | ---: | ---: |
| First-pass sdb patches | 0/3 | 1/3 | 1/3 |
| Eventually passing sdb patches | 1/3 | 1/3 | 2/3 |
| Total patch seconds, including failures | 317.37 | 261.09 | 253.24 |
| Correct / wrong / omitted factual fields | 14 / 0 / 0 | 14 / 0 / 0 | 14 / 0 / 0 |
| Four factual tasks, seconds | 21.36 | 19.85 | 23.53 |

The tuned tile solved recursive filenames on the first attempt in 23.82 s including reproduction. It solved escaping on repair in 64.17 s. On escaping its first answer blamed an overflow and disabled space escaping. Its repair fixed the extra increment after an escaped character and passed both compiled tests. The terminal-flag repair said it could not use the editing tool. The tool schema included `files_patch` and the transcript records only a read on that turn. The observed failure was a missing edit. Replicate on another checkout before promoting this tile. The seven-proposal rolling-vocabulary arm separately solved the same two patches in 180.16 s across all three cases. Combining these two changes will require its own matched arm. [Tuned patches and tools](../results/native-tiles-tuned-patch.json) · [Tuned factual answers](../results/native-tiles-tuned-claims.json) · [Rolling candidate](experiment-verified-vocabulary.md)

The two alternative tile settings produced different code-token digests from stock. Their recovered LRU implementations each passed the same 900 independently checked cache operations as stock. The generated tests and explanation were cut short by the fixed output budget. This gives a behavioral check on one code prompt alongside the independently executed sdb fixes. [Per-digest code grades](../results/fixed-code-semantics.json)

The tuned tile first diverged from stock after 101 identical code tokens, 99 prose tokens and two math tokens. A matched follow-up retains the stock K reduction width while changing the output tile. [K=64 comparison and first-difference measurements](experiment-humming-k64.md)

Reviewing the saved recursive-filename edit found space for two suffix characters and no space for the terminator. The repair passed the ordinary tests. Excluding this edit gives **1/3** for tuned Humming and **1/3** for the original stock control. The 53.61 checked tok/s measurement and the independently passing escaping fix stand. The repeat now checks the resulting diff as well as the executed tests. [Reviewed hashes and comparison](experiment-patch-readback.md)

## Repeated stock control

Each column contains three measured 512-token completions per prompt after a warm-up request. Rates divide total output tokens by the sum of request times.

| Checked tok/s | Original stock | Repeated stock | First K=128 gate/up |
| --- | ---: | ---: | ---: |
| Code | 65.46 | 73.42 | 73.89 |
| Prose | 41.21 | 41.80 | 41.20 |
| Math | 49.88 | 50.63 | 55.10 |
| All 4,608 tokens | 50.35 | 52.36 | 53.61 |

Stock improved 4.0% across launches with nine identical output digests and exactly the same verification block counts on code (405), prose (759) and math (630). The three original code runs rose from 61.31 to 64.28 to 71.65 tok/s. The repeated stock runs ranged from 73.31 to 73.55. Neither stock run recorded clock or temperature history. The tuned tile's apparent advantage falls from 6.5% to 2.4% against the newer control and to 0.6% on code. Its math output diverges on token three, so the remaining math speed difference includes a change in generated work. Compare the repeat, the K=64 tiles and the closing stock run before choosing a schedule. [Original stock](../results/native-fixed32-checked.json) · [Repeated stock](../results/native-tiles-stock-open-checked.json) · [First tuned tile](../results/native-tiles-tuned-checked.json)

For subsequent local fixed-prompt runs the harness records the exposed GPU core clock, memory-controller clock and GPU temperature immediately before and after each timed request. Values use Hz and millidegrees Celsius. The endpoints can reveal a difference between runs. They cannot recover clock changes inside a request or explain the original runs retrospectively. [Replay harness](../benchmark.py)

Pocket Mai solved **1/3 sdb fixes** on the new stock launch. The escaping repair passed after 95.61 s. The original stock launch solved the filename task instead, also reaching 1/3. The tuned tile solved escaping after 64.17 s and retained 1/3 after filename review. Across all three tasks the newer stock launch took 282.51 s, versus 317.37 s for original stock and 253.24 s for the first tuned tile. The newer stock client emitted 18,470 provider output tokens at 67.19 tok/s of CLI time. The first tuned client emitted 13,878 at 56.37 tok/s. This separates shorter edits from faster decoding. The two stock launches used different checkout paths. [New stock edits and public/held-out tests](../results/native-tiles-stock-open-patch.json) · [Tuned edits](../results/native-tiles-tuned-patch.json)

The newer stock run answered the four declaration questions in 21.35 s with 14/14 fields correct. On the four test-status reports, it returned 15/16 fields correctly in 14.48 s, with one omission and zero contradictions. It omitted whether the recursive repair changed the working tree. [Repository answers](../results/native-tiles-stock-open-claims.json) · [Test-status answers](../results/native-tiles-stock-open-status.json)

The new stock server solved **1/2 acr fixes** in 274.41 CLI seconds. Clone-depth passed on the first attempt in 14.91 s. Both checkout-reuse attempts ended with empty replies and no change, consuming 15,155 output tokens in 259.50 s. On the expanded factual questions, stock passed **10/12** in 57.65 s. Across 44 fields it supplied 39 correct values, one wrong value and four omissions. It predicted 33 for the numeric array accessor that returned 11 and requested more source on the four stack fields. [acr edits and checks](../results/native-tiles-stock-open-acr.json) · [Expanded answers](../results/native-tiles-stock-open-expanded-claims.json)

### Controlling the order of fixed prompts

Code ran first in every original replay and showed the largest variation between the two stock launches. Repeat the nine measured requests with code last on both the repeated stock server and the 8×64×128 gate/up repeat. Both measurements follow the same Pocket Mai sdb, acr, declaration, status and behavior suites. Keep the per-prompt warm-up and compare output digests, verifier blocks, total and per-prompt tok/s, and host sensor endpoints. The first and second replay also differ in previous server use. The comparison measures order and warm-server effects together.

```sh
python3 light/experiments/benchmark.py /tmp/humming-reverse.json --engine light --checked-only --unchecked 0 --tokens 512 --repeats 3 --prompt-file light/experiments/results/checked-512.json --prompt-order math prose code
```

The repeated stock server delivered **52.61 checked tok/s** in reverse order, versus 52.36 before the agent tasks (+0.47%). Code moved from 73.42 to 73.59 tok/s, prose from 41.80 to 42.03 and math from 50.63 to 50.90. All nine outputs and per-prompt block counts matched. Across the 18 sensor readings the GPU core reported 1.575 GHz and the memory controller 4.266 GHz. GPU temperature ranged from 85.687 to 86.218 °C. Code matched its earlier speed on this launch even when run last. The original 65.46 tok/s code result came from a different launch without sensor readings. [Reversed order and endpoint readings](../results/humming-stock-open-reverse-order.json) · [Same server, code first](../results/native-tiles-stock-open-checked.json)

### Repeated K=128 gate/up tile

On a fresh launch with the original code/prose/math order, the tuned tile reached **53.29 checked tok/s** against 52.36 on the paired stock server. It reproduced all nine of its own earlier output digests and all three verifier block counts. All nine still differed from stock.

| Same-order checked replay | Repeated stock tok/s | Repeated tile tok/s | Change | Stock / tile verifier blocks |
| --- | ---: | ---: | ---: | ---: |
| Code | 73.42 | 73.53 | +0.15% | 405 / 399 |
| Prose | 41.80 | 40.87 | −2.24% | 759 / 771 |
| Math | 50.63 | 54.86 | +8.36% | 630 / 573 |
| All 4,608 tokens | 52.36 | 53.29 | +1.77% | 1,794 / 1,743 |

Most of the aggregate gain came from math, where the two token sequences diverge after the first two tokens and the tuned run used 57 fewer verification blocks. Code gained 0.11 tok/s. There is little measured code throughput to trade for numerical differences in this tile. The K=64 gate/up trial is the next direct kernel comparison. [Repeated K=128 requests and sensors](../results/native-tiles-tuned-repeat-checked.json) · [Same-order stock requests](../results/native-tiles-stock-open-checked.json)

The same-path Pocket Mai replication solved **0/3 sdb tasks in 312.42 s**. Paired stock solved 1/3 in 282.51 s. The tuned client emitted 18,334 provider tokens at 60.02 per CLI second, against stock’s 18,470 at 67.19. Filename construction took 46.13 s and produced no edit. Terminal flags took 219.55 s and repaired the public version check, while the upstream missing-argument check still failed. Generated escaping took 46.74 s. Its final reply explicitly said it had fixed both source files. The submitted diff changed only `src/tool.c` and the upstream comma-key check failed. This is one contradicted completion claim in five attempts, including two empty replies. The first K=128 launch had one reviewed sdb success, so an increase in patch success has failed to replicate. Keep the stock tile for coding. [Matched K=128 transcripts, source diffs and checks](../results/native-tiles-tuned-repeat-patch.json) · [Paired stock](../results/native-tiles-stock-open-patch.json)

On acr, the matched K=128 and stock arms both passed clone depth on the first attempt and failed checkout reuse. The successful task took 9.67 versus 14.91 CLI seconds. Across both tasks K=128 took 185.47 versus 274.41 s and emitted 11,739 versus 16,146 provider tokens, at 63.29 versus 58.84 per CLI second. On checkout reuse the K=128 client spent all five tool calls reading and searching before saying it could not apply a patch. The tool was offered at the start. Pocket Mai gives the model a final answer turn without tools after it exhausts its allowance. The repair also left the file unchanged. Distinguish exhaustion of the call budget from a missing edit tool in the deployment. [K=128 acr runs](../results/native-tiles-tuned-repeat-acr.json) · [Matched stock](../results/native-tiles-stock-open-acr.json)

Both arms completed 10/12 expanded factual questions. K=128 supplied 38 correct values, two wrong and four missing in 58.57 s. Stock supplied 39 correct, one wrong and four missing in 57.65 s. Both predicted 33 for the numeric accessor that returns 11. K=128 also put literal quotation marks around the string value. Both omitted the four unanswered stack fields. They each returned all 14 declaration fields correctly and 15/16 test-status fields, with one omission. [Expanded K=128 answers](../results/native-tiles-tuned-repeat-expanded-claims.json) · [Expanded stock answers](../results/native-tiles-stock-open-expanded-claims.json) · [K=128 status](../results/native-tiles-tuned-repeat-status.json)

In the warmed reverse-order comparison the K=128 tile reached 53.35 versus 52.61 checked tok/s (+1.41%). Code reached 73.63 versus 73.59 (+0.05%), prose 40.98 versus 42.03 (−2.49%) and math 54.79 versus 50.90 (+7.65%). Both presentation orders show essentially the same code throughput on these launches. [K=128 reversal](../results/humming-tuned-repeat-reverse-order.json) · [Stock reversal](../results/humming-stock-open-reverse-order.json)

The stock and K=128 sdb opening prompts matched on all three bugs. On the filename fix the first four model requests had the same method, finish reason, and prompt, output and reasoning token counts. The fifth requested a different search. On acr, only the clone-depth opening prompt matched. The checkout-reuse fixture printed different Git hashes in the opening diagnostic and different wall times on repair. The 88.94 s difference in total acr time includes this input difference. Fresh stock and K=128 reruns use stable diagnostics. [Matched request and tool evidence](../results/humming-k128-agent-replay.json) · [Reproducible fixture](experiment-pmai-workspace.md#reproducible-acr-diagnostics)

The fresh, fixed-fixture comparison reproduced 1/2 acr fixes in each arm. Stock finished in 113.00 CLI s with 6,752 tokens. K=128 took 133.56 s with 8,121. Both claimed their checkout-reuse repairs handled a changed pin, and both public tests found the previous revision. All three user prompts matched. The earlier 88.94 s advantage for K=128 reversed to a 20.56 s disadvantage. Keep the stock tile. [Fresh stock and K=128 results](experiment-pmai-workspace.md#stock-and-k128-with-the-fixed-fixture)
