# Humming gate/up tiles on the four MXFP8 target layers

The NVFP4 trial left the model’s MXFP8 experts on their original 8×128×128 tile. The real Pocket Mai decode trace contains ten target forwards with 48 layer visits per forward. Its 44 NVFP4 and four MXFP8 visits were identified by the Humming weight type and ordered projection shapes. Each visit used a stable pair of graph nodes across all ten steps. The four MXFP8 visits correspond to physical layers 20–23 of the pinned checkpoint. Their gate/up kernels ran for 27.02 ms in total, including 27.01 ms running alone, in 531.72 ms of GPU activity. A 3% reduction in those gate kernels alone would recover roughly 0.81 ms in this specific trace, assuming everything else stayed fixed. [Per-visit measurements](../results/sm110-expert-visits.json) · [Original real-agent capture](experiment-sm110-profile.md)

The trace also gives a reason to avoid specializing a hand-picked subset of NVFP4 layers at this stage. The slowest 11 of 44 NVFP4 gate/up visits in the first five steps captured 28.28% of the gate/up time in the remaining five steps. Eight of those eleven remained in the slowest quarter. Kernel launch geometry is fixed across the 44 nodes, so this trace cannot establish their actual number of distinct routed experts. The narrow and broad routes below are controlled inputs. [Profile reconstruction](../profile_expert_visits.py)

## Layer 20 on Thor

Time gate/up and down separately with the actual checkpoint weights and seeded BF16 inputs. Eight tokens each select eight experts. The narrow routing reached 16 distinct experts. The broad routing reached 52 for gate/up and 50 for down. Replay each candidate twelve times in a graph, rotating candidate order over nine rounds. The 8×128×128 candidate uses the exact stock block and warp shapes and serves as a timing control.

| Projection and pool | Stock median µs | 8×64×128 median µs | 8×128×64 median µs | Median within-round change, 8×64×128 / 8×128×64 |
| --- | ---: | ---: | ---: | ---: |
| Gate/up, narrow | 459.30 | 464.37 | 467.19 | −0.05% / +1.36% |
| Gate/up, broad | 1,519.03 | 1,142.20 | 1,121.93 | −2.71% / −2.62% |
| Down, narrow | 272.62 | 275.75 | 245.82 | +0.21% / +1.52% |
| Down, broad | 719.46 | 718.85 | 717.41 | −0.19% / −0.28% |

The independent medians present an apparent 25% broad-route gate gain. In the same rounds both alternatives took about 3% less time than stock. Stock itself fell from a median of 1,604.54 µs in the first four broad-route rounds to 1,148.48 µs in the last four. The duplicate stock-shape run had a within-round median gap of −1.95%. Use the paired timings and warmed reruns to choose a tile. The 8×64×128 tile retained the original reduction width and matched every BF16 output on all four checks. At K=64, 32 or 36 out of 147,456 gate elements changed and 23 or 20 down elements changed. [All rounds and element differences](../results/sm110-mxfp8-expert-tiles.json)

```sh
python3 light/experiments/check_expert_tiles.py /tmp/mxfp8-layer20.json --layer 20 --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195
python3 light/experiments/check_expert_tiles.py /tmp/mxfp8-warm.json --layer 20 --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 --warm-seconds 2 --rotate-offset 2
python3 light/experiments/check_expert_tiles.py /tmp/mxfp8-layer23.json --layer 23 --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 --warm-seconds 2 --rotate-offset 1 --seed 1713
```

## Warm repeat and held-out layer

Replay all four CUDA graphs for two seconds before timing each shape. Repeat layer 20 with the same inputs and a different measurement order, then use previously unmeasured layer 23, a new seed and a third order. Each percentage is the median of nine candidate/stock time ratios from the same round. A negative percentage means lower kernel time.

| Layer and routing | Stock gate/up µs | Duplicate stock shape | 8×64×128 gate/up | 8×128×64 gate/up |
| --- | ---: | ---: | ---: | ---: |
| 20, 16 experts | 349.62 | +2.84% | +2.15% | −0.21% |
| 20, 52 experts | 1,179.30 | −2.23% | −3.14% | +0.30% |
| 23, 16 experts | 359.73 | +0.08% | +0.22% | +2.18% |
| 23, 53 experts | 1,171.57 | −0.36% | +0.17% | −0.17% |

The broad-route speed gain for 8×64×128 on layer 20 disappeared on layer 23. That tile still matched stock element for element across all eight warmed projection/routing checks. For 8×128×64, 20–36 of 147,456 BF16 elements differed per check across the two layers. On the held-out broad down projection both candidates appeared about 2% faster, while the duplicate stock tile appeared 2.53% faster. Keep the stock MXFP8 tiles. The real Pocket Mai comparisons will measure whether either gate variant changes checked completions, factual answers or time to a passing patch. [Warmed layer 20](../results/sm110-mxfp8-expert-tiles-warm.json) · [Held-out layer 23](../results/sm110-mxfp8-expert-tiles-heldout.json)

## Pocket Mai comparison

Keep fixed seven, fixed 32K, stock NVFP4 and stock down projections. Compare the original MXFP8 tile with 8×64×128 on MXFP8 gate/up and with 8×128×64 on MXFP8 gate/up. Measure the nine checked requests, actual edits for three sdb and two acr bugs, the twelve expanded factual questions and four status reports. Record agreement with stock token IDs as well as time, accepted tokens, first-pass and reviewed success, wrong fields and omissions. A tiny timing difference on one projection and one layer is insufficient to recommend a deployment change. The matched real-client arms follow the already scheduled NVFP4 and vocabulary trials on the same Thor. [Shared workload commands](experiment-humming-k64.md#scheduled-pocket-mai-comparison)

The zero-ranked-row control that closes the code-shortlist sweep runs immediately before these two tiles. It uses stock MXFP8 and the same fixed 32K selector, seven proposals, checkout paths and fixture date. Its optional coverage count runs after the handler timer. Compare both whole-client time and handler time on calls with identical prompt IDs, output IDs and cache counts. [Control configuration](experiment-code-vocabulary.md#pocket-mai-comparison)

```sh
light/run-inkling-light.sh --sampler native --draft-metrics --mxfp8-expert-tiles n64k128/stock
light/run-inkling-light.sh --sampler native --draft-metrics --mxfp8-expert-tiles n128k64/stock
```

## First full-server measurements

The 8×64×128 gate/up tile preserved the exact token IDs and all 1,794 verifier blocks on the nine fixed requests. It ran at 52.22 mixed checked tok/s versus 52.02 on the immediately preceding stock launch (+0.39%). An earlier stock launch reached 52.36 with the same block counts. All 18 before/after samples per launch showed 1.575 GHz GPU and 4.266 GHz memory clocks. The temperature ranges were 77.31–83.41 °C stock and 77.34–83.44 °C on the candidate. Sampling those endpoints leaves room for timing variation within and between requests. The same-K real-client comparison is complete. [MXFP8 measurements](../results/native-mxfp8-gate-preserve-checked.json) · [Matched stock](../results/native-code-prior-stock-checked.json) · [Earlier stock](../results/native-tiles-stock-open-checked.json)

| Workload, 1,536 tokens each | Stock tok/s | 8×64×128 tok/s | Verifier blocks on both |
| --- | ---: | ---: | ---: |
| Code | 72.58 | 73.33 | 405 |
| Prose | 41.58 | 41.64 | 759 |
| Math | 50.41 | 50.53 | 630 |

All three sdb edits finished. Stock and 8×64×128 solved the same escaping repair and failed the same two other edits. Across all six attempts, every prompt, generated token sequence, cache count and submitted diff matched. The 41 provider calls emitted 18,470 tokens and took 272.87 s of handler time on stock versus 273.24 s on the candidate. Pocket Mai used 274.97 vs 275.17 CLI s. The less-than-one-percent difference on fixed prompts did not shorten these real edits. [Paired request ledger](../results/mxfp8-gate-preserve-agent-replay.json) · [Candidate diffs and project tests](../results/native-mxfp8-gate-preserve-patch.json)

The original ten-step decode profile puts the scale of a tile-only improvement in context. MXFP8 gate/up used 6.49, 5.95, 7.03 and 7.56 ms on layers 20 through 23, respectively. Together that is 27.02 ms across a 538.28 ms first-to-last GPU kernel span. Applying the best warmed layer-20 reduction (3.14%) to *all four* would save 0.85 ms even if every saved interval shortened the critical path. That corresponds to 0.16% more throughput over that trace. Applying it only to layer 20 gives 0.04%. This estimate assumes the same routing, kernel order and output sequence. [Per-layer measurements](../results/sm110-expert-visits.json) · [Decode timeline](../results/sm110-decode-kernel-profile.json)

### All five edits and 16 graded questions at 8×64×128

The entire real-client comparison matched on **132/132 provider calls across 29 attempts**. All 37,709 generated token IDs, rendered inputs, cache counts, visible answers and tool evidence agreed. Summed handler time was 594.71 s stock and 595.11 s with the tile. Across the five edit tasks the pair emitted 32,254 tokens each. The two supported completion reports described genuine fixes in each launch. Neither launch claimed a passing fix that failed its tests. [All paired calls](../results/mxfp8-gate-preserve-agent-replay.json) · [Reviewed edit grades](../results/native-edit-outcomes.json)

| Whole-client outcome | Stock MXFP8 | 8×64×128 gate/up |
| --- | ---: | ---: |
| First-pass / reviewed eventual fixes out of five | 1 / 2 | 1 / 2 |
| CLI s, including failed fixes | 510.39 | 510.45 |
| Seconds through independent edit tests | 521.18 | 520.83 |
| Edit output tok/CLI s | 63.20 | 63.19 |
| Strict factual questions passed out of 12 | 10 | 10 |
| Wrong / missing factual fields out of 44 | 1 / 4 | 1 / 4 |
| Wrong / missing test-status fields out of 16 | 0 / 1 | 0 / 1 |

**Keep stock over the 8×64×128 tile.** It produced the same answers on these cases without shortening real edits. Both launches also repeated the same false first diagnosis about generated-string capacity. The controlled builds establish that the allocation was already large enough. The second tile changes the reduction dimension to 64. [Factual answers](../results/native-mxfp8-gate-preserve-expanded-claims.json) · [Status answers](../results/native-mxfp8-gate-preserve-status.json) · [Builds testing the diagnosis](../results/sdb-escape-diagnosis.json)

### Shorter reduction dimension, 8×128×64

The second tile delivered **50.68 mixed checked tok/s**, down 2.58% from stock's 52.02. Code ran at 72.77 vs 72.58 tok/s with the same generated LRU implementation in all three repetitions. Prose needed 822 verifier blocks vs 759 and fell from 41.58 to 38.50 tok/s. Math used 621 vs 630 blocks and rose from 50.41 to 51.34 tok/s. All six prose and math outputs changed before the first message end. The stock prose answer ended after 430 tokens. The candidate was still writing at 512. The changed math answer omitted divisibility by 11 and 13 while justifying that 211 is prime. [Checked requests](../results/native-mxfp8-gate-k64-checked.json) · [First-message audit](experiment-natural-stopping.md) · [Math grades](../results/fixed-math-review.json)

On the three sdb edits, 8×128×64 produced an empty on-disk diff on all six attempts and solved 0/3 in 305.31 CLI s. Stock solved the escaping repair and used 274.97 s across the three tasks. The second tile's escaping repair correctly identified the double advance but described the zero-filled gap as uninitialized and ended by promising to apply a patch. The independent regression still failed. [Diffs, replies and tests](../results/native-mxfp8-gate-k64-patch.json) · [Executable diagnosis check](experiment-claim-audit.md#a-wrong-diagnosis-repeated-across-ten-launches)

The escaping repair first diverged on the **third provider call**. The rendered 7,735-token input and 7,040 cache hits matched. Stock emitted 352 tokens and the candidate 353. Both requested a grep. On the next call stock requested a patch, while the candidate requested another read. Stock eventually patched both exporters. The candidate used its remaining tools on reads. The 1,024/4,096 shortlist pair diverged one call later on this same repair. [Stock tool sequence](../results/native-code-prior-stock-patch.json) · [Candidate tool sequence](../results/native-mxfp8-gate-k64-patch.json) · [Shortlist comparison](experiment-shortlist-repair-replay.md)

Across both repositories the 8×128×64 tile solved **1/5** after independent tests and review, against **2/5** for stock. Both solved acr clone-depth on their first attempt in 14.62 and 14.54 CLI s, respectively. The candidate finished all five edits in 440.24 vs 510.39 CLI s, largely because it spent less time on the failed acr checkout-reuse task. It emitted 26,838 vs 32,254 tokens. Including failed work, the rate fell from 63.20 to 60.96 output tokens per CLI second and from 14.11 to 8.18 reviewed fixes per CLI hour on this workload. The candidate's one positive completion claim was supported by the diff and tests. [Reviewed edit ledger](../results/native-edit-outcomes.json) · [Independent acr tests](../results/native-mxfp8-gate-k64-acr.json)

Across all 29 Pocket Mai attempts, 108 provider calls at the start of the paired conversations had identical rendered inputs, outputs, request settings and cache counts. Their 14,516 tokens took 246.13 handler s on stock and 246.94 s on 8×128×64. Both configurations scored 39 correct, one wrong and four missing factual fields, passing 10/12. Both reported 33 for a negative-index lookup that returned 11. Both gave 15/16 correct test-status fields with one omission. **Keep the stock tile on layers 20–23.** One variant produced the same work at practically the same speed. The other lost a fix, with no gain in factual accuracy or same-request speed. [All three arms](../results/mxfp8-gate-comparison.json) · [Paired request traces](../results/mxfp8-gate-k64-agent-replay.json) · [Factual answers](../results/native-mxfp8-gate-k64-expanded-claims.json)
