# Humming gate/up tiles at source-verification lengths

Two warm, matched scores of a real acr edit gave the same 96 verified tokens and used 100 uncached input rows. The NVFP4 gate/up projection ran alone for 52.02 and 49.58 ms, while *all* pre-submission GPU idle time was 3.12 and 2.91 ms. Earlier Light Humming tile trials changed at most 64 routed rows and covered eight input tokens. The source score presents a different shape. [Matched real requests](experiment-source-launch-gaps.md#matched-live-replays) · [Eight-token trial](experiment-humming-tiles.md)

Compare the stock gate/up tile with 8×128×128, 8×128×64 and 8×64×128 on the checkpoint weight. Use 100 tokens, eight routes per token, and narrow and broad expert pools. Rotate graph replay order against stock. Repeat with a different starting order before testing layer 1 at 124 tokens. Hold FP32 accumulation and expert routing fixed. Record finite outputs, differing elements, maximum absolute error and per-distribution paired timing. These microbenchmarks use synthetic routes. A deployment choice also needs the real full-script and exact-file Pocket Mai comparisons.

```sh
python3 light/experiments/check_expert_tiles.py /tmp/source-gate.json --layer 0 --tokens 100 --projection w13 --warm-seconds 1
python3 light/experiments/check_expert_tiles.py /tmp/source-gate-transfer.json --layer 1 --tokens 124 --projection w13 --warm-seconds 1 --rotate-offset 1
```

## Checkpoint microbenchmarks on Thor

The 8×128×64 tile reproduced every stock output element at both 100-token routing distributions. It took 7.06–7.12% longer over the 16-expert pool and 1.24–6.70% less time over 128 experts in the paired batches. The two K=128 candidates each changed 334 of 1,843,200 values at 16 experts and 303 at 128 experts. Their maximum absolute difference was 0.015625. All outputs were finite. These counts concern one projection on synthetic activations. [Layer 0](../results/sm110-source-gate-tuning.json) · [Rotated repeat](../results/sm110-source-gate-repeat.json)

| Layer, tokens, routes | Expert pool | Stock µs | 8×128×128 µs | 8×128×64 µs | 8×64×128 µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0, 100, 800 | 16 | 715.6 | 722.4 | 766.7 | 778.0 |
| 0, 100, 800 | 128 | 1,555.2 | 1,568.4 | 1,525.2 | 1,536.9 |
| 0, 100, 800, rotated | 16 | 716.1 | 722.1 | 766.6 | 778.1 |
| 0, 100, 800, rotated | 128 | 1,629.1 | 1,627.5 | 1,519.9 | 1,547.1 |

At layer 1 and 124 tokens (992 routes), stock used a 16×256×64 block. All candidates fell back to that same stock tile, produced identical outputs and had paired median timing changes between −1.15% and +0.51%. This checks fallback behavior. [Effective block shapes and rotated timings](../results/sm110-source-gate-transfer.json)

The live follow-up uses `--source-gate-tile n128k64` for NVFP4 gate/up with exactly 800 expected local routes and an existing eight-row tile. It applies equally to an ordinary prefill of that shape. Each fresh launch runs a real acr full-script generation with project tests and two exact-file 84-section TOML edits through Pocket Mai. The sequence is stock, candidate, stock. A separate Nsight replay checks actual kernel dispatch on the recorded source score. The shipping setting is stock.

## Stock, 8×128×64 and stock on real complete-file replies

**Keep stock.** Each launch produced the same rendered and generated token IDs on every request, identical KV-cache counts, two strict passes across the three tasks after the allowed acr repair, and 9,033 output tokens. The candidate finished in 83.59 CLI seconds. The two controls took 83.62 and 82.60. The measured end-to-end change falls inside the control spread. [Per-request IDs, extracted-code grades and costs](../results/source-gate-live-comparison.json) · [Grader](../grade_complete_reads.py)

| Fresh launch | acr first + repair CLI s | TOML first / second CLI s | Output tok/CLI s for all tasks | Wrong factual claims about reads |
| --- | --- | --- | ---: | ---: |
| Stock opening | 18.54 + 41.71 | 12.15 / 11.21 | 108.03 | 1 |
| 8×128×64 | 18.60 + 41.74 | 12.01 / 11.24 | 108.07 | 1 |
| Stock closing | 18.35 + 41.24 | 11.90 / 11.10 | 109.36 | 1 |

Each first acr reply included an explanation before the correct script. The strict prescribed envelope rejected it. Independently extracting the single block from all six acr replies produced the same script hash, and that script passed both project checks. Each first TOML answer passed exactly. Each second TOML answer gave the correct 84 sections in its code block while falsely claiming the read exceeded 32,768 bytes and that a tail was missing. The fixture is 3,460 bytes. This error repeats with both tiles and materially changes the strict grade. A separate [Pocket Mai read receipt trial](experiment-pmai-read-eof.md) tests making EOF explicit. [Stock opening acr](../results/source-gate-stock-open-acr.json) · [Candidate acr](../results/source-gate-n128k64-acr.json) · [Stock closing TOML](../results/source-gate-stock-close-toml.json)

## Effective dispatch on the real edit

Nsight confirmed that all 44 NVFP4 gate/up launches switched from the 8×256×64 block to the 8×128×64 block in each scored range. The four MXFP8 gate/up launches kept their stock block. Both captures scored the same 4,420-token prefix and 96-token proposal, with 4,416 cached tokens, identical target leaders and 96 accepted tokens. Each score issued 1,281 kernel launches. Gate/up time below counts only intervals when that kernel ran alone. [Matched dispatch, digests and timings](../results/sm110-source-gate-profile-comparison.json) · [Comparison script](../compare_source_gate_profiles.py)

| Score of the acr span | Stock gate/up ms | Candidate gate/up ms | Stock score ms | Candidate score ms |
| --- | ---: | ---: | ---: | ---: |
| Original | 48.91 | 51.63 | 155.00 | 163.68 |
| Warm repeat 1 | 52.02 | 53.40 | 143.81 | 144.08 |
| Warm repeat 2 | 49.58 | 53.48 | 143.60 | 143.14 |

Keep the stock tile. The candidate's gate/up time increased on both warm replays. Whole-score time moved by less than 0.5 ms in either direction, consistent with the overlapping end-to-end Pocket Mai times above. In both profiled runs the first script failed the required output format and the repair passed both independent project checks. This capture covers one real source span. [Stock client and tests](../results/sm110-profile-copy-repeat-acr.json) · [Candidate client and tests](../results/sm110-profile-copy-repeat-tile-acr.json)
