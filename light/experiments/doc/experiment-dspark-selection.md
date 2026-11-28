# Fused greedy selection on Thor

**Decision.** Keep stock selection and seven proposals as the defaults. The fused Light kernel nearly halved selection time on Thor. It saved 17.6 µs per seven-pick block. On the deployed engine, fused selection reached 52.94 checked tok/s versus 53.11 for matched stock, with the same output IDs in all nine runs. [Kernel](../runtime/kernels/selection.py) · [Draft integration](../../verified_vocab.py) · [Raw GPU measurements](../results/selection-thor.json)

## Fusing selection

The candidate computes BF16-rounded addition and softcapping, finds the first maximum within each tile, then reduces the tile winners and returns the mapped target ID. This takes two launches per position. The stock 32K path uses four for softcap, partial and final argmax, and ID lookup. Both use the same shortlist and teacher. [Triton implementation](../runtime/kernels/selection.py) · [GPU benchmark](../check_selection.py)

| GPU work for one seven-proposal block | Median µs, repeat run |
| --- | ---: |
| Stock selection, complete | 37.41 |
| Stock softcap / argmax / ID lookup timed separately | 9.64 / 17.97 / 10.34 |
| Fused selection, 128 / 256 / 512 / 1,024 / 2,048 rows per tile | 24.99 / 20.09 / **19.79** / 21.18 / 23.36 |
| INT8 base projection, seven rows together | 293.18 |
| INT8 folded Markov bias, seven separate calls | 164.42 |

Thor ran in MAXN with CUDA 13.0, host Torch 2.13.0+cu130 and Triton 3.7.1. The stock reference used the upstream kernel sources recorded in the raw results. Each median uses 21 shuffled CUDA-event samples on replayed graphs with seeded synthetic inputs. Each graph contains 16 copies for selection and four for projections. The first sweep also favored tile 512, at 19.80 µs versus 37.27 µs stock. Each sweep checked 400 winning IDs, including BF16 saturation and near ties, NaNs, infinities, strided rows, partial tiles and changed inputs and ID maps during replay. A separate hook check changed the real shortlist packing between graph replays on a model stub and recovered the expected three target IDs in stock, fused and audit modes. [Both sweeps and individual samples](../results/selection-thor.json)

**Stock end-to-end control.** At checkpoint `c9d0283`, the 32K greedy profile produced 4,608 checked output tokens at **52.73 tok/s** across code, prose and math. Each fixed-ID prompt ran three times after a warmup, 512 tokens each with identical output IDs across its repeats. This rate includes prefill and HTTP time. As a scale estimate, even at one draft block per output token, a saving of 17.6 µs per block would recover about 9 ms per 512 tokens if it translated directly to wall time. [Raw checked IDs and timings](../results/selection-checked-stock.json)

| Stock Pocket Mai 1.16.4, real sdb task | Independent grading | Provider output tokens | Wall time including diagnostic and grading | Output / wall time |
| --- | --- | ---: | ---: | ---: |
| Recursive output filenames | Passed after one repair | 2,791 | 46.85 s | 59.6 tok/s |
| Terminal flags | Failed, repair reached 180 s timeout | 12,851 recorded | 221.33 s | 58.1 tok/s |

The runner reproduced the failures on each parent and checked the upstream fixes. The initial stock service was already warm. A later matched seven-proposal run compared both selectors through the same fixed-ID replay and Pocket Mai harness with native metrics enabled. Stock reached 53.11 checked tok/s and fused reached 52.94 (−0.33%); all 4,608 output tokens matched. The earlier stock control reached 52.73. The measured kernel saving is smaller than the variation across these end-to-end controls. [Initial stock task grades](../results/selection-sdb-stock.json) · [Matched stock throughput](../results/draft-depth-7-matched-checked.json) · [Fused throughput](../results/selection-checked-fused.json)

On the real Pocket Mai tasks, both selectors fixed recursive output filenames after one repair. Stock took 55.19 s for 3,876 provider output tokens and fused took 55.40 s for 3,928. A separate audit followed stock tokens on the recursive task and compared **4,823 live draft selections with zero mismatches**. Both timing profiles failed terminal flags. Stock took 164.27 s for 9,382 output tokens and fused took 198.70 s for 12,151. Keep stock as the coding default. [Fused patches and independent tests](../results/selection-sdb-fused.json) · [Real-logit audit](../results/selection-sdb-audit.json) · [Matched stock patches and tests](../results/draft-depth-7-matched-sdb.json)

## Reproduction

Run the selection checker inside the patched image. For the end-to-end comparison start a fresh seven-proposal server for each selection mode with metrics enabled and the same warmup. The audit compares stock and fused on the same logits and follows the stock token IDs. Time stock and fused separately. [Server flags](../../server.py)

```sh
python3 /work/light/experiments/check_selection.py /tmp/selection-gpu.json
```

```sh
selector=fused
light/run-inkling-light.sh --draft-depth 7 --draft-selection "$selector" --draft-metrics
```

From the host, give each profile its own output paths.

```sh
python3 light/experiments/benchmark.py "/tmp/checked-$selector.json" --engine light --checked-only --unchecked 0 \
  --tokens 512 --repeats 3 --prompt-file light/experiments/results/checked-512.json
python3 light/experiments/pmai_repo_benchmark.py "/tmp/sdb-$selector.json" --repo /path/to/sdb \
  --diagnose-first --tasks recursive_output terminal_flags
```
