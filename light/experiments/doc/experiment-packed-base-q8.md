# Packed Q8 base-projection layout sweep on Thor

The four-stage candidate matched the packed INT8 base logits and all seven dependent draft picks. Its isolated projection was faster in the first paired run and close to the controls on repeat. The seven-pick time improved in the first run and increased in the second. The measured candidate remains a test configuration in the checker. [Raw results](../results/packed-base-q8-thor.json) · [Packed kernel](../../../inkling_kernels/gemv_q8.py)

## Baseline and tuning

The baseline source is pinned at `52d0e286df74cb4ae56062ea91b3e25861341e24`. The workload has seven BF16 positions, 32,768 packed INT8 weight rows, width 2,304, FP32 scales and BF16 output without bias. Thor ran PyTorch 2.13.0+cu130 and Triton 3.7.1. The baseline uses 32 output columns, a 512-coefficient reduction tile, a 16-position MMA tile, four warps and three stages.

The first sweep kept the tiles fixed and varied two, four and eight warps across one to five stages. Every variant matched the seed-48121 tuning logits. Independent graph captures using the original configuration measured 307.056 and 338.056 µs, a wider spread than the promising changes.

The second sweep checked output tiles from 16 to 128 and reduction tiles of 256 or 512. The last sweep checked eight-position tiles and a transpose that put the eight-position dimension on the other side of the tensor-core dot. All returned the same tuning logits. Four stages with the stock tiles and four warps took 303.504 and 303.444 µs. The directly launched three-stage specialization took 305.936 and 305.088 µs. The four-stage cubin reserved 98,304 bytes of dynamic shared memory per CTA, compared with 65,536 for three stages. Static asynchronous-copy sites grew from 48 to 64. [Sweep samples and SASS metadata](../results/packed-base-q8-thor.json)

## Held-out comparison

The paired checks kept the three-stage packed fold and greedy selector fixed. They used the real packed base launcher as the baseline and a second capture of the exact same function as a control. The four-stage arm launched the same kernel with one changed compile option. Timings use 21 interleaved CUDA-event samples after ten warmups, with 16 base calls or eight full seven-pick sequences per graph. The seven-pick fixture computes the base once and feeds each selected ID into the next Markov step.

| Run | Measurement | Baseline, µs | Duplicate baseline, µs | Four stages, µs |
| --- | --- | ---: | ---: | ---: |
| First | Base projection | 317.270 | 314.138 | 303.740 |
| First | Base and seven dependent picks | 591.104 | 614.292 | 584.520 |
| Repeat | Base projection | 319.272 | 314.114 | 315.370 |
| Repeat | Base and seven dependent picks | 585.432 | 594.024 | 597.620 |

Both runs checked 1,032,199 BF16 values across seeds 48122, 48123 and 48124, a cancellation case and a partial column tile with strided activations and padded weight rows. Every value matched. Each run also produced identical seven-ID sequences in all three arms. The repeat leaves the synthetic seven-pick latency gain unresolved.

## Reproduction

From the repository root on Thor, use the checker with a Light-patched vLLM source directory for the dependent picks.

```sh
python light/experiments/check_q8_packed_base.py /tmp/packed-base-stages.json --sweep stages
python light/experiments/check_q8_packed_base.py /tmp/packed-base-tiles.json --sweep tiles
python light/experiments/check_q8_packed_base.py /tmp/packed-base-rows.json --sweep rows
python light/experiments/check_q8_packed_base.py /tmp/packed-base-paired.json \
  --vllm-source /path/to/Light-patched/vllm
```

## Pocket Mai comparison proposal

A live comparison remains unrun. A served candidate would use the serial packed 32K shortlist with greedy seven-position DSpark. Reuse the known sdb recursive-output filename task and its verified parent and upstream controls, with the same absolute workspace, model revision, client budgets and cache policy. Capture rendered inputs, output IDs and cache hits on both launches. Grade the resulting edits and compare time to a correct result. [Task provenance and matched-run setup](experiment-q8-single-row.md#pocket-mai-comparison) · [Independent grader](../pmai_repo_benchmark.py)
