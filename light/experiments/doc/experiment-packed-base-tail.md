# A 256-coefficient tail for the packed INT8 base projection

**Rejected for deployment.** The four-stage padded control was faster on the isolated projection in both initial paired runs. The full seven-pick chain alternated between a small gain and a regression. The best transposed tail's chain gain was within stock capture variation. The explicit tail kept the tested BF16 logits and draft IDs exact. The checker and raw runs are retained for future reference. [Raw results](../results/packed-base-tail-thor.json)

## Baseline and tuning

The control is `ad08f9f29bc0020995ea8f903c33b9e853b76c53`. Its base projection processes seven BF16 positions against 32,768 INT8 weight rows with width 2,304 and FP32 row scales. Each CTA uses a 16-position by 32-output tensor-core tile, four warps, and three pipeline stages. Its loop issues five 512-coefficient dots. The last dot receives zero for the final 256 coefficient slots. The existing load masks already exclude those slots from the logical weight reads. Both versions read 72 MiB of weights at this shape. [GPU kernel](../../../inkling_kernels/gemv_q8.py)

The prototype carries the FP32 accumulator through four 512-coefficient tiles and an explicit 256-coefficient dot. The 42-layout sweep also tested two and four warps, two to four pipeline stages, 32 or 64 output rows, and a transposed dot with an eight-position tile. The first pass had substantial baseline capture variation, and the transposed prototypes hit an accumulator-shape error in the benchmark helper. After fixing the helper, all 42 layouts compiled and the repeated sweep put the four-stage normal and transposed tails ahead of the three-stage tails. The matched comparison kept both along with padded controls at three and four stages. The padded controls use the same fixed coefficient bound as the prototype. [Sweep matrices and raw samples](../results/packed-base-tail-thor.json)

The three-stage SASS has 32 HMMA sites in the 512-coefficient loop. The explicit tail has the same loop body plus 16 sites for the 256-coefficient dot. Its loop runs four times and it handles 10% fewer coefficient slots across all dots. The handoff after the loop raises static CTA barrier sites from five to seven, and both variants reserve 65,536 bytes of shared memory per CTA. The four-stage padded and tail variants reserve 98,304 bytes.

## Matched GPU measurements

Thor ran PyTorch 2.13.0+cu130 and Triton 3.7.1. The initial paired runs measured these medians in microseconds.

| Variant | Base projection, first / repeat | Base and seven picks, first / repeat |
| --- | ---: | ---: |
| Stock | 318.986 / 319.890 | 530.988 / 527.012 |
| Duplicate stock capture | 315.518 / 315.018 | 534.844 / 529.024 |
| Three stages, padded control | 318.532 / 319.382 | 532.696 / 528.844 |
| Three stages, narrow tail | 311.440 / 312.264 | 532.500 / 530.780 |
| Four stages, padded control | 306.740 / 306.208 | 525.776 / 522.840 |
| Four stages, narrow tail | 315.510 / 308.402 | 523.220 / 526.268 |
| Four stages, transposed narrow tail | 317.748 / 316.560 | 527.624 / 524.280 |

The three-stage narrow tail saved 7.5–7.6 µs in the isolated projection versus stock. Its seven-pick chain took 1.5 and 3.8 µs longer. At four stages, the narrow tail was 2.6 µs faster through the chain in the first comparison with the padded control and 3.4 µs slower on repeat. The controls and the transposed variants are preserved with their individual samples. [Paired timing samples](../results/packed-base-tail-thor.json)

The final layout sweep ranked a two-warp, four-stage transposed tail first at 305.120 µs. Two additional paired runs checked it against a transposed padded control with the same warps and stages. The narrow tail changed the isolated projection from 328.732 to 323.138 µs, then from 312.098 to 324.618 µs. The seven-pick chain went from 523.308 to 520.876 µs and from 523.540 to 521.248 µs. The 2.3–2.4 µs reduction is smaller than the 3.2 µs spread between the two stock chain captures in each run. [Expanded runs](../results/packed-base-tail-thor.json)

## Correctness and reproduction

Each paired arm matched 1,146,894 BF16 logits across three seeds, the original cancellation fixture, a partial output tile with strided activations and padded weight rows, and cancellation spanning the coefficient-tail boundary. The last case also matched FP32 output bits. The chain test runs the current `transpose8` fold on every arm and feeds each selected draft ID into the next Markov step. All seven IDs matched before chain timing started. [Checker](../check_q8_base_tail.py)

From the repository root on Thor, with `nvdisasm` and `cuobjdump` on the path:

```sh
python light/experiments/check_q8_base_tail.py /tmp/q8-base-tail-sweep.json --sweep --samples 11
python light/experiments/check_q8_base_tail.py /tmp/q8-base-tail-paired.json \
  --vllm-source /path/to/Light-patched/vllm
```

The checker pins the baseline from Git and records source hashes for the vLLM Markov, softcap and greedy helpers. Each matched case has two separately captured stock graphs and uses 21 shuffled CUDA-event samples after ten graph warmups, with 16 base projections or eight full seven-pick sequences per replay.

## Decision

Keep the narrow tail in the GPU benchmark only. The extra handoff and mixed chain timings give no reason to enable it in the experimental launcher. A live Pocket Mai comparison is unrun.
