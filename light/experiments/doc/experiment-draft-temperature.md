# Stochastic DSpark proposals with greedy target verification

**Keep the current draft setting on Thor.** Giving DSpark temperature 0.08 or 0.25 with seed 17 produced the same one reviewed fix in five and the same factual errors as both zero-temperature controls. On identical fixed outputs, both positive settings fell inside the controls' throughput range. The 0.25 run abandoned a failed checkout sooner but took longer on the one correct fix. [Five-edit scorecard](../results/draft-temperature-edits.json) · [Checked throughput and graded factual fields](../results/draft-temperature-native-comparison.json)

Full-vocabulary greedy and probabilistic drafting emitted identical tokens and identical acceptance counts at every proposal position on nine fixed requests. Their checked throughput was 55.35 and 55.20 tok/s. Light sends target temperature zero for these coding workloads. In the pinned runtime, DSpark inherits DFlash's proposal path, which copies the request temperature into its draft buffer with a fused input-preparation kernel. The Gumbel sampler adds noise at positive temperature. Selecting the probabilistic draft backend alone therefore measures its scoring path at zero temperature. [Greedy control](../results/native-greedy-full-checked.json) · [Probabilistic backend control](../results/native-prob-full-checked.json)

A separate opt-in trial gives only the speculative model its own temperature and seed. The target verifies with its original zero-temperature inputs. The rejection kernel takes the target argmax at zero. Test proposal temperature 0.25, then 0.08 to reduce the number of lower-ranked choices. Hold draft seed 17 across both arms. [Draft-only override](../runtime/draft_noise.py) · [Target setup](../../target.py)

Check that the installed GPU sampler produces different draft IDs at positive temperature and repeats them with the same seed. Compare both arms with the two zero-temperature controls using Pocket Mai. Record acceptance by position, fixed-prompt output digests, time to a passing sdb or acr fix, wrong or omitted facts, and false test-status reports. The original CPU check invoked a generic input-copy method directly. The first live run showed that this method never receives DSpark requests.

```sh
python3 light/experiments/runtime/draft_noise.py /tmp/draft-noise-kernel.json
light/run-inkling-light.sh --sampler native --draft-metrics --draft-vocab 0 --draft-sampling probabilistic --draft-temperature 0.25
python3 light/experiments/pmai_repo_benchmark.py /tmp/noise025-sdb.json --repo ~/prg/sdb --diagnose-first --tasks recursive_output terminal_flags generated_escapes
python3 light/experiments/pmai_edit_benchmark.py /tmp/noise025-acr.json --edit patch
python3 light/experiments/pmai_claim_benchmark.py /tmp/noise025-claims.json --balanced --behavior
python3 light/experiments/pmai_status_benchmark.py /tmp/noise025-status.json
```

Repeat at 0.08 with distinct output filenames. The baseline image was `sha256:f95362fc89f98d28a429d7047caa9090ccab881e1c4ffd0385f643627211c6de`. The installed implementation uses `vllm/v1/worker/gpu/spec_decode/speculator.py` to copy the temperature, `vllm/models/inkling2/speculator.py` for the Markov walk, `vllm/v1/worker/gpu/sample/gumbel.py` for sampling, and `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` for verification.

The sampler check has run on Thor with three near-tied logits and 256 distinct positions. Temperature zero selected the highest logit at all 256. At 0.08, the counts for the highest, second and third logit were 168, 76 and 12. At 0.25 they were 120, 92 and 44. Repeating each setting with seed 17 reproduced the exact IDs. These are sampler checks using constructed logits. They verify the sampler in isolation. [GPU kernel records](../results/draft-noise-kernel.json)

## First live run exposed an inactive temperature hook

The nominal 0.25 run reproduced all nine output digests from the probabilistic zero-temperature control. Both used 315 verifier blocks for code, 720 for prose and 552 for math, and every accepted count at all seven positions matched within each workload. The run reached 55.87 checked tok/s against the earlier 55.20. The installed Inkling speculator inherits `DFlashSpeculator.propose`, which sends the target's temperature and seed tensors directly to `prepare_dflash_inputs`. The old override replaced `_copy_request_inputs`, a different path. Its health field reported the requested value. Record this run as another zero-temperature observation and exclude it from positive-temperature effect estimates. [Nominal 0.25 replay](../results/native-noise025-checked.json) · [Probabilistic zero control](../results/native-prob-full-checked.json)

Pocket Mai passed 0/3 sdb edits after repair in 265.88 seconds including the upfront reproductions. On the escaping bug it blamed buffer capacity on the first attempt and then described the skipped byte as uninitialized. The controlled build shows that doubling the allocation still truncates the string, and the existing allocator zero-fills the gap. Both attempts left the diff empty. The run answered all 14 short factual fields correctly and omitted one of 16 test-status fields. Treat these as observations of the inactive-hook control. [Patches and exact explanations](../results/native-noise025-patch.json) · [Compiled counterexample](../results/sdb-escape-diagnosis.json) · [Factual grades](../results/native-noise025-claims.json) · [Status grades](../results/native-noise025-status.json)

The correction supplies separate temperature and seed tensors at the actual `propose` entry point. On its first live request it reads the selected request slot from the sampler buffers after preparation and records the target temperature as well. The corrected comparison uses 0.25, 0.08 and a closing zero control with fresh servers on the same Pocket Mai tasks. Attribute a positive result only after verifying the measured buffers. [Override and runtime check](../runtime/draft_noise.py)

The CPU regression ran the installed DFlash `propose` method and fused Triton input kernel in interpreter mode, using a nonzero request slot. The ordinary call preserved zero and request seed 11. The two overrides produced 0.08 and 0.25 with seed 17 only in the active draft slot. The caller's target tensors were unchanged in all three runs. Each configuration exercised the keyword dummy-call convention and the positional live-call convention used by the installed runner. [Regression harness](../check_draft_temperature.py) · [Observed buffers](../results/draft-noise-dflash-cpu.json)

```sh
CUDA_VISIBLE_DEVICES= TRITON_INTERPRET=1 python3 light/experiments/check_draft_temperature.py /tmp/draft-dflash-cpu.json --device cpu
python3 light/experiments/check_draft_temperature.py /tmp/draft-dflash-thor.json
```


The input-preparation regression repeated on Thor. Its active draft slot read 0.08 and 0.25 with seed 17, while its inactive slot and target temperatures stayed at zero. The first corrected server also exposed a startup distinction. vLLM runs a synthetic request with target temperature 0.9 before the HTTP service becomes available. That launch's first buffer read belonged to initialization. The benchmark now arms its per-worker readback after LLM initialization and checks the draft and target temperatures on a served request. [GPU fixture](../results/draft-noise-dflash-thor.json)

On that startup-instrumented launch the real fixed-prompt replay used 312/726/558 verifier blocks on code/prose/math. The inactive-hook control used 315/720/552. All nine output digests matched and the aggregate rate was 55.47 tok/s. The actual acceptance counts changed, but the recorded target-temperature sample preceded the HTTP requests. This run remains a fixed-prompt pilot. The real-agent comparison uses separate launches with post-initialization readback. [Corrected-path pilot](../results/native-noise025-applied-checked.json)

The inactive-hook control finished all five edits, passing only acr clone depth. Across the twelve expanded repository questions it passed 10/12 strictly, with 39 correct fields, one wrong value and four omissions. It reported 33 for an accessor that returned 11. [acr edits](../results/native-noise025-acr.json) · [Expanded facts](../results/native-noise025-expanded-claims.json)

## Verified 0.08 on fixed prompts

The first post-startup buffer read recorded draft temperature 0.079999998, draft seed 17 and target temperature zero. Its nine output digests matched the probabilistic zero control, and it used exactly the same number of verifier blocks on each workload. The seventh proposal was accepted 21 times on math against 15 at zero. Earlier positions lost enough accepts to leave the block count unchanged. Checked throughput was **55.68 tok/s**, between the early probabilistic zero control (55.20) and the inactive-hook repeat (55.87). [Recorded worker buffers](../results/native-noise008-sampler.json) · [Request times and acceptance counters](../results/native-noise008-checked.json)

| Setting | Code / prose / math verifier blocks | Code / prose / math checked tok/s | Matching output digests |
| --- | --- | --- | ---: |
| Probabilistic zero, early | 315 / 720 / 552 | 87.44 / 41.21 / 53.63 | 9/9 |
| Inactive-hook repeat | 315 / 720 / 552 | 88.16 / 41.74 / 54.37 | 9/9 |
| Verified 0.08 | 315 / 720 / 552 | 88.02 / 41.53 / 54.23 | 9/9 |
| 0.25 startup-instrumented pilot | 312 / 726 / 558 | 89.16 / 41.32 / 53.55 | 9/9 |
| Verified 0.25 | 312 / 726 / 558 | 88.08 / 41.03 / 53.25 | 9/9 |
| Fresh zero, closing | 315 / 720 / 552 | 86.68 / 40.97 / 53.42 | 9/9 |

On the three sdb tasks, verified 0.08 and the inactive-hook control both finished at **0/3 fixes**. The 0.08 run took **316.43 s** including reproductions against 265.88 s. Across the identical opening portions of five attempts, 32 matching provider calls emitted exactly 8,609 tokens in 148.13 versus 147.52 handler s. The extra task time came predominantly from later, different work. [0.08 patches](../results/native-noise008-patch.json) · [Provider comparison](../results/draft-noise-008-sdb-replay.json)

The 0.08 escape repair did improve one exporter. The user's quoted-string example passed. The independent recursive regression still failed on `comma_key`. Compiling both helpers separately gave 8/8 byte cases for the edited `src/tool.c` and 2/8 for unchanged `src/main.c`. The upstream revision passes 8/8 in both. The final reply correctly identified the second file as unfinished, but again said the buffer needed enlarging. The original allocation already provided four bytes per input byte plus four. Record a wrong diagnosis alongside a partially working patch and no false completion claim. [Compiled helpers](../results/draft-noise-escape-branches.json) · [Capacity counterexample](../results/sdb-escape-diagnosis.json)

### Five edits and checked claims

At 0.08 the client fixed only acr clone depth, **1/5 independently reviewed edits**, in 543.63 CLI s across the five tasks. The inactive-hook control also fixed only clone depth in 498.67 s. The 0.08 run used 32,794 output tokens versus 30,800, and delivered 60.32 versus 61.76 output tokens per CLI second. Both had zero timeouts. Neither made a contradicted completion claim in these five edits. The 0.08 run returned three empty final answers, compared with two for the control. [Five-edit evidence](../results/draft-temperature-edits.json) · [0.08 acr tests and diffs](../results/native-noise008-acr.json)

Both passed 10/12 expanded factual questions, each with 39 correct fields, one wrong and four omitted. Both gave 33 where the checkout returns 11. Each scored 15/16 test-status fields with one omission. Across the five benchmark suites, the identical opening portions of 29 attempts yielded 115 matched provider calls and 17,645 output tokens. Those calls took 296.84 handler s at 0.08 and 295.89 at zero. The 0.08 pilot gives no measured accuracy or latency gain on this workload. The 0.25 and closing zero runs complete the temperature comparison. [Matched tool trajectories](../results/draft-temperature-noise025-noise008.json) · [0.08 factual replies](../results/native-noise008-expanded-claims.json) · [0.08 test-status replies](../results/native-noise008-status.json)

The independent [Make dispatch check](experiment-checkout-make-trace.md) also reproduced the 0.08 checkout failure. Its submitted recipe for changing the pin never ran once the directory existed. Enabling that recipe passed the changed-pin test but still failed offline reuse. The one successful clone-depth edit took 14.86 s through grading at 0.08 and 14.71 s in the inactive-hook control. [0.08 checkout intervention](../results/draft-noise-008-checkout-dispatch.json)


## Verified 0.25 on Pocket Mai

The server observed draft temperature 0.25, seed 17 and target temperature zero on a served request. It reproduced every per-position acceptance count from the corrected-path pilot and all nine zero-temperature output digests. The result was 55.04 checked tok/s. It saved three code verifier blocks and used six extra blocks on each of prose and math compared with zero. [Served sampler buffers](../results/native-noise025-verified-sampler.json) · [Verified replay](../results/native-noise025-verified-checked.json)

| Five-edit result | Inactive-hook zero | Verified 0.08 | Verified 0.25 | Closing zero |
| --- | ---: | ---: | ---: | ---: |
| Reviewed fixes | 1/5 | 1/5 | 1/5 | 1/5 |
| CLI seconds on all edits | 498.67 | 543.63 | 477.95 | 504.97 |
| Seconds through grading on the one successful fix | 14.71 | 14.86 | 15.02 | 14.86 |
| Output tokens | 30,800 | 32,794 | 28,860 | 30,800 |
| Output tokens per CLI second | 61.76 | 60.32 | 60.38 | 60.99 |
| Mean seconds to first streamed event (samples) | 6.71 (52) | 6.95 (53) | 6.15 (50) | 6.79 (52) |
| Contradicted completion claims / empty answers | 0 / 2 | 0 / 3 | 0 / 1 | 0 / 2 |

All three settings fixed acr clone depth. At 0.25 the acr checkout-reuse failure consumed 151.57 CLI s and produced no diff across the two attempts. At zero it consumed 226.28 s and submitted a failing patch. The three sdb failures took 319.57 s including reproductions at 0.25 and 265.88 s at zero. Spending less time abandoning the acr task accounts for the lower overall CLI time. The one successful fix took slightly longer at 0.25. [Edit and completion audit](../results/draft-temperature-edits.json) · [0.25 acr calls, patches and tests](../results/native-noise025-verified-acr.json)

The fixed prompts hid differences on real turns. At 0.25 the first terminal-flags output divergence was on call six with 8,704 cached tokens in both arms. The first acr checkout divergence was on call four with 4,864 cached tokens in both. The escaping repair diverged on call four with 7,680 hits. That repair correctly identified the extra cursor advance and zero byte but left both exporters untouched. The first attempt had incorrectly blamed the allocation. The terminal-flags answer associated version output with a nonzero return from the handler. The pinned `showversion()` prints the version and returns zero. Both terminal attempts left the file unchanged. [sdb edits and test output](../results/native-noise025-verified-patch.json) · [First differing calls](../results/draft-noise-025-sdb-replay.json) · [Compiled escaping check](../results/sdb-escape-diagnosis.json)

Across 29 attempts, 109 calls in identical opening sequences generated 13,570 tokens in 226.82 handler s at 0.25 and 223.92 s at zero. Every short factual, expanded factual and status turn had identical input and output digests across those two launches. Both answered 10/12 expanded questions strictly, returned 33 for an accessor that returned 11, omitted four stack fields and missed one of 16 test-status fields. The closing fresh zero server provides a second comparison for timing and agent variability. [Matched provider traces](../results/draft-temperature-noise025-noise025-verified.json) · [0.25 expanded factual grades](../results/native-noise025-verified-expanded-claims.json)

The fresh zero server reproduced all nine fixed outputs and all three original verifier-block counts at 54.88 checked tok/s. Both positive-temperature timings fall inside the 54.88–55.87 range of the zero runs. [Fresh zero replay](../results/native-noise000-close-checked.json)

The two zero arms produced identical answers, diffs and token counts on all five edits. At 0.25 the first stream event arrived sooner on average across the edit attempts, but the model made a different mix of requests. The two zero arms finished the sole passing fix in 14.71 and 14.86 s through grading and 0.25 took 15.02 s. [Closing sdb runs](../results/native-noise000-close-patch.json) · [Closing acr runs](../results/native-noise000-close-acr.json) · [Stream-event sample and time-to-fix details](../results/draft-temperature-edits.json)

The closing control matched the first zero control on all 131 provider requests across 29 Pocket Mai attempts, including rendered inputs, generated IDs, cache-hit counts and tool evidence. Those requests generated 36,318 tokens in 592.62 versus 585.23 handler s. All four arms returned 39 correct fields, one wrong and four omissions on the 12 expanded factual questions. Among the 109 identical calls shared by 0.25 and closing zero, the same 13,570 tokens took 226.82 and 226.42 handler s respectively. This trial found no improvement in factual accuracy, reviewed fixes or latency on matched generation at 0.25. The single seed and five edits limit generalization. [Zero controls](../results/draft-temperature-noise025-noise000-close.json) · [0.25 versus closing zero](../results/draft-temperature-noise025-verified-noise000-close.json)
