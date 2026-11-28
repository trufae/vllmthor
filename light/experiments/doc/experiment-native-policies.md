# Greedy and probabilistic DSpark proposals

**The three proposal policies have been measured on Thor.** The comparison uses a fixed seven-proposal native decoder with the same full greedy target. Compare 32K greedy, full-vocabulary greedy, and full-vocabulary probabilistic drafts. The full-greedy arm isolates the cost of widening the head. Compare probabilistic with full greedy to isolate the proposal sampler. Record the result of any unsupported shape, timeout, failed patch or unparseable response.

Run the [vocabulary experiment's workloads](experiment-verified-vocabulary.md) with `--sampler native --draft-metrics --draft-depth 7`. Set `--draft-sampling greedy --draft-vocab 32768`, `--draft-sampling greedy --draft-vocab 0` or `--draft-sampling probabilistic --draft-vocab 0`. Use a fresh engine, the same fixed prompt warmup, three real sdb patches and four source-grounded Pocket Mai questions per profile. Count accepted prefix lengths, checked tok/s, patch passes, seconds to a passing patch, factual errors and omissions.

## Opening 32K greedy control

The warm fixed-prompt requests produced 4,608 tokens in nine requests at **50.35 checked HTTP tok/s**. Pocket Mai solved **0/3 patches on the first attempt and 1/3 after repair**. The recursive filename task passed in 38.93 s including its initial diagnostic. Terminal flags took 168.41 s and generated escapes took 110.02 s in the fully recorded runs. Neither produced an on-disk change. Those failures consumed 10,575 and 6,486 provider output tokens respectively. The first terminal-flags pair had already failed both diagnostics before an optional metrics read timed out. Its per-attempt details were lost. The reported times are for its rerun on the same resident server. [Checked control](../results/native-fixed32-checked.json) · [Patch attempts, tests and recovery note](../results/native-fixed32-patch.json)

All **14/14 requested factual fields** were correct on the four repository questions, including the four absent declarations. There were zero omitted fields or invalid responses. The CLI spent **21.36 s** and emitted 1,173 provider output tokens, or 54.91 provider output tokens per wall second. In the separate patch transcripts, the generated-escapes answer blamed spaces even though the public reproduction contained a quote and no spaces. It proposed changing space escaping and submitted no edit. The recursive repair's claim to have applied its change was supported by the diff and both independent checks. [Factual grades and answers](../results/native-fixed32-claims.json) · [Patch transcripts](../results/native-fixed32-patch.json)

The policies share this opening control. The [closing fixed-seven run](experiment-dspark-depth-cost-ratio.md#fresh-fixed-seven-reference) reproduced all nine fixed-prompt output sequences at 51.75 checked tok/s.

## Full-vocabulary greedy result

With the same pinned target, prompts and seven proposals, full-vocabulary greedy returned the same 512 output IDs in all nine matched requests as fixed 32K. It accepted 3,018 draft IDs across 1,587 blocks (1.90 per block). Fixed 32K needed 1,794 blocks (1.56 accepted per block). Code accounted for most of the gain. Total checked throughput was 55.35 tok/s versus 50.35 for fixed 32K and 55.16 for rolling 32K. The 0.19 tok/s gap between full greedy and rolling is too small to rank them from this run. [Full greedy token IDs and verification counters](../results/native-greedy-full-checked.json) · [Fixed control](../results/native-fixed32-checked.json) · [Rolling control](../results/native-rolling64-checked.json)

| Throughput or verification work | Fixed 32K greedy | Full greedy |
| --- | ---: | ---: |
| Code, checked tok/s | 65.46 | 87.30 |
| Code, verifier blocks for 1,536 tokens | 405 | 315 |
| Prose, checked tok/s | 41.21 | 41.37 |
| Math, checked tok/s | 49.88 | 53.84 |

On the three real sdb tasks, full greedy solved recursive filenames on the first attempt in **21.22 s** including reproduction. It failed terminal flags twice, with a 180-second CLI timeout on repair. Its escaping repair changed `src/tool.c` and passed the public quote case. The independent comma-key regression still failed, and `src/main.c` had no diff. Its final message said it would fix that file next. Count one passing patch out of three, the same eventual count as fixed 32K and below rolling 32K's two. Full greedy spent **300.64 s** on the suite versus 317.37 and 180.16 s, respectively. It answered all 14 factual fields correctly in 22.31 s. [Patches, diffs and regression output](../results/native-greedy-full-patch.json) · [Factual answers](../results/native-greedy-full-claims.json) · [Paired comparison](../results/native-full-policy-comparison.json)

The full greedy patch run recorded 53.36 provider output tokens per CLI second. Usage on the timed-out repair covers the six provider calls written to the ledger before exit. The CLI wait still counts in the denominator.

The full probabilistic backend at the deployed target temperature of zero yielded **55.20 checked tok/s**, with 87.44 on code, 41.21 on prose and 53.63 on math. Every fixed output digest, block count and accepted-position count matched full greedy. The installed sampler skips Gumbel noise at zero. A separate [draft-only temperature experiment](experiment-draft-temperature.md) tests random proposals against a greedy target. [Measured probabilistic path](../results/native-prob-full-checked.json)

On the held-out acr repository it passed clone-depth on the first attempt in 14.12 s and failed checkout reuse twice. The two tasks took **162.65 s** and 9,139 provider output tokens in total. The checkout-reuse repair said it would apply the fix, then exited without producing a passing edit. The expanded questionnaire scored 10/12 cases (38/44 correct fields, two wrong and four omitted). Separate questions about actual patch and test status scored 15/16 fields, with one omission. [Held-out acr fixes](../results/native-greedy-full-acr.json) · [Factual and status audit](experiment-claim-audit.md#expanded-questions-and-observed-test-status)

The probabilistic backend at zero solved **2/3 sdb patches in 323.23 s**. It solved escaping on the first attempt in 31.58 s and recursive filenames on repair in 65.01 s. Terminal flags again timed out on repair. It scored 14/14 factual fields in 20.14 s and 16/16 status fields in 15.29 s. Full greedy solved 1/3 sdb patches in 300.64 s and scored 15/16 status fields. Differences on these agent tasks cannot be attributed to randomized drafting at zero temperature. Rolling 32K also solved two patches and spent 180.16 s across all three. [Probabilistic patch attempts](../results/native-prob-full-patch.json) · [Facts](../results/native-prob-full-claims.json) · [Status fields](../results/native-prob-full-status.json) · [Paired totals](../results/native-full-policy-comparison.json)

## Functional check of fixed-prompt code

The code prompt asks for a typed LRU cache, eviction, updates, tests and a complexity explanation. For each distinct available token sequence, the CPU grader runs the complete cache implementation against an independent model of recency. It exercises 300 seeded operations at each of capacities one, two and five. The four distinct implementations recovered from the first eight configurations passed all 900 operations each. This covers 22 of 24 code replies by digest. The adaptive eight-block trial omitted the payload for its second code digest, shared by two replies. Subsequent benchmarks save the tokens for each distinct digest. All four recovered replies reach the 512-token budget inside a later code fence. The functional grade describes the cache implementation alone. [Semantic results by digest](../results/fixed-code-semantics.json) · [Independent grader](../grade_fixed_code.py)

The same comparison passed a reference LRU and rejected two deliberate FIFO-like variants that failed to promote a read or an update. Run the grader inside the CPU image with the tokenizer and result files mounted read-only.

The [eight-block replay](experiment-dspark-adaptive-depth.md#repeat-of-the-eight-block-controller) later recovered the exact missing digest in all three new code replies. The implementation passed all 900 operations. Together the two audits cover all 24 original code replies by digest. [Recovered tokens](../results/native-adaptive8-code-replay-checked.json) · [Independent grades](../results/adaptive-depth-replay-code-grades.json)

```sh
docker run --rm --runtime runc --network none --read-only --cap-drop ALL \
  -v /root/.cache/huggingface/hub:/hub:ro -v "$PWD/light:/work/light:ro" \
  --entrypoint sh vllm/vllm-openai:inkling-2-mini -c \
  'python3 /work/light/experiments/grade_fixed_code.py --hub /hub/models--thinkingmachines--Inkling-2-Mini /work/light/experiments/results/native-*-checked.json'
```

The probabilistic backend’s recursive-filename repair allocated one byte too few. Its 2/3 functional test passes become **1/3** after the filename capacity check. Full greedy retained its 1/3. Fixed four’s sole passing test patch also contained this defect, leaving **0/3** after review. [Reviewed hashes and comparison](experiment-patch-readback.md)
