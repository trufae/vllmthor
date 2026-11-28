# Why the draft shortlist changed a real sdb repair

The sdb task asks Pocket Mai to preserve the rest of a string after an escaped double quote when exporting generated C. On the fourth provider call of the repair, six measured configurations reached the same rendered input (10,084 tokens) with 7,680 cached tokens. Two chose another source read and failed the executable regression. Four chose a patch and passed. This is a tuning case discovered during the shortlist experiment. [Repository tasks and tests](../results/native-code-prior-4096-patch.json) · [Ranked shortlist comparison](experiment-code-vocabulary.md)

| Fixed-seven configuration | Fourth-call output digest, first 12 hex digits | Next tool | Repair CLI s | Independent result |
| --- | --- | --- | ---: | --- |
| Fresh stock 32K | `51c2eaa3c849` | `files_patch` | 57.82 | Both exporters fixed |
| 256 ranked rows | `51c2eaa3c849` | `files_patch` | 58.00 | Both exporters fixed |
| 1,024 ranked rows | `b23fd9b4281d` | `files_patch` | 61.67 | Both exporters fixed |
| 4,096 ranked rows | `f74bbe49987b` | `files_read_range` | 109.27 | Empty diff, truncated value |
| Full vocabulary, stock tiles | `f74bbe49987b` | `files_read_range` | 76.49 | Empty diff, truncated value |
| Rolling 32K, stock tiles | `b23fd9b4281d` | `files_patch` | 61.92 | Both exporters fixed |

The run with 4,096 rows was 0.88% faster across the 36 comparable sdb calls but lost the only successful sdb edit. The zero-ranked-row stock control reproduced the precise fourth-call output seen at 256 rows. Its completed repair also passed both exporters. The identical-input comparison establishes where the output paths split. It does not identify which kernel, numerical operation or cache contents caused the split. [Request-level comparison](../results/code-prior-1024-4096-agent-replay.json) · [256 and 1,024 rows](../results/code-prior-256-1024-agent-replay.json) · [Full-vocabulary control](../results/code-prior-256-full-control-agent-replay.json) · [Rolling control](../results/rolling-humming-agent-replay.json)

## Controlled replay on Thor

Run the real edit at 1,024, 4,096 and then 1,024 rows again. Only when the rendered prompt matches the observed fourth-call digest, clear the idle prefix cache and prefill a 7,681-token primer. For the warm condition, share exactly the first 7,680 input tokens and change the last. For the cold condition, also change the first token. Check the actual hit count in the Pocket Mai repair. Reverse the order of the two conditions at 4,096 rows. If a run takes another path before reaching the measured request, retain its diff, answers and test results and mark the cache condition unmeasured. These six real edits are queued after the two MXFP8 kernel comparisons.

Record the first differing output ID and its offset within the group of committed tokens returned by the engine step. Check whether the outward tool call, applied patch and independently executed `sdb` result also change. A repeated 1,024 run measures how reliably the same configuration reproduces that choice. The primer cost is recorded separately. Whole-client times include it. [Benchmark](../pmai_shortlist_repair_benchmark.py) · [Cache priming](../runtime/cache_probe.py)

```sh
sha=09878447ccb98a5fe49ac4020663d928d87b8f9f99fa42512d5c0d5b307198d6
light/run-inkling-light.sh --sampler native --draft-metrics --draft-code-rows 1024 --probe-prefix-cache --trace-prompt-ids "$sha"
python3 light/experiments/pmai_shortlist_repair_benchmark.py /tmp/repair-1024-shared.json --workspace-root /path/to/original/matched-native-kernel-workspaces
python3 light/experiments/pmai_shortlist_repair_benchmark.py /tmp/repair-1024-cold.json --workspace-root /path/to/original/matched-native-kernel-workspaces --cold
```

Use the exact checkout path recorded in the original sdb run. On the 4,096-row launch pass `--compare-to` with the opening 1,024-row file for the same cache condition. Repeat that comparison on the closing 1,024-row launch. Hashes in these traces cover little-endian 32-bit token IDs. The fixed-prompt benchmark uses a separate JSON digest convention.

### Letting Pocket Mai start from the original bug

Both 1,024 and 4,096 rows solved the bug on each visit, including the closing 1,024-row launch. None reached the recorded repair prompt. The benchmark left its cache primer unused on all six. On the first visit at each size, the third provider request had the same rendered input and 3,968 cache hits as the earlier shortlist sweep, but generated a different output. On the second visit the agent fixed the bug on its first attempt. These runs test the whole task and show that the original 4,096-row failure did not reproduce reliably.

| Ranked rows | Visit | First pass / after repair | All CLI seconds | Provider output tokens | Intended primer reached |
| --- | --- | --- | ---: | ---: | --- |
| 1,024 | First | Fail / pass | 103.73 | 7,892 | No |
| 1,024 | Second | Pass | 44.90 | 3,421 | No |
| 4,096 | First | Fail / pass | 106.13 | 7,892 | No |
| 4,096 | Second | Pass | 45.25 | 3,421 | No |
| 1,024, closing | First | Fail / pass | 103.31 | 7,892 | No |
| 1,024, closing | Second | Pass | 44.66 | 3,421 | No |

The closing launch reproduced both opening trajectories. Comparing the same visit across the three launches gives **19/19 identical provider requests** per pair, including prompt IDs, cache counts and generated IDs. All three emitted 11,313 tokens on those requests. Handler time was 147.69 s at opening 1,024, 150.46 s at 4,096 and 147.06 s at closing 1,024. All six final diffs matched. The different first-pass outcomes followed visit order in this sample. None of these six executions measured the planned cache intervention. [Matched provider requests](../results/shortlist-unrestricted-repair-comparison.json) · [Closing first visit](../results/repair-blocks-1024-close-shared.json) · [Closing second visit](../results/repair-blocks-1024-close-cold.json)

The first visit at each size incorrectly attributed truncation to writing just one byte for escaped characters. The code already wrote two. Both repairs corrected the cursor handling in both exporters, and the public and upstream regressions passed. The passing first attempts on the second visits also changed both exporters, but their explanations attributed the skipped byte to the single-byte cases. It occurs after the two-byte escape branches. [1,024 first visit](../results/repair-blocks-1024-shared.json) · [1,024 second visit](../results/repair-blocks-1024-cold.json) · [4,096 first visit](../results/repair-blocks-4096-cold.json) · [4,096 second visit](../results/repair-blocks-4096-shared.json)

### Holding the repair conversation fixed

The `--replay-prefix` variant starts a real Pocket Mai CLI against the pinned, unmodified repository. It supplies the six historical read-only tool calls and recorded first answer, then the first three reads of the repair. Pocket Mai executes all nine reads. The harness checks each name, argument and tool-result digest. Starting with repair call four, Light generates every reply and Pocket Mai applies its chosen tool calls normally. The pinned CPU renderer reproduced all **10,084 input IDs**, across 22 messages and six advertised tools. The live server checks the same input digest and records its actual cache hits. The historical diagnosis is prefilled and excluded from the live quality grade. [Fixture check](../results/shortlist-repair-history-control.json) · [History replay](../repair_history.py)

| Ranked rows | Observed cache hits | First live output | Subsequent outcome | Live tokens / handler s | Repair CLI s |
| --- | ---: | --- | --- | ---: | ---: |
| 1,024 | 0 | `files_patch` after 1,089 tokens | Both exporters patched, public and upstream regressions pass | 4,180 / 55.77 | 56.22 |
| 1,024 | 7,680 | 2,048 tokens, length cap, no tool | Pocket Mai continued. A read, patch and final read produced a passing edit | 3,596 / 45.67 | 46.11 |
| 4,096 | 0 | `files_patch` after 1,089 tokens | Both exporters patched, public and upstream regressions pass | 4,180 / 56.38 | 56.83 |
| 4,096 | 7,680 | 2,048 tokens, length cap, no tool | Correctly described the extra cursor advance. Empty diff, both regressions fail | 2,048 / 31.82 | 32.15 |

The two live replies agreed on the first **27 token IDs**. The 28th token was ` allocates` with zero hits and an apostrophe with 7,680 hits, both inside the reasoning text. Each was returned in the ninth native decode step. The token was at offset zero in the cold step and offset two in the warm step. The warm run failed sooner on this edit. The cold run fixed it and produced no final textual claim of completion. The primer took 2.98 s cold and 2.60 s warm, included in both the handler and CLI measurements. A fresh reversed-order 4,096-row repeat reproduced both outcomes. Warm again failed in 32.09 CLI s, and cold passed in 55.72 s. Each condition reproduced all its original live request and output digests, observed hit counts and first-call native block boundaries. [Cold repair](../results/repair-history-4096-cold.json) · [Warm repair](../results/repair-history-4096-shared.json) · [Repeated warm](../results/repair-history-4096-repeat-shared.json) · [Repeated cold](../results/repair-history-4096-repeat-cold.json) · [Decoded difference and timing](../results/shortlist-recorded-repair-comparison.json)

Changing the amount of cached input gave the same token-28 split at **both** shortlist sizes. With zero hits, 1,024 and 4,096 emitted matching inputs and outputs on all four live calls, including the same patch. With 7,680 hits, the two sizes matched through **272 tokens**, then chose ` output` vs ` escape` at the same offset in their 71st native step. Both first live requests hit the 2,048-token cap. At 1,024 rows Pocket Mai issued three more live calls and solved the edit. At 4,096 it stopped after the capped reply. This one fixed history gave two passing conditions at 1,024 rows and one at 4,096. The six unrestricted runs above all passed. The [response-budget follow-up](experiment-shortlist-repair-budget.md) recovered the warm 4,096-row fix by allowing its already-started patch call to finish. [1,024 cold](../results/repair-history-1024-cold.json) · [1,024 warm](../results/repair-history-1024-shared.json)

Source review found a narrower defect in the passing 4,096-row cold patch. Its recursive helper returned `az` when directly asked to replace the comma in `a,z` with an underscore. Upstream returned `a_z`. All four actual calls to that helper pass zero as the substitution character, and the other exporter handles comma keys correctly. Keep the passing end-to-end grade and record the failed helper check separately. All six unrestricted runs submitted byte-identical copies of the two upstream helper bodies, covering all 16 branch checks. The historical parent also showed that ordinary unescaped text survives and that a two-byte escape skips a zero-filled byte. This explains why a correct patch can accompany an incorrect description of the cause. [Executable branch checks](../results/sdb-escape-branch-checks.json) · [Check driver](../check_escape_branches.py)

```sh
python3 light/experiments/pmai_shortlist_repair_benchmark.py /tmp/repair-history-4096-cold.json \
  --workspace-root /path/to/original/matched-native-kernel-workspaces --replay-prefix --cold
python3 light/experiments/check_escape_branches.py /tmp/sdb-branches.json \
  light/experiments/results/repair-blocks-*.json light/experiments/results/repair-history-*.json
```
