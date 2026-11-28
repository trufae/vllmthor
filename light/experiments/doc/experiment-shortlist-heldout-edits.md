# Does the 1,024-row code shortlist transfer to new edits?

On the original three sdb and two acr edits, reserving 1,024 draft rows retained both stock fixes, reduced overall CLI time by 6.48 seconds, and took 2.58 seconds longer on the two successful edits combined. This trial freezes that setting before measuring two additional upstream changes. Neither repository contributed training counts to the shortlist. [Original comparison](experiment-code-vocabulary.md) · [Frozen training manifest](../results/code-vocab-prior.json)

| Historical edit | Public reproduction on the parent | Independent checks held outside the agent checkout |
| --- | --- | --- |
| aHolyC initializer formatting, parent `3fe9b134`, fix `d812ab44` | In a two-row `I64` array, row two gets four spaces. Both rows should get two. | Execute the existing and fixing revisions’ formatter checks from `tests/run.sh`, including the separate `U16` initializer and quiet-mode idempotence. Check that a continued ordinary print statement still indents. |
| Parla fenced code blocks, parent `2a058af0`, fix `59dd365c` | The renderer returns the literal triple-tilde fences around `value = 9;`. The expected Pango markup is one verbatim `<tt>` block. | Compile and run the project’s original 19 Markdown checks and the fixing revision’s 22 checks, including mixed delimiters and plain-text stripping. |

Both original checkouts built, passed their existing project checks, failed the public reproduction and failed the upstream regression. Replacing only the named source file with its upstream fix passed every check. For each edit the grader starts from a fresh copy of the parent and applies only the submitted bytes. The model receives the original checkout, the public example and its observed failure. [Executed controls and grader digests](../results/shortlist-heldout-controls.json) · [Benchmark](../pmai_holdout_benchmark.py)

## Matched Pocket Mai trial

Use a fresh stock-seven server, then 1,024 ranked rows, then fresh stock again. Each launch uses the fixed 32K vocabulary, stock expert tiles, traced IDs and measured shortlist coverage. Run both cases in the same order and at the same absolute checkout paths. Pocket Mai gets seven model turns, six tool calls and 2,048 output tokens per request. It can make one repair after a failed public reproduction. The named file must change and unrelated files must remain intact. A passing public example with a failing hidden check counts as a failure and supplies no hidden feedback to the model.

Count first-pass and eventual independent passes, inspect the submitted diff and compare every completion claim with the build and tests. Report all CLI seconds and output tokens, including failed work, and elapsed time from invocation through the grader for each attempt. The repeated parent/fix setup is recorded separately. Compare identical provider calls and first differing outputs using the same definitions as the original shortlist sweep. The three launches are scheduled after the [controlled escaping repair](experiment-shortlist-repair-replay.md).

```sh
python3 light/experiments/pmai_holdout_benchmark.py /tmp/heldout-controls.json --controls-only --workspace-root /tmp/light-heldout-controls
light/run-inkling-light.sh --sampler native --draft-metrics --draft-code-rows 1024 --trace-chat-ids --trace-vocab-coverage
python3 light/experiments/pmai_holdout_benchmark.py /tmp/heldout-1024-edits.json --workspace-root /tmp/light-heldout-edits
```

Supply local `aholyc` and `parla` clones under `--repo-root` (default `~/prg`). For the two controls use `--draft-code-rows 0` and separate result filenames. The CPU grader uses the host’s C and Vala compilers and GLib/Pango development files inside the `ubuntu:24.04` container.

## Opening stock run

Stock passed **1/2 held-out edits** in 96.47 CLI s and emitted 5,768 provider output tokens (59.79 tok/CLI s). Both public examples passed on the first attempt, so neither received a repair. One final completion report was supported, and one contained a claim contradicted by an executed test. [Actual prompts, replies, patches and test output](../results/native-heldout-stock-open-edits.json) · [Completion claims and evidence](../results/shortlist-heldout-claims.json)

| Task | CLI s | Seconds through grading | Output tokens | Independent result |
| --- | ---: | ---: | ---: | --- |
| aHolyC initializer | 68.12 | 71.37 | 4,075 | Aligned initializer rows. The model explicitly said ordinary continuations kept their extra indentation, but the formatter printed two spaces before `42;` where four were required. |
| Parla Markdown fences | 28.35 | 30.80 | 1,693 | Passed the public example and both project suites. The patch matches the closing delimiter to its opener and retains the code in both formatted messages and plain previews. |

The aHolyC patch made an initializer-specific change and independently disabled comma continuation in *every* block. Rebuilding it after removing just that last change preserved the public fix and passed all three private checks. Keeping only the broad comma change still fixed the public example and passed the upstream formatter tests, while reproducing the incorrect two-space ordinary continuation. These are checks on the submitted patch. The agent receives its original failing grade. [Three compiled patch variants](../results/shortlist-heldout-initializer-review.json)

## 1,024 ranked rows and source review

The candidate passed **2/2 under the frozen grader** in 100.65 CLI s, versus 1/2 in 96.47 s for opening stock. It emitted 5,882 tokens (58.44 tok/CLI s). Parla produced the exact stock diff and answer in 28.11 s. The aHolyC run took 72.53 s. Its patch limited comma suppression to blocks it recognized as initializers and correctly preserved the ordinary continuation. The aHolyC trajectory first diverged at provider call three, on the same input and 10,688 cache hits. Across both tasks, seven fully identical calls emitted 3,015 tokens in 51.68 handler s at 1,024 rows versus 52.52 s stock. [Raw runs](../results/native-heldout-1024-edits.json) · [Matched provider requests](../results/heldout-stock-open-heldout-1024-agent-replay.json)

**After source review both configurations solved 1/2, the Parla edit.** The candidate recognizes a brace only if the equals sign occurs earlier on the same line. The upstream fix also recognizes a brace on the following line and inherits initializer state inside nested braces. I added two separate checks after seeing that difference, rebuilt the historical parent, upstream and both submitted patches, and kept the frozen grades above. The parent and candidate indented the second row too far in both layouts. Upstream passed both. Opening stock handled those layouts by suppressing comma continuation everywhere and still failed the ordinary statement. Neither agent saw these added checks or received feedback from them. [Four builds and byte-for-byte formatter outputs](../results/shortlist-heldout-initializer-layouts.json) · [Independent replay](../check_initializer_edits.py)

| Configuration | Frozen passes | Passes after layout review | Correct Parla fix, CLI s | All CLI s |
| --- | ---: | ---: | ---: | ---: |
| Opening stock | 1/2 | 1/2 | 28.35 | 96.47 |
| 1,024 rows | 2/2 | 1/2 | 28.11 | 100.65 |
| Closing stock | 1/2 | 1/2 | 28.01 | 95.13 |

Closing stock reproduced all **12/12** opening provider inputs and outputs, cache counts, patches and final replies. Its aHolyC edit repeated the same incorrect assurance about ordinary statements. Across the seven calls identical on every configuration, the 1,024-row candidate used 51.68 handler s. Opening and closing stock used 52.52 and 51.59 s. The candidate sat inside the control range for the same work, took 4.18–5.51 s longer across both whole edits, and delivered the same single reviewed fix. **Keep the 1,024-row shortlist opt-in for coding agents.** Its fixed-prompt speed gain reproduced with natural stopping. These held-out edits give no improvement in reviewed success or time to a correct result. [Both stock controls](../results/heldout-stock-open-heldout-stock-close-agent-replay.json) · [Candidate against closing stock](../results/heldout-1024-heldout-stock-close-agent-replay.json) · [Closing diffs and tests](../results/native-heldout-stock-close-edits.json)

```sh
python3 light/experiments/check_initializer_edits.py /tmp/initializer-layouts.json \
  light/experiments/results/native-heldout-stock-open-edits.json light/experiments/results/native-heldout-1024-edits.json
```
