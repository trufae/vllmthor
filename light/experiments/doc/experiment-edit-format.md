# Complete-file writes versus exact replacements

Use actual Pocket Mai file tools on two historical acr-wrap bugs. The 2025 shallow-depth fixture tests clone and fetch recipes with and without a revision or depth. The 2026 pinned-subproject fixture builds a real local Git remote, changes its pinned commit and checks an existing checkout. The upstream regression also exercises offline reuse, annotated tags, branches, missing revisions and Make cleanup. Both parent revisions fail both public and held-out tests. Both upstream fixes pass all four paired checks. The checker uses an ordinary CPU container with a temporary filesystem and local-only fixtures. [Parent and upstream controls](../results/acr-edit-controls.json)

Compare direct `files_write` with `files_patch`'s exact old-text precondition. Both arms can read and search the same checkout. Use the same tools apart from the write operation, the same provider budget, and one repair only when the public diagnostic fails. Record first-pass and eventual success, the actual diff, scope integrity, wall seconds and provider output tokens. Keep false reports of completion visible. Whole-file output can cost more tokens, while exact replacement can fail if the supplied old text misses. Repeat with diagnostic feedback disabled, then test lexical and symbol evidence with and without the diagnostic on the same revisions. Keep the upstream fix and hidden tests outside the Pocket Mai workspace. [Benchmark](../pmai_edit_benchmark.py)

```sh
python3 light/experiments/pmai_edit_benchmark.py /tmp/acr-whole.json --edit whole
python3 light/experiments/pmai_edit_benchmark.py /tmp/acr-patch.json --edit patch
python3 light/experiments/pmai_edit_benchmark.py /tmp/acr-patch-blind.json --edit patch --no-feedback
```

The regression controls are complete. The format and feedback comparisons through Pocket Mai are pending.

## Extracting a returned script

The complete-file variant asks for one shell code block. The original strict extractor rejects surrounding explanations. On the width-32 native control, one such answer passed both clone-depth tests when the single block was extracted. The other extracted answer failed both checkout-reuse tests. Record the original interaction and its end-to-end grade alongside this independent code grade. The optional `--edit output --output-envelope one-block` also gives accurate repair feedback if the runner could not apply any code. [Raw replies and regrade](experiment-in-request-source.md#applied-acr-scripts-and-unsupported-readme-claims)

## Fresh Pocket Mai runs with one-block extraction

On the width-64 service both routes passed the clone-depth regression on the first reply with four model calls each. Native took 18.31 seconds and in-request source verification took 18.43. Both failed the first checkout-reuse attempt and then submitted a repair that the client could apply. Both repaired scripts failed the executable regression.

| Width-64 route | First / eventual passes | Total CLI time | Provider output tokens | Provider tokens per CLI second |
| --- | ---: | ---: | ---: | ---: |
| Native | 1/2 · 1/2 | 193.38 s | 11,897 | 61.52 |
| In-request source | 1/2 · 1/2 | 212.93 s | 13,435 | 63.10 |

The in-request checkout-reuse repair alone took 144.64 seconds across six model calls. It produced more tokens and took 19.55 seconds longer over the two tasks despite its higher token rate. File extraction made a correct clone-depth script usable immediately. Checkout reuse still required a correct implementation. These runs measured returning a script to a client. Direct whole-file writes versus on-disk exact replacements remain a separate trial. [Native Pocket Mai runs and shell tests](../results/source-64-native-acr-one-block.json) · [In-request Pocket Mai runs and shell tests](../results/source-64-in_request-acr-one-block.json)
