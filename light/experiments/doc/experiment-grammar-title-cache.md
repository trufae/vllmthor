# First-token latency when the answer schema gets a new title

Changing only a schema title delayed the first streaming token by **1.34 s and 0.95 s** on first use compared with the next use of the same title. Pocket Mai ran the radare2 declaration question seven times on one fixed-seven engine. All seven gave the same correct four fields from the same real header read. Across both requests per task, the rendered input IDs, output IDs and cached-token counts matched the opening native control. Each CLI emitted 175 tokens. [Paired ledgers and stream timings](../results/grammar-first-use-comparison.json)

| Run in order | First tool request, ms to first token | Final answer request, ms to first token | Whole CLI s | Output tok/CLI s |
| --- | ---: | ---: | ---: | ---: |
| Native opening | 104.39 | 103.14 | 2.720 | 64.33 |
| Title A, first | 1,447.01 | 109.02 | 4.072 | 42.97 |
| Title A, repeat | 109.87 | 102.24 | 2.726 | 64.19 |
| Title B, first | 1,059.57 | 105.22 | 3.676 | 47.60 |
| Title B, repeat | 112.47 | 104.17 | 2.707 | 64.65 |
| Title A, return | 100.70 | 102.70 | 2.693 | 64.99 |
| Native closing | 93.33 | 99.24 | 2.696 | 64.92 |

For each new title the vLLM submission call returned within 2.7 ms. Almost all the extra delay accumulated between submission and the first streamed token. After that token the tool request finished in roughly half a second in each run. This narrows the interval that merits profiling. The trace does not time individual compiler, scheduling or worker operations. The earlier CPU-only compiler check covered a different interval. [Original grammar experiment](experiment-tool-grammar.md)

## Reusing equivalent constraints

The trial setting `ignore_grammar_title` drops the root schema annotation before building the backend constraint. The ordinary request still validates the supplied schema. Nested annotations and a data property named `title` keep their meaning. In an Inkling-tokenizer CPU replay, 12 real Pocket Mai replies gave matching acceptance under raw titles A and B and their common untitled grammar. A separate object with a property named `title` accepted value A and rejected value B as specified. [Matcher results](../results/grammar-title-matcher.json) · [Constraint builder](../../reply_grammar.py)

The [production release](experiment-production-selection.md) enables this for new requests. To reproduce a raw-title control on that server, pass `--no-ignore-grammar-title` to the Pocket Mai claims benchmark.

## Live transfer with changing titles

On one fresh fixed-seven engine the actual Pocket Mai CLI answered radare2 and sdb questions under nine title treatments each. **All 18 answers passed, with all four fields correct.** After the first use of the normalized grammar, two newly named schemas reused it in each repository. Their first tool request emitted its first token in 91–107 ms. A fresh raw title B took 770 ms on radare2 and 686 ms on sdb. Every row below had identical full input and output token IDs and identical cache-hit counts to its repository's closing control. The native opening and first raw-A radare2 runs took different tool trajectories and are excluded from the matched timings. They remain in the full results. [radare2 grades and stream timings](../results/grammar-title-tuning-comparison.json) · [sdb grades and stream timings](../results/grammar-title-transfer-comparison.json)

| Display title and grammar treatment | radare2 first token ms / CLI s / tok per CLI s | sdb first token ms / CLI s / tok per CLI s |
| --- | --- | --- |
| Raw A, repeated | 110 / 4.49 / 66.15 | 106 / 3.30 / 86.77 |
| C, first normalized shape | 797 / 5.13 / 57.84 | 2048 / 8.27 / 34.57 |
| D, normalized shape reused | 106 / 4.44 / 66.85 | 107 / 3.27 / 87.49 |
| B, first raw use | 770 / 5.11 / 58.12 | 686 / 4.73 / 60.47 |
| E, normalized shape reused | 99 / 4.45 / 66.69 | 91 / 4.15 / 68.93 |
| Raw B, repeated | 100 / 4.44 / 66.91 | 104 / 3.29 / 87.00 |
| Closing native | 97 / 4.42 / 67.22 | 98 / 3.26 / 87.76 |

The three normalized titles produced identical constraint digests in each task. On sdb, warm title E still had a 964 ms delay on its second request, and the first normalized C took 8.27 s overall. Reusing the grammar does not eliminate all first-token stalls. Relative to fresh raw B, the two warm normalized tasks saved 0.66–0.67 CLI seconds on radare2 and 0.58–1.46 seconds on sdb. A repeated raw title was similarly fast. Use `ignore_grammar_title` for callers that request structured answers and attach changing labels to the same contract. An intrinsically different schema still incurs its own first-use cost. Native generation and factual reliability gains are separate from this result.

```sh
python3 light/experiments/check_reply_grammar.py /tmp/titles.json --titles light/experiments/results/grammar-order-facts-required.json
python3 light/experiments/pmai_claim_benchmark.py /tmp/title-live.json --balanced --tasks r2-append-present --grammar answers --answer-required-order --grammar-title 'Declaration A' --ignore-grammar-title --trace-grammar-timing --workspace-root /tmp/light-title
```
