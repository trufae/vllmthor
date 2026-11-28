# Experiments in drafting for file edits and ordinary text

The editing test changes one value and compares the entire generated file to the expected file. The README test requires Swift Pocket Mai to read a source file and write a summary grounded in it. These exercise different kinds of prediction. An edit often contains long runs of unchanged code. A summary usually paraphrases the source after a few shared words.

## Native speculation

The default teacher checks a block of up to seven DSpark proposals against full Inkling. The local draft head scores 32,768 vocabulary rows chosen from the prompt, the model’s control tokens and common BPE tokens. The target retains its complete vocabulary. A stable-prefix KV cache and a CUDA graph for single-request decoding keep frequently repeated agent instructions and kernel launches inexpensive. The full checked model can still make factual or arithmetic mistakes. [Native decoder](../../target.py) · [Local vocabulary](../../verified_vocab.py)

## Verify long runs copied from a source

The source sampler indexes sequences from the last 32,768 input tokens. Once a visible assistant reply matches a contiguous input span, the sampler proposes tokens following that span. Full Inkling scores each proposed token at its own causal position in parallel. At the first disagreement it discards the remaining proposals and resumes native decoding. A successful verification doubles the next span, up to the configured cap. Early trials used 128 tokens and the deployed cap is 512. Consecutive successful spans continue directly without restarting one-token decoding in between. All reasoning, tool selection, tool arguments and protocol boundaries stay with native Inkling. The index uses only the current request.

The first version waited for eight matching tokens. That admitted short quotations in the README summary where subsequent words were often different. It verified just 25 of 64 proposed tokens in six passes and took 11.06 s in its best warm run. The second waited for 16 matching tokens and scored longer spans. It made one unsuccessful 48-token attempt on the README and took 9.64 s in its best warm run. Native checked Light took 7.98 s. [First README trial](../results/pmai-readme-adaptive.json) · [Second README trial](../results/pmai-readme-adaptive-v2.json) · [Native control](../results/pmai-readme-final.json)

On a matched single-request Python configuration edit, the 16-token version verified 465 copied tokens and preserved every other line in both repetitions. It took 1.53 s and 2.90 s, or **326.6 and 172.6 tok/s**. Native checked Light took 3.92 s and 3.72 s, or 126.4 and 134.7 tok/s. Both modes returned the requested file exactly after removing the permitted code fence. For strict formatting tests, a correct quantity with an extra unit failed the number-only instruction, and an answer containing introductory prose failed the copy-only instruction. The longer request to copy an existing library function elicited a refusal from all three modes. [Per-answer records](../results/adaptive-quality-v2.json)

An independent Swift task reads a TOML configuration through a real tool, changes one setting in the printed result and checks the output plus the original file on disk. The initial 16-token verifier was sensitive to warmed prefix caches. It ran in 2.90 s on the first attempt and 7.76–9.82 s on the repeats. All three edits were exact. A hidden-state hook could miss already-cached rows needed by the verifier and trigger a full prefill retry. The revised verifier requests native prompt log probabilities beginning immediately before the proposed suffix, allowing local cache reuse up to that boundary. [Swift edit control](../results/pmai-edit-native.json) · [Hidden-state verifier](../results/pmai-edit-adaptive.json)

## Let the fitted draft write unverified text

The experimental text-only setting combines `sampler: "adaptive"` with `check_tokens: 0`. The teacher supplies an anchor. The prompt-fitted lightweight model proposes a short block. The teacher checks the first three tokens, increasing to five on longer blocks. Following two exact matches, a word can pass if its teacher log probability is within 0.35 of the leader. An earned unchecked extension is limited to token IDs already observed in the prompt or checked output. Two missed probes hand the remaining generation to checked decoding. Tool-enabled native requests always retain full checking.

In the initial trial, requiring all seven probe tokens to match released zero unchecked tokens. Shortening the probe released 113 unchecked tokens on each implementation trial. Both runs then produced malformed Python and repeated `return` statements up to the output limit. The fully verified modes both passed the ten executable cases. A matching prefix and familiar token IDs offer weak evidence about whether a new line of code is correct. The experimental loose mode remains opt-in. [Seven-token probes](../results/adaptive-quality.json) · [Short probes and executable oracle](../results/adaptive-quality-v2.json)

## Reproduce

```bash
python3 light/experiments/adaptive_benchmark.py /tmp/adaptive.json
python3 light/experiments/pmai_benchmark.py /tmp/readme.json --sampler adaptive --log-container inkling-light
python3 light/experiments/pmai_benchmark.py /tmp/edit.json --task edit-config --sampler auto --log-container inkling-light
```

Supply the same fixture directory to both comparators for precise reproduction. Results include tool execution, visible answers, source checks and completion metadata. The single-request harness reports each task’s score and per-mode response. Source copying and adaptive lookahead have published precedents. The Thor measurements concern the particular integration and its costs in a real file-reading agent. [Benchmark client](../pmai_benchmark.py) · [Sampler implementation](../../adaptive.py) · [Research context](../../doc/novelty.md)

## Cache-aware scoring and native proposals

The final scorer uses vLLM's `prompt_logprobs=1`, sets `prompt_logprob_start` to the last position of the committed prefix, and enables prefix-cache reads. The returned row contains the candidate's score and the teacher's leading token. A disagreement terminates the proposed span. The checked path never accepts a lower-scoring word. This uses the teacher's own logits at each confirmed position. BF16 rounding, prefill shapes and prefix reuse can still produce different phrasings across runs. Exact file equality is evaluated separately.

With a 32-token match threshold, a warm paired Python edit reached **390.3 tok/s** and a 16-token threshold reached **433.1 tok/s**. Native verification reached **136.5 tok/s** on that repetition. Across both repetitions of six strict tests, native, 16-token copying and 32-token copying all scored 6/12. Each passed the transformation, executable chunking function and revised room. Each missed the strict copy-only or formatting requirement on three other tasks. Earlier successful token-level agreement did not make the draft dependable for new code. [Scores, counters and generated answers](../results/adaptive-quality-v3.json)

In the independent Swift TOML test the 32-token threshold passed **3/3** after the cache change. The best warm run took **2.66 s at 204.6 provider-output tok/s** across the entire process. Its final model request took 1.95 s for 502 tokens (257.4 tok/s) and accepted 399 of 400 proposed source tokens. A separate README run made zero copy attempts; its best warm result was 8.14 s. These trials also enabled the independent consensus kernel described below. The deployment runs use the 32-token threshold with that kernel disabled. [Offset-scored editing](../results/pmai-edit-score-offset.json) · [README control](../results/pmai-readme-score-offset.json)

The optional `--draft-consensus` experiment builds a request-local table of unambiguous eight-token source sequences. A CUDA kernel checks whether the native anchor and its first three DSpark proposals match a table entry. If they do, it can substitute the four remaining proposal positions from that source. A conflicting entry or a span containing a protocol token is ignored. The full model verifies the resulting seven-token block. The kernel changed 32 draft positions in a warm README answer, but this configuration took 8.15 s versus 7.98 s with it disabled. The normal launch leaves this experiment off. [Kernel](../runtime/kernels/consensus.py) · [README comparison](../results/pmai-readme-consensus.json)

The normal chat default is `sampler: "auto"` with full checking. A source index is prepared lazily after 32 visible text tokens, so purely structured tool calls stay on native DSpark. Per-request `"sampler":"native"` disables source spans. `"sampler":"adaptive"` tries them at 16 tokens; adding `"check_tokens":0` on a text-only turn opts into the lossy local sampler. All three settings are available through `--sampler` at startup. The raw endpoint's omission default remains native for compatibility with prior benchmark runs.

## Sizing a proposal on an edit in the middle of a file

We captured the final request after real Swift tool calls on an 84-section file. It asked for a change in section 42 and contained 4,174 prompt tokens. We replayed the same request in non-streaming mode with four caps in ascending and descending order. All eight responses produced 1,715 provider tokens and the same visible SHA-256 digest. Each returned every line with the one requested change. This measures a single request with the file already read. The independent CLI experiments include the reads themselves. [Matched replay](../results/pmai-edit-span-replay.json) · [Complete agent measurements](../../doc/pmai.md)

| Proposal cap | Teacher source checks | Proposed / matched positions | Output tok/s, two repeats |
| ---: | ---: | ---: | ---: |
| 128 | 14 | 1,599 / 1,469 | 319.8, 324.4 |
| 256 | 9 | 1,535 / 1,469 | 318.3, 350.2 |
| **512** | **7** | **1,919 / 1,469** | **359.5, 357.7** |
| 1,024 | 7 | 2,175 / 1,469 | 342.8, 353.3 |

The 512-token cap cut the number of checks in half relative to 128 and was fastest on both passes. Doubling it again added work beyond a disagreement without reducing the number of checks. The launcher therefore defaults to `--copy-max-tokens 512`. The supported range is 48–1,024, and any client can inherit the startup value. This setting controls the largest proposed span after earlier spans match. The independent 8,192-token generation limit controls the response length.

On the independent six-task quality suite, the running profile and explicitly selected native DSpark each passed the same 6 of 12 attempts. Both passed the executable Python cases and both missed three strict response or copying requirements in each repetition. The 501-token Python configuration edit passed twice, at 405–432 tok/s with source copying and 135–138 tok/s with native DSpark. These cases test specific regressions and give limited evidence about general reasoning or unfamiliar code. [Running profile and explicit native control](../results/adaptive-quality-span512.json)

In the unrestricted CLI sweep, some final requests reached 510–556 tok/s but included an unsolicited note after the TOML block. Those answers failed the exact-format check. When we asked Swift to perform one sufficiently large read, every output passed and the best complete task reached 272.0 tok/s versus native DSpark's 111.7 tok/s. The final visible answers and provider token counts matched. [256 cap](../results/pmai-edit-long-span256.json) · [1,024 cap](../results/pmai-edit-long-span1024.json) · [One-read task](../results/pmai-edit-single-read.json) · [One-read native control](../results/pmai-edit-single-read-native.json)
