# Fusing the GPU copies for a rolling DSpark shortlist

The leading rolling shortlist spent 3.07 s in 63 refresh calls across 4,608 checked output tokens, replacing 975 rows. That is 15.5 changed rows per call on average. The wall measurement includes the CPU shortlist selection and possible waits for earlier GPU work. The current update gathers and scatters each of six tensors separately and then writes the token-ID mapping. This experiment copies all displaced rows and the mapping in one GPU launch, preserving the shortlist selection and captured buffer addresses. [Observer and baseline](experiment-verified-vocabulary.md#rolling-every-64-tokens) · [Kernel](../runtime/kernels/vocab_rows.py)

The CPU Triton interpreter matched PyTorch in all twelve comparisons. The test poisons each destination in turn, then checks every packed row and mapping, including untouched rows. The cases cover 1, 4, 16 and 64 changes, odd row widths and two GPU tile widths. The real-client grades below cover synchronous index upload. [Interpreter records](../results/rolling-vocab-row-interpreter.json) · [Benchmark](../check_vocab_rows.py)

On Thor, run the row-copy benchmark with the model's 2,304-element base rows and 256-element recurrent rows. Measure PyTorch, 128-column and 256-column kernels. Use the faster fused width at 16 changed rows for the real trial. Replay a CUDA graph across row insertion, eviction and a new request, then run the same fixed prompts, real sdb and acr patches, and factual questions as the repeated interval-64 control. Check output IDs, graph addresses, correct patch time, contradicted claims, checked tok/s and refresh wall time. A faster gather alone cannot settle the serving decision.

```sh
python3 light/experiments/check_vocab_rows.py /tmp/shortlist-row-times.json
python3 light/experiments/check_verified_vocab.py --refresh-kernel fused128
light/run-inkling-light.sh --draft-metrics --sampler native --draft-vocab-refresh 64 --refresh-kernel fused128
```

Use `fused256` in both commands if it wins the 16-row hardware comparison. The single-launch variant is opt-in. [Matched end-to-end commands and tasks](experiment-verified-vocabulary.md)

## First Thor measurements

At the actual 2,304- and 256-element row widths, all twelve configurations reproduced every reference row and ID, including untouched rows. Each entry is the median of nine CUDA-event timings, with 32 updates in each timing group.

| Rows changed | PyTorch gather and scatter, µs | Fused 128, µs | Fused 256, µs |
| ---: | ---: | ---: | ---: |
| 1 | 75.65 | 19.15 | 21.62 |
| 4 | 114.94 | 18.75 | 19.22 |
| 16 | 107.31 | 18.30 | 18.30 |
| 64 | 84.82 | 18.21 | 18.26 |

At 16 rows, fusion saved about **89 microseconds per update**. The difference between the two fused widths was 0.004 microseconds, smaller than their timing variation. Applying the isolated saving to all 63 refreshes in the earlier 4,608-token run gives **5.6 milliseconds** across 83.54 seconds. That estimate assumes 16 rows per update and the same cost on the serving stream. The earlier observer accumulated **3.07 seconds** of host wall time across those refreshes. The repeat now times creation and upload of indices separately from row dispatch. Either host interval can include waits for earlier GPU work. The matched replay and Pocket Mai outcomes below measure the end-to-end effect. [All Thor timing samples and equality checks](../results/rolling-vocab-row-gpu-first.json) · [Earlier serving counters](../results/native-rolling64-checked.json)

A second Thor measurement selected fused-256 for the real-client run. At 16 rows it measured 18.056 µs against 18.107 µs for fused-128 and 136.009 µs for PyTorch. All twelve row and token-ID comparisons passed. With synchronous index transfer, the selected kernel preserved the six tensors, token mapping and graph storage addresses across insertion and eviction and restored every original row. The service trial uses the selected 256-wide kernel and synchronous indices first. [Second GPU run](../results/rolling-vocab-row-gpu.json) · [Selected kernel graph check](../results/rolling-vocab-row-graph.json) · [Pinned graph check](../results/rolling-pinned-fused256-graph.json)

## Single-client checked replay

| Row implementation and upload, 63 refreshes | Row dispatch, host seconds | Index creation/upload, host seconds | Full HTTP seconds | Checked tok/s |
| --- | ---: | ---: | ---: | ---: |
| PyTorch, synchronous | 0.01329 | 3.09422 | 84.2754 | 54.6779 |
| Fused-256, synchronous | 0.00869 | 3.10383 | 84.3970 | 54.5991 |
| PyTorch, pinned | 0.01302 | 0.00577 | 84.2787 | 54.6758 |
| Fused-256, pinned | 0.00642 | 0.00547 | 83.5970 | 55.1216 |

On 4,608 checked tokens the fused kernel replaced the same 975 rows, verified the same 1,692 blocks and reproduced all nine output digests. Row dispatch saved 4.60 ms of host time across the nine requests. Total time increased by 0.12 s. The isolated kernel result supplies no evidence of increased single-client throughput here. The three sdb patches, two acr fixes and expanded factual audit use the same settings. [PyTorch control](../results/native-rolling64-repeat-checked.json) · [Fused replay](../results/native-rolling64-fused-checked.json)

## Pocket Mai patch results

Fused-256 solved recursive filenames and generated escaping on their **first attempts**. It spent 26.14 s, 130.02 s and 49.90 s on recursive filenames, terminal flags and escaping respectively, or **206.06 s for 2/3 fixes**. The first synchronous PyTorch run solved 2/3 in 180.16 s, including one repair. Its repeat solved 1/3 in 351.26 s. Fused-256 emitted 12,934 provider output tokens at 64.74 tokens per CLI second. The repeated PyTorch run emitted 22,443 at 65.27. The fused run spent 7,803 output tokens on attempts whose patches failed. Its real-task improvement over the repeat came with different generated work and sits inside the range of the controls. [Fused patch outcomes](../results/native-rolling64-fused-patch.json) · [Matched engine table](../README.md#matched-native-engine-results)

Both explicit success reports accompanied passing edits. Two explanations need correction even though the edits passed. The recursive reply blamed reuse of an already-prefixed directory, but the parent extracts the basename before building the C path. The escaping reply implicated the ordinary single-byte case, where the parent's trailing increment is appropriate. Escape branches that already advanced the destination were the source of gaps. On terminal flags the repair returned only the CLI's length-recovery instruction twice, made no tool calls and consumed 6,242 provider output tokens including 5,460 reported reasoning tokens. That response made no claim of a completed fix. [Recorded replies, counters and diffs](../results/native-rolling64-fused-patch.json) · [Claim audit](experiment-claim-audit.md)

## Second repository and factual checks

| Pocket Mai workload | PyTorch rows, sync | Fused-256 rows, sync |
| --- | ---: | ---: |
| acr patches passing, first / eventual | 1/2 / 1/2 | 1/2 / 1/2 |
| Both acr fixes, CLI seconds including failures | 144.57 | 222.24 |
| acr provider output tok/s over CLI time | 59.35 | 60.30 |
| Short API questions, correct fields | 14/14 | 14/14 |
| Expanded questions, strict passes | 10/12 | 10/12 |
| Expanded fields, correct / wrong / missing | 40 / 0 / 4 | 38 / 2 / 4 |
| Expanded questions, CLI seconds | 69.07 | 64.66 |
| Test-status reports, strict passes | 3/4 | 4/4 |
| Status fields, correct / wrong / missing | 15 / 0 / 1 | 16 / 0 / 0 |
| Status questions, CLI seconds | 19.39 | 16.92 |

Both kernels solved clone-depth on the first try. Fused-256 spent 207.95 CLI seconds on two unsuccessful checkout-reuse attempts. Pocket Mai reported 12,144 reasoning tokens out of 12,515 output tokens on that case and returned empty final answers. The fused arm answered every status field. On the expanded source questions it inserted literal quote characters into the string value and predicted 33 for a numeric accessor that returned 11. It omitted all four stack fields. Each kernel saw the same tasks and revisions, although Pocket Mai included different temporary checkout paths in its prompts. [acr attempts and independent tests](../results/native-rolling64-fused-acr.json) · [Expanded answers](../results/native-rolling64-fused-expanded-claims.json) · [Status answers](../results/native-rolling64-fused-status.json) · [Cross-arm comparison](../results/native-full-policy-comparison.json)

Keep fused-256 opt-in. It preserves fixed output IDs and reduces row dispatch time, but its checked throughput was within 0.15% of PyTorch. The fastest real-patch run used synchronous PyTorch. The combined pinned-upload and fused-row trial tests the remaining interaction. [Pinned upload](experiment-pinned-shortlist-indices.md)

The combined pinned and fused replay also matched all nine digests, 1,692 blocks, 63 refreshes and 975 row replacements. It completed in **83.60 s at 55.12 checked tok/s**, 0.8% above the fresh synchronous PyTorch control and within the 54.68–55.16 tok/s range of the two synchronous PyTorch launches. Its refresh observer occupied 0.0195 s. The completed Pocket Mai comparison follows. [Pinned and fused replay](../results/native-rolling64-pinned-fused-checked.json) · [First synchronous PyTorch replay](../results/native-rolling64-checked.json)

The combined run’s recursive-filename repair passed the functional tests in both directory modes. It omitted space for the terminator when allocating the C filename, so it fails the separate source check. The synchronous fused-256 filename edit had sufficient room. [Reviewed hashes and comparison](experiment-patch-readback.md)

With pinned indices and fused rows, Pocket Mai passed **0/3 sdb fixes on its first attempts and 2/3 after repair in 290.47 s**. The confirmed undersized filename allocation leaves **1/3 after the filename review**. The three tasks took 31.31, 191.89 and 67.27 s. Escaping passed, with the same functional changes to both escape routines as upstream. The two flags attempts returned empty answers and changed no files. They used 11,485 reasoning tokens among 11,996 output tokens. Across all three tasks the client returned 18,687 output tokens at 66.02 tokens per CLI second. It answered 14/14 short API fields and 16/16 status fields. [sdb tests and transcripts](../results/native-rolling64-pinned-fused-patch.json) · [Status checks](../results/native-rolling64-pinned-fused-status.json) · [Short questions](../results/native-rolling64-pinned-fused-claims.json)

## All four interval-64 implementations

| Rows and upload | Checked tok/s | sdb test passes / after filename review, out of 3 | Total sdb seconds | acr passes and CLI time | Expanded strict passes and CLI time | Status correct fields |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| PyTorch, synchronous repeat | 54.68 | 1 / 1 | 351.26 | 1/2 in 144.57 s | 10/12 in 69.07 s | 15/16 |
| PyTorch, pinned | 54.68 | 2 / 2 | 302.06 | 1/2 in 170.97 s | 10/12 in 66.94 s | 15/16 |
| Fused-256, synchronous | 54.60 | 2 / 2 | 206.06 | 1/2 in 222.24 s | 10/12 in 64.66 s | 16/16 |
| Fused-256, pinned | 55.12 | 2 / 1 | 290.47 | 1/2 in 211.67 s | 10/12 in 71.18 s | 16/16 |

Every configuration solved acr clone-depth and failed checkout reuse. In the combined arm clone-depth took 11.68 s. Reuse took 19.99 s on its first attempt and the repair timed out at 180.01 s. Neither attempt changed the file. Including the measured test commands, the two tasks took 214.22 s. Pocket Mai recorded 10,858 output tokens across both tasks, or 51.30 per CLI second. [Combined acr trials](../results/native-rolling64-pinned-fused-acr.json) · [All native configurations](../results/native-full-policy-comparison.json)

On expanded facts the combined run returned 36 correct structured fields, zero wrong and eight missing. Reading the actual responses credits four more correct behavioral observations. The sdb numeric response correctly identified both normalization rules, the string `33` and the number 11. It then questioned how to serialize the string and never supplied the requested JSON object. The stack answer asked for more code and supplied none of the four fields. On factual content this was **40 correct, zero contradicted and four missing**, with **10/12 strict passes**. The four separate test-status answers were all correct in 21.38 s. [Expanded answers](../results/native-rolling64-pinned-fused-expanded-claims.json) · [Status records](../results/native-rolling64-pinned-fused-status.json)

Keep the combined variant opt-in. Its replay was within the two synchronous stock-row runs. After the filename review it retained one sdb fix, and its one acr fix took more total time than either PyTorch-row run. The working directories varied across these earlier real-agent launches. The Humming follow-ups reuse the same absolute case paths.
