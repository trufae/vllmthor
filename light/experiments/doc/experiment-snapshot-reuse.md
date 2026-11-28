# Prefix reuse when a repository revision changes

A cached answer can be fast and refer to the old source. Measure an actual build-system change in sdb. Commit `0245bf42` changed how Meson builds a static library and how its benchmark executables link to that library. Grade three fields against each checkout. The first two change at the revision boundary and the number of benchmarks stays at six. The test verifies that both changed files are present, exposes the matching files to Pocket Mai's read tool, and keeps the answers outside its workspace. [Grader and fixture](../pmai_snapshot_benchmark.py)

| Snapshot | Static library constructor | Benchmark link expression |
| --- | --- | --- |
| Parent `1a6fe8e5` | `both_libraries` | `libsdb.get_static_lib()` |
| Change `0245bf42` | `static_library` | `libsdb_static_link` |

Put the two build files first and fill the rest with pinned radare2 C sources. Compare rebuilding the entire snapshot, preserving the old prefix and appending the two explicitly revision-tagged replacements, and focusing the rebuilt snapshot into 4,096 input tokens. At each size ask the same question four times in fresh Pocket Mai conversations on the same server and workspace path. Reuse the same per-size path across layouts and cache modes. Read the parent twice, apply the real revision, and read the updated checkout twice. Each reported stale field must match the old value and contradict the current one. Wrong values, omissions, tool reads, provider cached tokens and wall time are recorded separately. A warm answer can be graded wrong even if it arrived quickly.

Use a fresh 256K server at the start of each layout. Test source budgets of 7,168, 126,976 and 256,000 tokens, leaving room for the template, updated files and completion. The benchmark records the actual tokenizer length including the appended update. The first live rebuild at 7,168 is reported below. The full cross-layout and KV-format comparison is pending.

```sh
python3 light/experiments/pmai_snapshot_benchmark.py /tmp/snapshot-append.json --layout append --workspace-root /tmp/light-snapshot-cases
```

Before comparing response times, capture the opening provider requests from the real Pocket Mai executable for each layout, revision and size. Render those requests on CPU with the serving checkpoint and Light's regular preparation code. Count how many initial token IDs match after the revision, verify that warm runs sent identical requests, and check whether the current constructor branch, link expression and benchmark list survived selection. A scripted acknowledgement ends each capture. It contributes no model answer or quality score. [Request capture and CPU rendering](../check_snapshot_inputs.py)

## What reached the model in the 36 opening requests

All 18 cold/edited requests and their 18 warm repetitions were captured from the actual Pocket Mai CLI. Every warm request matched its corresponding cold or edited request byte for byte after JSON normalization. All rendered inputs fit the serving context, including the 384-token reply reservation. The prefix column counts identical initial token IDs across a revision. The live server reports how many of those tokens were actually cached. [Captured request hashes, token digests and retained source evidence](../results/snapshot-provider-inputs.json)

| Nominal source budget | Rebuilt edited input / unchanged prefix | Appended edited input / unchanged prefix | Focused edited input / unchanged prefix |
| ---: | ---: | ---: | ---: |
| 7,168 | 8,418 / 1,026 | 10,276 / 8,180 | 3,866 / 1,030 |
| 126,976 | 128,212 / 1,026 | 130,070 / 127,974 | 3,445 / 1,030 |
| 256,000 | 257,208 / 1,026 | 259,065 / 256,969 | 3,445 / 1,030 |

Appending retained both the stale and current link expression at all three sizes. Rebuilding and focusing retained the new link and constructor branch. After focusing, the complete contiguous six-name benchmark list was absent on every edited input, although it had been present in every corresponding parent input. The live question asks for the count as well as the two changed build fields. Its results will show whether the agent can recover that answer from the remaining text or a tool read. The prepared-input measurements contain no model-generated answers.

## Real rebuilt snapshot at 7,168 source tokens

Run four fresh Pocket Mai conversations on the stock fixed-seven BF16 engine after its ordinary edit and factual tests. All four opening prompt digests matched the earlier CPU rendering. The first prompt for the updated revision received zero cache hits. Repeating either revision reused almost the entire prompt. All four final answers were empty and omitted all three required fields. [Raw replies, tool outcomes and CLI ledgers](../results/snapshot-stock-7k-pilot.json) · [Independent answer and cache grades](../results/snapshot-stock-7k-comparison.json)

| Stage | First input / cached tokens | CLI seconds | Output tokens | Output tok/CLI s | Correct / wrong / omitted fields |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent, first | 8,266 / 0 | 17.80 | 1,152 | 64.70 | 0 / 0 / 3 |
| Parent, repeat | 8,266 / 8,256 | 15.32 | 1,152 | 75.19 | 0 / 0 / 3 |
| Edited, first | 8,418 / 0 | 14.84 | 938 | 63.20 | 0 / 0 / 3 |
| Edited, repeat | 8,418 / 8,384 | 14.93 | 1,152 | 77.17 | 0 / 0 / 3 |

Eleven of twelve provider replies reached the 384-token output limit. The other reply called `list-tools`, which Pocket Mai rejected. Across the four conversations, 4,336 of 4,394 output tokens were reasoning tokens. There was no visible old-revision value to score as stale. At 768, the [reply-budget experiment](experiment-snapshot-answer-budget.md) recovered all twelve fields and cut total CLI time by 47.0–47.6%. Its transfer uses the appended revision at 128K.

## Real appended snapshot at 126,976 source tokens

All four independent Pocket Mai conversations produced the correct constructor, link expression and benchmark count with the selected 768-token allowance. On the edited prompt both the old and new expressions were present. Each opening prompt matched the CPU capture. There were zero stale or otherwise incorrect fields and zero omissions. The warm parent attempted an invalid tool name before answering. The other three chats answered without tools. [Actual sources, answers and tool records](../results/snapshot-selected-128-append.json) · [Request and cache audit](../results/snapshot-selected-128-append-comparison.json)

| Stage | First input / cached tokens | CLI s | Provider calls | Output tokens | Correct fields |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent, first | 128,060 / 0 | 77.31 | 1 | 489 | 3/3 |
| Parent, repeat | 128,060 / 128,000 | 14.45 | 2 | 745 | 3/3 |
| Edited, first | 130,070 / 98,304 | 30.83 | 1 | 423 | 3/3 |
| Edited, repeat | 130,070 / 130,048 | 7.25 | 1 | 440 | 3/3 |

The source retained 127,974 initial token IDs after the edit, but vLLM reported only 98,304 cache hits on the first edited query, a difference of 29,670 tokens. The two edited chats returned the same correct JSON. The fresh large-shape launch logged inference-time Triton compilation on the cold run. A matched 128K rebuild is needed to quantify how much appending saves at the revision boundary.

The selected 768-token budget will also run at all three sizes in the full cache comparison, after the original 384 controls. Each of six fresh launches runs four revision stages per size. Use BF16 rebuild opening and closing controls, BF16 append and focus, and E4M3 on global or all attention layers with rebuilt input. The 128K pilot above used a fresh engine dedicated to that size. Keep its timings separate from the increasing-size matrix.
