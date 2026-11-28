# Retaining evidence across 256K tokens

A coding session can contain a large repository while the answer depends on two definitions and one current constraint. Light supports two ways to present that session to Inkling. The choice changes what evidence the model can use, the time to the first answer, and the interpretation of a target check.

| Chat mode | Input processed by the teacher | What the client can inspect |
| --- | --- | --- |
| `native` | Every rendered input token, subject to the configured context limit. The checkpoint uses its native mix of attention and convolution. | Original and retained token counts. The raw generation API also reports prefix-cache hits and draft landmark positions. |
| `focused` | A budgeted subset of verbatim source passages plus protected messages. The default input budget is 3,072 tokens. | Original and retained token counts, pinned items, selected filenames and character offsets in `light_context`. |
| `auto` | The full input when it fits alongside the requested reply and tool framing. When it exceeds the available window, Light selects evidence. An explicit `focus_tokens` applies a smaller cap. | The mode actually used is recorded in the response. |

In focused mode the server tokenizes the full request on CPU. It splits optional sources into passages of at most 896 characters, scores rare query terms and identifiers, follows concrete references from the best passages, and gives relevant constraint language a small boost. It then packs the highest-scoring passages that fit the real tokenizer budget and restores their original order. This preserves evidence for a newer decision that supersedes an older one, provided retrieval finds both. It can miss synonyms, indirect dependencies and facts whose significance becomes clear only during generation. [Selection implementation](../../context.py)

The system and developer messages, explicit user constraints, pinned sources and tool-call envelopes are retained in the focused prompt. Large pasted tasks keep their beginning and end and can retrieve additional interior passages. If protected text exceeds an explicit focus budget, the caller can raise `focus_tokens` or use the default automatic mode. When the model window itself is exhausted, the error reports the available input space and requested output reservation. A full output check evaluates the answer against the context supplied to Inkling. It cannot recover a fact omitted during selection. [Chat controls](../../chat.py)

On the default 262,144-token server, a live agent-style request declared 32 pantry lookup functions and reserved 8,192 output tokens. Required tool choice retained all 9,464 rendered input tokens and selected `lookup_ginger` with `{"unit":"grams"}`. Automatic tool choice returned the same call over a stream. The earlier 4,096-token server rejected this fixture before inference. [Request budgeting](../../context.py) · [Boundary regression tests](../check_context.py)

Native draft attention uses 32 positions from 16 bands of the prompt, chosen near relatively rare question tokens. The teacher supplies genuine hidden states at those positions, which the local model can attend to alongside a 128-position rolling window. When a new query needs different landmarks, their collection can require a cold prefill. The full-target text path can reuse native prefix-cache checkpoints without collecting them. Dense retention of every teacher feature at 262K would require about 4.5 GiB just for the four BF16 streams. [Landmark selection](../../locality.py) · [Teacher feature collection](../../target.py)

## Workload

The harness builds 262,144 Inkling source tokens out of real Python standard-library code, two files in this repository and short decision records. Evidence begins at 2%, 9%, 19%, 28%, 48%, 61%, 73%, 84% and 96% of the source. An archived proposal deliberately gives obsolete values. Each native question adds framing and answer instructions beyond the 262,144 source tokens. Focused input uses separately named documents, so source headers and chat framing make its original token count slightly different. Both modes use the same underlying corpus. The file hash, exact offsets, outputs and grading rules are available for inspection. [Workload](../long_benchmark.py) · [Code grader](../code_oracle.py)

| Task | Passing answer or behavior |
| --- | --- |
| Cross-file coding | Read the wrapper’s INT8 default and the kernel’s 64-row maximum, reject the 96-row proposal, and calculate four calls for 193 rows. |
| Conversation | Use Thursday at Lantern Hall after the original Tuesday booking is superseded. |
| Problem solving | Combine the 11-crate manifest with the three-crate reserve rule and 12 items per crate to get 96 available items. |
| Cooking | Scale 150 g beans for two to 450 g for six, retain vegetable stock, and use chives under the updated sesame and nut restriction. |
| Code generation | Write `batch_sizes(n)` using the current kernel constant. A restricted Python evaluator checks ten cases, including zero, exact multiples and partial chunks. |

## Native pilot

With 24 GiB reserved for KV and no periodic prefix checkpoints, full Inkling correctly answered the cross-file question in 316.66 seconds and the revised meeting question in 312.02 seconds. The coding request contained 262,249 prompt tokens and returned 26 output IDs. That is approximately 828 prompt tokens per second when averaged over the entire request. Both queries reported zero cached prompt tokens. A second engine was resident for this pilot. [Raw pilot](../results/256k-native-pilot.json)

## A cold read and five cached follow-ups

The single-engine run used 16 GiB of teacher KV, one request at a time, and a 32,768-token prefix checkpoint interval. The 262,249-token coding request first ran with an unchecked draft and 32 captured landmarks. The target phase took 282.47 seconds, the draft phase 20.6 milliseconds, and the request 282.67 seconds overall. It emitted 64 tokens and failed to produce valid JSON. This was 0.23 emitted tokens per second end-to-end. The cold read dominated. The checkpoints created during that request were then available to the full-target follow-ups. [Cold draft record](../results/256k-native-draft.json)

| Full-target task on the same source | Cached input tokens | Wall time | Outcome |
| --- | ---: | ---: | --- |
| Cross-file coding | 262,208 | 1.99 s | Correct INT8, 64 rows and four calls |
| Revised meeting | 262,144 | 1.72 s | Correct place and day |
| Crate arithmetic | 262,144 | 1.09 s | Returned 60, expected 96 |
| Cooking | 262,144 | 2.40 s | Correct finish and liquid, returned 300 g instead of 450 g |
| Python implementation | 262,144 | 2.92 s | Passed all ten input and output cases |

The warm timings apply when the long source is an identical causal prefix. Editing a file near its beginning can invalidate the blocks after the edit. Query-dependent landmark collection can also force another read. The unchanged-document case is directly relevant to asking several questions about one repository snapshot. On this corpus even a complete native read and a full target did not reliably combine distant quantities. [Native records and code output](../results/256k-native-target.json)

## Focused input at different lengths

With a 3,072-token selection budget and direct full-target decoding, the answer passed 3/5 tasks at 8,192 source tokens, 4/5 at 65,536 and 4/5 at 262,144. The 256K selection passed both coding tasks, the meeting revision and the cooking update. It returned 66 items for the arithmetic task. Both the manifest and final dispatch rule were present among the retained passages. Retrieval alone did not establish that the model could use those facts correctly. These are the same tasks at different sizes, each measured once. [8K](../results/focused-8192-target.json) · [64K](../results/focused-65536-target.json) · [256K](../results/focused-262144-target.json)

### Unchecked, checked and full-target generation on the same 256K sources

| Focused method | Tasks passed | Median end-to-end wall time per task |
| --- | ---: | ---: |
| Unchecked draft with 32 landmarks | 0/5 | 2.15 s |
| Unchecked draft without landmarks | 0/5 | 2.44 s |
| Draft with full-answer check | 4/5 | 3.59 s |
| Direct full-target decoding | 4/5 | 3.91 s |

Each row contains one request per task. CPU tokenization, retrieval, GPU work and response transfer are included. The 256K direct target requests contained 2,848–2,963 prompt tokens after selection and chat framing. Median timings here mix different tasks and shared-prefix states. They do not establish a timing benefit from landmarks. The feature pins did not rescue unchecked answers on these tasks. Checking fixed the invalid code and JSON, while the crate calculation still failed. The checked run answered 88 versus the direct target’s 66 on that example. Batched teacher scoring and cached decoding can differ numerically from a fresh greedy run. Both answers fail the oracle. [Unchecked](../results/focused-262144-draft.json) · [Without landmarks](../results/focused-262144-no-landmarks.json) · [Checked](../results/focused-262144-checked.json) · [Direct full target](../results/focused-262144-target.json)

A separate automatic tool-routing request asked for the actual wrapper mode and maximum rows to configure a batch planner. Given the 256K source collection and two declared functions, Light returned a promise to check the files. It emitted no function call and failed the test after 7.29 seconds. The four successful short calls did not predict performance on this source-grounded routing task. [Tool request and response](../results/focused-262144-tool.json)

### Does a second evidence review help?

A second experiment asked full Inkling to identify the source facts, distinguish current and superseded decisions, and write out any arithmetic. The final call received this model-generated working note as a pinned source and could check it against the original documents. This procedure was tried after seeing the first failures, using the same five cases. It passed 3/5 with a median of 6.68 seconds. The arithmetic note already contained 66 and the answer repeated it. The cooking answer supplied the correct quantity as the string `"450 g"`, failing the numeric-field requirement. The extra pass provided traceable evidence for the coding answer but also propagated mistakes. [Working notes and final answers](../results/focused-262144-review.json)

## Using the API

Start Light alone with `./light/run-inkling-light.sh` for a 262,144-token model window. For the experiment with 262,144 source tokens plus framing, question and answer, use `./light/run-inkling-light.sh --context 266240 --kv-cache-gib 16`. Provide the raw token sequence to `/generate`, or use chat with `context_mode` set to `native`. Leave room for the chat template, question and requested completion. The input and output share the configured limit.

For focused chat, pass source files as objects with `name`, `text` and optional `pin`, and keep requirements in the separate `constraints` list. A client can inspect which supporting source spans survived. This example shows the relevant chat fields.

```json
{
  "messages": [{"role": "user", "content": "How many batches are needed for 193 rows?"}],
  "sources": [{"name": "kernel.py", "text": "MAX_M = 64"}],
  "constraints": ["Use the implemented kernel limit and round up partial batches."],
  "context_mode": "focused",
  "focus_tokens": 3072,
  "max_tokens": 64
}
```

The routine suite now defaults to **131,072 source tokens**. The chat framing, task and output need extra space for native runs. A server configured with `--context 135168` leaves room for these fixtures. The explicit sizes below reproduce the completed 256K experiment. A 128K source default changes the test cost while preserving the option to test 256K in coding sessions. The benchmark uses the checkpoint tokenizer on CPU in the Light container.

```bash
python3 light/experiments/long_benchmark.py /tmp/long-native.json --tokens 262144 --mode native --tokenizer-container inkling-light
python3 light/experiments/long_benchmark.py /tmp/long-focused.json --tokens 262144 --mode focused --tokenizer-container inkling-light
```

## Checked 128K retest on the optimized server

Five tasks shared 131,072 source tokens on the 262,144-context server. Native attention passed **3/5**. It found the launch configuration, tracked the revised meeting and produced a Python implementation passing all ten cases. It reported 0 available items where the records imply 96, and returned 300 g of beans instead of 450 g. The first cold input took 72.37 s. The meeting follow-up reused 98,304 tokens and took 24.58 s. The last three reused 131,072 tokens and took 0.55–1.01 s. Thus a near-instant cache hit can still produce the wrong answer. [Full-context observations](../results/checked-131072-native.json)

Focused selection with a 3,072-token evidence budget passed **4/5**, taking 1.79–2.34 s per complete request. It preserved the latest cooking card and all three cooking constraints. It still calculated 72 for the shipment instead of 96. The corpus and task definitions are shared with the earlier 256K experiments. The server’s production window remains 256K and the long-input test runner defaults to 128K sources. [Focused observations](../results/checked-131072-focused.json)

The checked automatic tool test asked for the implemented batch size and wrapper mode, with a conflicting archived proposal among 131,072 source tokens. Focused selection kept 2,850 prompt tokens. With a 64-token output cap, the model spent 62 tokens reasoning and produced no tool call. With a 256-token cap it correctly called `configure_batches({"mode":"int8","rows":64})` in 2.49 s. That response used 188 output tokens, including 144 reasoning tokens. The second request reused 2,816 prompt tokens. Both runs inherited the server’s checked automatic tool path. Reserve space for reasoning and the complete call when choosing an agent’s per-turn output limit. [64-token run](../results/checked-131072-tool.json) · [256-token run](../results/checked-131072-tool-256.json)

```bash
python3 light/experiments/long_benchmark.py /tmp/long-tool.json --mode focused --tool-only --tool-max-tokens 256
```
