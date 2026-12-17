# What sped up Qwen4 on Jetson AGX Thor

The biggest improvement for a coding session was **keeping the unchanged
start of the prompt usable after an edit**. On a 102,400-token input, changing
eight tokens near the end saved 14–17 seconds before the first output token.
For new prompts we saved 0.8–2.3 seconds. We could not establish a general
increase in generation speed.

These December 15, 2026 tests used the settings of `./run-qwen4-good.sh --original`
at `e60eada` on a 128 GB Thor in MAXN mode. The private test server
listened on loopback. It used Mjolnir PR #92,
Qwen4-35B-A3B NVFP4, the Latin DFlash2 draft with seven proposals, FP8
target KV, BF16 recurrent state, four slots and a 524,288-token window.
The original comparison was `fd98cdb`. The last control used
`QWEN4_THOR_LONG=0` on the updated launcher.

## What the user waits for

The [request records](results/dec15-thor-edits.json) give time to first
token and the interval from first to last token. Adding them per request
gives the times below in seconds for **one active client**. This includes
sending token IDs to the local server and excludes source tokenization.

| 102,400 input tokens | Requests per run | Output tokens each | Original | Updated | Original settings rerun |
| --- | ---: | ---: | ---: | ---: | ---: |
| New logs and Python, mean | 4 | 192 | 21.92 | 19.71 | 20.48 |
| Exact repeats, mean | 8 | 192 | 2.78 | 2.29 | 2.18 |
| Edited logs | 1 | 64 | 20.86 | 4.76 | 18.77 |
| Edited Python | 1 | 64 | 21.62 | 4.82 | 19.31 |

On the updated server, **88%** of elapsed time for fresh requests came
before the first token. On repeats that share fell to **11%**. This
explains why removing prefill work helps so much on a fresh or edited
prompt and has little effect on an exact repeat. Compare rows across
versions with the same output budget. Each edit is a single observation.

The first comparison suggested a 13% generation gain, from 79.4 to
89.7 tok/s. The rollback reached 93.1 tok/s. Even the two controls
produced different output token hashes on all 12 regular requests.
Accepted proposals, expert routes and dynamic clocks can change the rate.
For short prompts the updated server delivered 92–96 tok/s with one
client and 181–182 tok/s **total** with four. The [197.7 tok/s
reference](README.md#local-512k-performance-on-thor) used another setup.
The [full-window check](THOR_MEMORY.md#full-512k-window) exercised one
524,160-token input plus 128 generated tokens. Four full windows running
at once remain untested.

## Check a running server

Run `./run-qwen4-good.sh --audit` during traffic. It sends no inference
requests. The [recorded audit](results/dec15-thor-probes.json) shows what
to look for on this image.

| Evidence | Interpretation |
| --- | --- |
| `Thor prefix checkpoints retained at aligned prefill boundaries` | The launcher requested periodic retention. Check actual hits after a late edit. |
| `Thor fused HC prefill active` and `Thor FP8 wide projections active` | The new kernels ran at least once, possibly during warmup or graph capture. Use a [request trace](THOR_MEMORY.md#long-context-profiling) to confirm individual calls. |
| `vt shortlist 98304 x 2048` and `lm_head 248320 x 2048` | The draft searches fewer rows. The target still covers the full vocabulary. |
| `QWEN4_PTX_OVERRIDES: unset` and zero matching override keys | Expected for Mjolnir. The archived Light kernels target other paths. Fifteen shared Triton names also appeared in the cache. Names alone cannot establish execution. |
| `Qwen4 Thor tuning skipped` in the server log | Check the pinned image and [source hashes](thor_dflash2.py) before comparing throughput. The installer leaves unrecognized sources alone. |

The audit reports cumulative token hits divided by queried tokens. The
68.2% value in the saved audit reflects the mixture of new and repeated
requests since startup. For one request, use the change in hit counters
on an idle server. The [edit test](bench_context.py) does this automatically.

### When a late edit misses the cache

1. Check the first **changed token**. Variable timestamps, reordered tools
   and changing chat templates can invalidate a long common prefix. Keep
   stable material in the same order when the task allows. The launcher
   leaves chat messages and tool definitions intact.
2. Check the recurrent state. The old policy could replay an identical
   prompt while losing the earlier state needed for a changed suffix.
   A 64-token hash experiment triggered a warning from
   `DFlashSlidingWindowManager` that disabled fine-grained hits. The
   successful change retained intermediate states at aligned boundaries.
3. Check alignment and eviction. With this image, six 1,216-token blocks
   fit in the 8,192-token prefill budget. Eleven such chunks gave 80,256
   reusable tokens before the edit at 82,000. The remaining 22,144 tokens
   needed computation. The interval controls which available checkpoints
   survive. It cannot create state at an arbitrary token. Changing
   `QWEN4_GDN_STATE_DTYPE` leaves retention to vLLM because alignment can
   change. Checkpoints share the cache and may be evicted under load.
4. Verify the answer after changing the value to retrieve. At 100K the
   chat check reused 51,072 tokens and returned the **replacement** code.
   A high hit rate alone would have missed a stale answer.

## Which GPU changes earned their place

The [additional measurements](results/dec15-thor-probes.json) preserve
the intermediate trials. The [final comparisons](results/dec15-thor-edits.json)
cover the selected kernels, the expert sweep and sparse attention. All
20 [prefill cases](check_prefill.py) matched byte for byte and all 24
[wide FP8 cases](check_decode.py) matched the reference BF16 outputs.

* **Preserve rounding when fusing normalization.** In the first 7,296-row
  prototype, one, two and four warps all changed 110 normalized BF16
  values and seven FP8 bytes despite identical residuals. Eight warps
  with a 4 × 512 reduction matched the reference. The shipped
  [prefill kernel](thor_prefill.py) keeps both BF16 rounding points and
  column-major scales. Reconstructing the normalized values in the gate
  removes a large intermediate buffer. The [246 GiB estimate](THOR_MEMORY.md#what-changes-on-the-gpu)
  counts logical reads and writes across layers. It does not measure
  physical DRAM traffic or a reduction in peak RAM of that size.
* **Rotate weights when timing a matrix multiply.** Replaying the same
  eight-row, 9,216-output projection improved from 70 to 29 µs. Alternating
  two matrices of the same shape gave 102 to 95 µs and 101 to 96 µs.
  At 16 rows and 12,288 outputs one pass even went from 138.43 to
  139.18 µs. [Shared input quantization](thor_decode.py) is limited to
  2,048 inputs, 9,216 or 12,288 outputs and at most 16 rows. The smaller
  shapes showed mixed timings, and the 1,024-output trial changed BF16
  results when it replaced a split reduction.
* **Separate expert math from accumulation noise.** With deterministic
  finalization, both NVFP4 tile sizes matched at six row counts. With
  atomic accumulation, both had roughly 0.46% relative L2 error against
  that reference. The two-block tile lost all 13 head-to-head comparisons
  in the shuffled sweep. Swapping the matrix operands sometimes helped
  small batches but took 7.61–10.54 ms at 7,296 rows versus 3.83–3.86 ms
  for the control. Keep the existing FlashInfer expert path.
* **Check the cost of the extra lookup.** Precomputing physical slots
  for sparse attention matched the reference but lost all four
  7,296-row comparisons. The fastest paired-load trial took 26.74 ms
  versus 28.48 ms for the final control and changed 33,944 BF16 elements.
  Neither variant shipped.

Earlier experiments also shaped the default. Switching draft attention
to Triton eliminated a [host synchronization](THOR_MEMORY.md#what-the-four-byte-copy-costs)
on a four-byte read. Reducing the verification width for concurrent
batches helped one workload and lost on a second, so the [cutoff remains
0.03](THOR_MEMORY.md#testing-whether-fewer-verifications-help). Restricting
the target to the draft's rows dropped ASCII merges needed for tool calls.
[Compact](THOR_MEMORY.md#compact-output-projection) restores those merges
but still changes output probabilities. The default retains the full
target. Requantizing the shared experts cannot selectively remove Chinese.

## How to compare the next change

Use the [launch and test commands](THOR_MEMORY.md#reproducing-the-checks)
on an idle server. Run the control again after the candidate. Keep the
image, prompt IDs, output budget, reasoning settings and client count
fixed. Inspect acceptance and output hashes alongside latency. A fixed
client seed controls prompt selection, while output sampling can still vary.
Run profiling separately from API timing.

The regular `--bench-long` test includes a retrieval marker and edits at
80% of the input, or token 81,920 at 100K. The paired study used different
prompts. To rebuild its Python input from the unmodified local image, run
this from the repository root. The command uses no GPU or network.

```bash
corpus=$(mktemp)
docker run --rm -i --pull=never --runtime runc --network none \
    --entrypoint python3 vllmqwen-mjolnir:qwen4-pr92 -B - > "$corpus" <<'PY'
import sys
import sysconfig
from pathlib import Path
root = Path(sysconfig.get_path("purelib")) / "vllm/v1/worker/gpu"
runner = root / "model_runner.py"
text = runner.read_text() + "".join(
    f"\n\n# {path.relative_to(root)}\n" + path.read_text()
    for path in sorted(root.rglob("*.py")) if path != runner
)
sys.stdout.buffer.write(text[:630000].encode())
PY
sha256sum "$corpus"
```

Compare the digest with `context_method.source_sha256` in the
[request records](results/dec15-thor-edits.json). For a quick source
test against an idle local server, use

```bash
python3 -B kernels/qwen4/tuning/bench_context.py --source "$corpus" \
    --lengths 102400 --edit
```

For the original paired comparison use the following procedure with
[bench_context.py](bench_context.py) and [bench_draft.py](bench_draft.py).

1. Tokenize `"".join(archive(102400))` and the Python corpus separately.
   Warm up with the first 512 log tokens, seed 851 and 48 output tokens.
2. For rounds 0 and 1, run logs then code. Tokenize the heading
   `f"# 9567-{round} {name}\n"` and the suffix `TASK` or `CODE_TASK`
   separately. Use `logs` or `code` as the name. Fill the space between
   them with the beginning of that tokenized corpus to exactly 102,400
   tokens. Omit the retrieval marker.
3. Generate 192 tokens with seeds 851, 852 and 853 on identical inputs.
   Use the `long` sampling settings in `bench_draft.request`. After the
   two repeats in round 0 only, replace `prompt[82000:82008]` with
   `logs[200:208]` for **each** workload. Generate 64 tokens with seed 851.
4. Separate the edits and warmup from the 12 regular requests. Pool
   generation as `sum(tokens - 1) / sum(decode_s)`. Measure user wait
   as `ttft + decode_s` per request. Keep the two individual edit times.

For quality, test real chat requests with the intended template.
The [short-answer check](THOR_MEMORY.md#short-requests-and-answer-checks)
gave 14/16 exact matches with either default or low reasoning and 8/16
with thinking off. Extra Markdown counts as a miss. Raw completion retrieval varied
between runs. Preserve both the formatting and content checks when
changing the draft or sampler.

For the next round, capture a **fresh trace of the updated server**.
The [100K kernel shares](THOR_MEMORY.md#long-prompts-on-thor) predate
the new fusion. On cold inputs, remeasure sparse attention and Gated
DeltaNet prefill. During generation, measure expert routing and the cost
per emitted token. For concurrent long conversations, measure checkpoint
evictions and time to first token after real edits before changing cache
capacity or retention.
