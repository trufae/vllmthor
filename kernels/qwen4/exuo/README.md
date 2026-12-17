# Qwen4 Exuo on Jetson AGX Thor

The default is the [full target with Latin DFlash2](../tuning/README.md#latin-draft-on-thor).
For faster fixed-length coding on the smaller model use `--exuo --router aligned`.
See [the latest measurements](TRIALS.md) and [earlier experiments](OPTIMIZATION.md) for
the padded router, configurable pruning, fewer active experts, and an
optional 34.57 GB checkpoint. The original measurements below used the
compact router. The [expert report](results/experts.html) still applies
at the default 80% cutoff.

## Run

Use the [pinned Mjolnir image and recipe](../tuning/README.md#dflash2-on-thor)
and a sibling Exuo checkout at revision `c5595e5` or later. The complete
command-line guide lives in `../exuo/CLI.md` from the repository root.
Set `EXUO_ROOT` to use another checkout.

```sh
./run-qwen4-good.sh --exuo-build    # optional, export and check without starting
./run-qwen4-good.sh --exuo          # eight active experts, padded router
./run-qwen4-good.sh --exuo-fast     # adaptive routing and verification
./run-qwen4-good.sh --exuo --router aligned  # eight active experts, aligned router
./run-qwen4-good.sh                 # full model, same as --original
```

Run one server at a time. Both profiles listen on **0.0.0.0:8000** with
four slots and a maximum 524,288 tokens per request including output. Use
`QWEN4_HOST=127.0.0.1` for local access. The API has no authentication by
default. Set `QWEN4_RECLAIM=0` to skip the privileged cache drop. The tests
below used loopback with reclaim disabled.

First export needs `uv`, the pinned original snapshots, and 45 GiB of free
space **in addition to** those snapshots. The launcher checks every
retained tensor before publishing the new directory. It leaves the original
files intact. The bundle lives in `~/.cache/vllmqwen/qwen4-exuo`. Set
`QWEN4_EXUO_DIR` to a new path for a fresh build. A reused bundle gets a
lighter check of the revisions, pruning map, vocabulary geometry, trace
digest and shard sizes. The container mounts the target and draft read-only.
It requires the Latin profile and single-GPU operation.

Exuo defaults to a fixed 32 GiB KV cache and `GPU_MEMORY_UTILIZATION=0.30`.
The cache size is explicit. The fraction affects the startup check and
does not cap total unified memory. Memory from a previous server can be
released during vLLM profiling on Thor. A fixed cache avoids inferring a
budget from that changing value. vLLM reported room for 2,824,846 tokens
(5.39 times the maximum request length). Four simultaneous requests of
512K each were not tested.

## What was pruned

- The target and DFlash2 together fell from **47.67 to 43.53 GB** of
  safetensors, an 8.68% reduction. The engine reported 41.33 to 39.68 GiB
  at model load. Keeping both copies uses more disk than the original alone.
- Exuo retained 142,741 tokenizer entries plus one reserved draft mask
  (142,742 rows, down from 248,320). The 98,304 draft candidates now use
  the compact ID space. PLE hash lookups translate back to the original
  IDs. Byte fallback permits non-Latin input and output and may take
  more tokens. This is not a language blocklist.
- The export omits the visual tower and unused MTP predictor. There was
  no separate audio tower in this source. No weights were trained.
- **311 of 10,240 routed experts** were removed. All 40 shared experts
  remain. The 40 routed blocks have 237 to 255 survivors each, 9,929
  total. A private vLLM adapter configures each layer separately. The
  model still executes **eight routed experts per layer per token**.
  Cutting inactive weights does not buy a proportional reduction in math.

## Speed and correctness of the original compact router

Local Thor MAXN, NVFP4 target, DFlash2 with seven proposals and Latin
tuning, 16 December 2026. Each column covers one server run. The two
32 GiB runs used the same cache setting. The stock cache column is the
original model with automatic sizing as used at the time. [Raw measurements](results/)
use the prefixes `base`, `matched` and `exuo`, respectively.

| Measurement | Original, auto | Original, 32 GiB | Exuo, 32 GiB |
|---|---:|---:|---:|
| One client, median decode tok/s | 125.3 | 126.2 | 126.3 |
| One client, wall tok/s | 122.1 | 121.2 | 122.8 |
| Four clients, median decode per client tok/s | 74.5 | 75.2 | 72.4 |
| Four clients, total wall tok/s | 245.5 | 254.2 | 239.0 |
| Four clients, accepted draft tokens per step | 3.54 | 3.53 | 3.38 |
| 102,400 Python tokens, first token in seconds | 19.345 | 19.851 | 21.280 |
| 102,400 Python tokens, fresh decode tok/s | 105.8 | 70.7 | 77.3 |
| Same prompt twice, decode tok/s | 76.2 / 76.4 | 78.2 / 83.9 | 82.9 / 84.2 |
| Edit after 81,920 tokens, first token in seconds | 4.372 | 4.368 | 4.589 |
| Exact answers, general | 14/16 | 13/16 | 14/16 |
| Exact answers, coding | 14/16 | 16/16 | 15/16 |

The short coding test used eight prompts twice per concurrency, each
22–32 prompt tokens and 192 generated tokens. It warmed up both
concurrencies and reversed their order on the second pass. Median decode
excludes time to first token. Wall throughput divides all output tokens
by elapsed time including prefill. The matched result was effectively
flat at one client and 6.0% lower for Exuo at four. Lower draft acceptance
at four clients coincided with the loss. This test does not isolate a
cause or establish a 7% gain.

Each long run used a fresh random prefix. Output and draft acceptance
vary. The original itself ranged from 70.7 to 105.8 tok/s on fresh
prompts, so single long runs are a poor basis for ranking kernels. Both
profiles reused 102,144 tokens on repeats and 80,256 after the edit.
Both missed the midpoint marker in raw completions. In the separate
102,400-token archive chat test, both 32 GiB runs retrieved the exact
marker with low reasoning, default reasoning and after a marker edit.
The edit reused 51,072 prompt tokens in both runs.

Exact match penalizes extra formatting. Exuo returned `ooFi` for
`"profiling"[2:6]` (expected `ofil`), which both original runs answered
correctly. These small suites do not measure production coding quality.

## Which tokens reached the removed experts?

Open the [searchable report for all 311 experts](results/experts.html)
in a browser locally. Choose a sample to sort by selection rate. Click
a row for counts in all 18 samples. Hover over a piece for the original
token ID. A piece can be a whole word, part of a word, or whitespace.
An expert receives a hidden state with context. Its weights do not
contain a literal dictionary. These observations are clues to the
router's behavior and cannot identify the expert's computation.

Examples below use the original, zero-based layer and expert numbers.
The first ten samples replay the calibration documents on the original
target. The last eight are new probes, including a [short story](probes/)
about a harbour translated into six languages. A rate uses the number
of positions in the corresponding sample as its denominator.

| Layer / expert | What the original router selected | Interpretation |
|---|---|---|
| 34 / 249 | Japanese 305/305, story 125/126. Pieces include `で`, `を`, `は`, `船` (boat). | Strong Japanese-context association. It also saw 10 positions in the Python client. |
| 36 / 54 | Greek 601/601, story 228/228, including `και` (and), `τα` and word fragments. | Broad Greek routing across topics. |
| 34 / 79 | Russian 342/342, story 146/146, including `и` (and), `на`, `в` and `мы` (we). | Strong Russian or Cyrillic association. Only one Cyrillic language was tested. |
| 36 / 22 | Chinese 92/242, story 53/94, including `请` (please), `我们` (we), `渔船` (fishing boat). Only 3 Japanese hits across both texts. | Selective Chinese routing. |
| 26 / 193 | Chinese 232/242 then 25/94, Japanese 304/305 then 125/126. Includes `单词` (word), `回答` (answer) and Japanese particles. | Mixed, strongly dependent on the sample. |
| 26 / 199 | Greek 583/601 and 228/228, plus 78/324 math positions. These included 16/27 occurrences of ` =` and 13/21 of `)`. | A language filter also caught equation tokens. |
| 2 / 61 | Spanish 166/383 and 74/153, including `palabra` (word), `hermana` (sister) and `pescado` (fish). | Multilingual overlap reaches Latin text. |
| 3 / 122 | Greek 467/601 and 202/228, plus 78/1,694 positions in Python instrumentation, including 8/15 `(url` and 6/11 ` name`. | Code also uses this expert. |

**How stable is this?** On replay, 74 of the removed experts covered at
least 80% of a particular script's positions in **both** passages for
that language. There were 37 for Russian, 28 for Japanese, 22 for Greek
and none for Chinese. Thirteen met this measure for two languages.
This is a measure of how broadly an expert covers a sample. The pruning
rule below measures the opposite conditional probability.

The two new Python sources routed 3,386 of 1,010,880 selections (0.335%)
to 232 distinct removed experts. One file includes Spanish strings.
The second, `bench_draft.py`, alone routed 1,649 selections to 213
removed experts. Counts do not tell us how important these routes were.

### What the cutoff means

The [original trace](routes.json) records per-layer selection counts on
7,175 positions. Every prompt was routed whole, then positions were
classified by the decoded piece in its source document. The four
designated scripts contributed 1,490 positions (242 Han in Chinese, 601
Greek, 342 Cyrillic in Russian and 305 kana or Han in Japanese). The
other 5,685 include punctuation, English, Spanish, math, Python and shell.
This is a script proxy and a small sample. It cannot reconstruct training
language shares. Rebalancing documents changes the result.

For each expert, let X count its selections at those 1,490 positions and
Y count all others. The rule was `X > 4 * Y`, strictly over 80% of that
expert's selections across the sample. Exact ties and all 84 unseen
experts stayed. Of the 311 removed, 22 had fewer than five observations.
The original selection displaced 10,093 of 1,819,200 choices in the
retained group (0.555%).

The [repeat trace](results/repeat.json) used the same document hashes.
It yielded 316 candidates with **271 in common**. Forty of the original
311 fell below or onto the cutoff and 45 new ones crossed it. The model
and report both use the original 311. The per-piece examples come from
the replay, since the initial trace saved only totals. The threshold
is too sensitive to justify applying this pruning to the default model.

## Reproduce the measurements

These commands use Bash and the current launcher to reproduce the earlier
configuration (originally tested with Exuo `4e054f6`). Start an idle
endpoint with one of these commands. Stop it before moving to the next model.

```sh
QWEN4_HOST=127.0.0.1 ./run-qwen4-good.sh --original
QWEN4_HOST=127.0.0.1 QWEN4_KV_CACHE_BYTES=34359738368 GPU_MEMORY_UTILIZATION=0.50 ./run-qwen4-good.sh --original
QWEN4_HOST=127.0.0.1 GPU_MEMORY_UTILIZATION=0.50 ./run-qwen4-good.sh --exuo --router compact
```

From another terminal, with an idle test server on port 8000, run the
following. Save the output in a fresh directory for each server.

```sh
out=$(mktemp -d)
echo "$out"
t=kernels/qwen4/tuning
cat /usr/lib/python3.12/{enum,dataclasses,statistics,functools,typing,inspect,argparse,ast,pathlib}.py > "$out/library.py"
python3 -B kernels/qwen4/exuo/bench_code.py --out "$out/code.json"
python3 -B "$t/bench_context.py" --source "$out/library.py" --lengths 102400 \
    --tokens 192 --warm-runs 2 --edit --out "$out/long.json"
python3 -B "$t/check_answers.py" --modes default --out "$out/qa.json"
python3 -B "$t/check_answers.py" --modes default --cases ../exuo/examples/coding.json --out "$out/coding.json"
python3 -B "$t/bench_context.py" --lengths 102400 --tokens 128 --warm-runs 0 \
    --edit --chat-check --out "$out/chat.json"
```

The Python source SHA-256 was
`106619957db322d8dd87883cb6e00bfe26f63745e362127dabd63ca2932864be`.
The original auto-sized run omitted the final archive chat suite.
`./run-qwen4-good.sh --bench-code` runs the short throughput test alone.

### Recreate the expert report

Stop the inference server before launching a separate original-model
route server. It uses eager execution, a short context and no draft.
Leave it running for the two captures.

```sh
hub="$HOME/.cache/huggingface/hub"
q="$hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7"
PORT=39881 GPU_MEMORY_UTILIZATION=0.30 ../exuo/serve-qwen4.sh --original "$q" --enable-return-routed-experts
```

In another terminal, use the same snapshot. The experiment reused a
local Triton cache. Different executions can change the route counts.

```sh
hub="$HOME/.cache/huggingface/hub"
q="$hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7"
bundle="$HOME/.cache/vllmqwen/qwen4-exuo"
out=$(mktemp -d)
x=kernels/qwen4/exuo
e=$(realpath ../exuo)
py=(uv run --no-project --with-requirements "$e/requirements.txt" python -B)
PYTHONPATH="$e" "${py[@]}" "$x/calibrate.py" "$q" "$out/replay.json" --port 39881 --graph "$out/replay.html"
"${py[@]}" "$e/expert_graph.py" "$q" "$out/probes.html" --samples "$x/probes/samples.json" --port 39881
"${py[@]}" "$e/expert_tokens.py" "$bundle/target/experts.json" "$out/experts.html" "$out/replay.html" "$out/probes.html"
echo "$out/experts.html"
```

The report and graphs embed token pieces. Keep files containing private
prompts local. The checked-in report uses only the listed example texts
and source files. Replaying a trace does not alter the exported model.
