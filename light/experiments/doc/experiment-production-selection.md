# Production selection for Inkling Light on Thor

The release uses the stock target, seven learned DSpark proposals, a fixed 32,768-row INT8 draft head, BF16 KV, and full-target verification of both model and source proposals. The small-route Triton kernel still handles up to 64 eligible routes. The evidence base at archive commit `989d3b5` comprises 79 experiment notes and 1,206 result files. Several reports reuse the same task or control. [Deployment comparison](experiment-stock-deployment.md) · [Matched coding outcomes](experiment-matched-coding-outcomes.md)

| Decision | Evidence that determines its scope |
| --- | --- |
| Specialize small-route alignment when all input routes fit in a single expert block | Even if every route selects the same expert, only its first row starts an output block. The kernel can skip a prefix scan when the route count is at most the block size. Larger inputs use the general scan. The paired kernel measurements and project tests below cover the change. [Routing implementation](../../kernels/routes.py) |
| Return an allocated winner for nonempty fitted shortlists and respect tensor strides | The earlier GPU audit observed invalid winners on all-NaN tiles and different tokens or count updates on strided views. NaNs now score as negative infinity and padding cannot win. The fused DSpark selector also respects input column and vocabulary strides. The fitted and fused selectors are optional. [Original failure cases](../asm/doc0/PERFORMANCE.md) |
| Reuse answer grammars across root display titles | The two-repository study passed 18/18 structured answers. A new raw title took 686–770 ms to produce the first token on matched calls. Reusing a grammar across display titles took 91–107 ms. Callers still control the answer schema and field order. [Grammar measurements](experiment-grammar-title-cache.md) |
| Preserve the short EOF receipt supplied with a complete file | Pocket Mai's receipt trial returned clean TOML on 2/2 attempts and a working acr script on the first reply. The client owns the read offsets. Light preserves the newline separating a file attachment from a separately supplied EOF receipt without inferring completeness from file text. [Receipt trial](experiment-pmai-read-eof.md) · [Full and partial wire captures](../results/release-pmai-read-boundaries.json) |
| Keep fixed seven for general coding and checked source copying for text edits | Eight and nine proposals lost checked throughput. An eight-block adaptive four/seven controller solved 3/5 test-informed edits twice versus 2/5 on fixed-seven controls. On independent repositories all solved 1/2. Adaptive took 2.45 s longer through grading on the correct edit. Use the adaptive native configuration for a dedicated repair workload. [Eight](experiment-dspark-depth-8.md) · [Nine](experiment-dspark-depth-9.md) · [Adaptive transfer](experiment-dspark-depth-transfer.md) |
| Retain the stock target, selector, expert tiles and fixed shortlist | The 4,096 code-row configuration reached 57.33 checked tok/s and fixed 1/5 edits. The rank-four target fixed 4/5 after feedback but added a wrong factual value and a contradicted completion claim. Its additional repairs did not transfer. The trained proposer, fused selection and alternative Humming tiles lacked a repeatable agent advantage. [Code vocabulary](experiment-code-vocabulary.md) · [Target transfer](experiment-target-adapter-transfer.md) · [Proposer](experiment-trained-proposer.md) · [Selection](experiment-dspark-selection.md) · [Expert tiles](experiment-humming-tiles.md) |

## Paired release check

The before and after servers used the default launcher, snapshot `c9d0283`, one GPU client and the same 256K context. Each benchmark reused the same absolute fixture path, client binary, tool permissions and output limits. The native fixed-output check warmed each of the three saved inputs and timed one 512-token repetition per input. Pocket Mai independently graded an acr script edit, asked the same radare2 question under two schema titles, and compared a full 84-section TOML rewrite byte for byte twice. [Before health](../results/release-before-health.json) · [After health](../results/release-after-health.json)

| Release check | Archive baseline | Selected production code |
| --- | ---: | ---: |
| Native checked tok/s over 1,536 tokens | 52.15 | 51.37 |
| Native code / prose / math tok/s | 72.71 / 41.72 / 50.49 | 71.50 / 41.04 / 49.88 |
| acr clone-depth edit, first attempt | Pass, 11.15 CLI s, 11.76 s through grading | Pass, 11.52 CLI s, 12.06 s through grading |
| radare2 title A, first tool token / whole CLI | 1.984 s / 7.45 s | 3.710 s / 9.26 s |
| Same contract, new title B, first tool token / whole CLI | 2.869 s / 7.30 s | 0.121 s / 5.54 s |
| Two full TOML rewrites, strict passes / total CLI s | 2/2 / 23.93 s | 2/2 / 24.10 s |
| TOML provider output per CLI second | 170.10 tok/s | 168.95 tok/s |

All three fixed outputs matched token for token. Native throughput was 1.50% lower in this single paired release check. It provides no evidence for a general decode speedup. In the earlier separate stock-vLLM measurement the same inputs reached 54.27 tok/s. The paired release test compared two Light servers. [Before fixed inputs and IDs](../results/release-before-checked.json) · [After fixed inputs and IDs](../results/release-after-checked.json) · [Historical stock](experiment-stock-deployment.md)

Both acr patches were identical, passed public and hidden tests and supported the same completion claim. The agent generated 652 and 684 tokens respectively. Every radare2 answer contained all four correct fields, with zero wrong or omitted values. In the candidate the backend constraint digest stayed identical across the two titles. On each server the A and B queries together took about 14.8 CLI seconds. The first compilation was slower on the candidate and the retitled query was faster. [Before acr patch](../results/release-before-acr.json) · [After acr patch](../results/release-after-acr.json) · [Paired provider requests, cache counts, grammar digests and timing](../results/release-agent-requests.json)

Each TOML pair used 4,071 provider output tokens, returned both requested files exactly, left both checkouts intact, and made zero false truncation claims. Both arms used the installed Pocket Mai executable `f7a27cbe2970`, which sends the file and a continuation notice for partial reads. Its complete read in the wire capture ended at the closing file tag. The newer local client `af03c61fb415` supplied an explicit EOF part on the complete read and a continuation on the partial read. A separate run with that client returned the exact 84-section edit after one read in 6.53 CLI seconds (1,803 tokens, 276.1 tok/CLI s). The client and cache history differed from the paired runs. This extra check verifies interoperability and leaves the latency attributable to the receipt alone unmeasured. [Before TOML](../results/release-before-toml.json) · [After TOML](../results/release-after-toml.json) · [Receipt-capable client](../results/release-receipt-client-toml.json)

On Thor the small-route kernel matched all reference row IDs, expert IDs, padding and totals in **70 CUDA graph replays**. At eight routes and block size eight the median fell from 6.33 to 6.02 µs with one expert and from 6.35 to 6.00 µs with distinct experts. At 64 routes and block size 64 both distributions went from 2.37 to 2.22 µs. At 64 routes and block size eight both stayed within 0.02 µs of their controls. Each pair used 15 interleaved samples of 64 captured calls. The original decode trace attributed 0.22% of summed GPU kernel time to routing. The fitted chooser passed 29 tests covering token IDs and mutated counts, including all-NaN tiles, negative infinity, ties and strided data. The optional fused selector matched 402 reference IDs. These checks establish kernel correctness and shape-specific latency. The repository tasks above measure answer quality separately. [Kernel timing and oracle results](../results/release-route-graph-checks.json) · [First timing pass](../results/release-route-kernels.json) · [Shortlist checks](../results/release-shortlist-checks.json) · [Original decode profile](experiment-sm110-profile.md)

### Reproduction

Run the default launcher on each revision, serving one model at a time. Use the same Pocket Mai binary, workspace paths and order across arms. The TOML receipt harness creates the fixture at the specified path.

```sh
out=/tmp/release-before
bench=light/experiments
cases=/tmp/light-release-cases
python3 "$bench/benchmark.py" "$out-checked.json" --engine light --checked-only --unchecked 0 --tokens 512 --repeats 1 --prompt-file "$bench/results/checked-512.json"
python3 "$bench/pmai_edit_benchmark.py" "$out-acr.json" --edit patch --tasks depth_flags --workspace-root "$cases"
for title in A B; do
  python3 "$bench/pmai_claim_benchmark.py" "$out-title-$title.json" --balanced --tasks r2-append-present --grammar answers --answer-required-order --grammar-title "Release $title" --trace-grammar-timing --workspace-root "$cases"
done
python3 "$bench/pmai_read_receipt_benchmark.py" "$out-toml.json" --mode stock --case toml --workspace /tmp/light-release-toml
```

To repeat the isolated kernel comparison on the release, copy the archive kernel into the running Light container, then run its GPU oracles.

```sh
git show 989d3b5:light/kernels/routes.py > /tmp/light-routes-before.py
docker cp /tmp/light-routes-before.py inkling-light:/tmp/routes_before.py
docker exec inkling-light python3 /work/light/experiments/check_routes.py --compare /tmp/routes_before.py
docker exec inkling-light python3 /work/light/experiments/check_kernels.py
docker exec -w /work/light/experiments inkling-light python3 -c 'from check_selection import check_ids; print(check_ids())'
```
