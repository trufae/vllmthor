# Production Light and optimized stock vLLM on the same repository tasks

Earlier serial runs measured README summarization and a full-file TOML edit. The fastest warm README runs finished within 0.04 s of each other. Both configurations passed all three TOML runs, and the best warm Light run finished 1.79× as fast as stock. The timing includes the whole Pocket Mai command. The pending comparison asks whether that advantage extends to fixing repository bugs and answering questions whose values can be checked by execution. [README timings](../../doc/pmai.md#standard-readme-results-on-this-thor) · [Full-file edit timings](../../doc/pmai.md#checked-edits-through-swift-file-tools)

## What the best measured choices deliver

All five fixed-length runs below used identical input token IDs for code, prose and math, three 512-token repetitions each, on the same Thor. Stock is the optimized non-Light vLLM deployment of the same Inkling 2 Mini checkpoint. The later Light candidates ran in separate sessions from the historical stock measurement.

| Configuration | Verified output tok/s | Difference from optimized stock | Coding evidence |
| --- | ---: | ---: | --- |
| Optimized stock vLLM | 54.27 | Reference | [Original isolated measurement](../results/isolated-optimized.json) |
| Light production control | 51.51 | −5.1% | [Original checked measurement](../results/checked-512.json) |
| Light, timed four/seven, two launches | 56.14–56.82 | +3.5–4.7% | Both solved 3/5 after real test feedback. Fixed-seven Light solved 2/5. On two further repositories, every arm solved 1/2. [Matched edits](experiment-matched-coding-outcomes.md) · [Transfer](experiment-dspark-depth-transfer.md) |
| Light, 4,096 code-ranked draft rows | 57.33 | +5.6% | Fastest measured mixed rate. It reached 90.49 tok/s on the single code prompt but fixed 1/5 repository bugs. [Code vocabulary](experiment-code-vocabulary.md) |

For a copy-heavy file rewrite, checked source copying reached 214.2 output tok/s through Pocket Mai versus 112.3 on original stock, with identical requested content in all three attempts per backend. For the warm README summary, the production defaults reached 76.4 versus 76.1 output tok/s through the CLI. In the six directly compared short-answer cases, full checking and stock each passed 6/6. The much faster unchecked and single-repair text paths passed 3/6 and 4/6. [Pocket Mai tasks](../../doc/pmai.md#standard-readme-results-on-this-thor) · [Short-answer checks](results.md#answer-quality-and-tool-calls)

The best repair score was 4/5 with the rank-four **target** adapter. It also gave one contradicted completion report and two wrong factual values. Fixed-seven Light gave zero contradicted completion reports and one wrong factual value. Both answered 10/12 repository questions exactly. Explicit file-tool access plus line-formatted test records gave 8/8 correct status reports against ordinary Light controls at 5/8 and 6/8. The gain was fewer omissions. These experiments evaluate different interventions and do not establish an overall accuracy or hallucination-rate improvement over stock vLLM. [Adapter and controller comparisons](experiment-matched-coding-outcomes.md) · [Status reporting](experiment-status-evidence.md)

Run production Light, optimized stock vLLM, then fresh production Light on the same Thor. Use checkpoint `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, the same base image, model alias, greedy target, tools, task order and Pocket Mai client. Light uses its deployed 262,144-token window. The serial stock profile uses a 127,536-token window, one active request, 2,048 batched tokens, BF16 KV, seven DSpark proposals, Triton expert alignment and the INT8 draft layer. Both windows accommodate the test cases. The comparison includes prompt rendering, scheduling and the shipped inference settings. Native seven-proposal replays inside Light remain the control for attributing individual kernel changes. [Stock settings](../../../run-inkling-mini.sh) · [Light launcher](../../run-inkling-light.sh) · [Base image ID](../results/upstream-attention-image.json)

Start each server alone with the verified snapshot and wait for health. Give it the same short, unrelated warmup. Recreate each case at the same absolute checkout path on all three deployments. Run three historical sdb fixes, two historical acr fixes, twelve factual questions and four runner-status questions. Keep task timeouts and unsuccessful repairs in total elapsed time. Compare first-pass and eventual fixes, incorrect factual values, omissions, contradicted test reports, CLI seconds and provider output tokens per CLI second. The closing Light run measures variation across fresh launches.

```sh
# Run from the repository root once per fresh deployment.
python3 light/experiments/pmai_deployment_benchmark.py /tmp/light-open --url http://127.0.0.1:8001/v1 --workspace-root /tmp/light-deployment-cases
# With the stock launcher set MAX_CONCURRENT_REQUESTS=1, PORT=8002 and SERVED_MODEL=inkling-light.
python3 light/experiments/pmai_deployment_benchmark.py /tmp/stock --url http://127.0.0.1:8002/v1 --workspace-root /tmp/light-deployment-cases
python3 light/experiments/pmai_deployment_benchmark.py /tmp/light-close --url http://127.0.0.1:8001/v1 --workspace-root /tmp/light-deployment-cases
```

The driver saves the warmup and endpoint identity, using the vLLM model list when its health response is empty. The proposed four-launch comparison on the updated Pocket Mai client was deferred when the queue closed. It would measure production Light, optimized stock, the eight-block adaptive four/seven controller with normal checked source copying, and a closing production control. The direct comparisons above are the completed stock measurements. [Task driver](../pmai_deployment_benchmark.py) · [Fixed-token benchmark](../benchmark.py)
