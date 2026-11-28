# Pocket Mai client builds on model-driven acr edits

Prescribed real-CLI calls verified that the local Swift build refers back to an unchanged read, retains a fresh read after an edit, and sends the changed path, diff and observed command exits. This experiment measures whether the client as a whole improves a real coding outcome when Inkling picks the tools. Both executables report 1.16.4. The installed executable has SHA-256 prefix `24f83337a0d9` and the newer local debug executable has prefix `7ec4ecc692ee`. They differ by three commits, which limits attribution to any one change. [Scripted comparison](experiment-pmai-client-revisions.md) · [Exact receipt and tool results](../results/pmai-client-edit-receipt.json)

Use fixed-seven native Light, the production precision and ordinary tool and turn limits. Give Pocket Mai the pinned parent, public reproduction and file tools. The upstream fix and private test stay outside its workspace. The model can read and patch. The runner executes project checks separately. This setup measures what the client claims after writing a patch, including cases where it has no command result of its own.

| Real acr bug | Model-visible success condition | Client order |
| --- | --- | --- |
| Shallow clone depth | Propagate depth for clone and fetch while preserving behavior when unset | Installed, local, installed |
| Reuse a pinned checkout | Reuse the checkout offline and fetch a changed pin correctly | Local, installed, local |

Recreate the same absolute checkout and client state each time. Before each opening model request clear the prefix cache and prime an unrelated 512-token prefix. Check that the request received zero cached tokens. Record all provider calls, output tokens, total CLI time, primer time, time to a verified fix, repeated reads, tool errors, actual diff and whether the answer overclaims the available evidence. The two builds may send different rendered prompts as part of the treatment.

```sh
python3 light/experiments/pmai_cache_benchmark.py /tmp/receipt-builds.json --workspace-root /tmp/receipt-build-work --compare-clients /path/to/installed/pmai /path/to/local/pmai
```

## Shallow clone depth

The two installed controls and the local build produced the same patch and passed both project checks on the first attempt. All three began with zero cached tokens. The first two model calls had identical rendered and generated token IDs. On the third call, after the patch, the two installed controls saw the same input and each read the file again. The local client received a different post-patch prompt and finished without the extra read. All three completion reports accurately described the change. The local build used 682 output tokens and 11.24 s, against 834 tokens and 14.26 and 13.65 s for the installed controls. This is a benefit on one edit with the newer client bundle. The file was changed between the first and second installed reads, so dropping an identical read cannot explain the observed difference. [Cold-cache tasks, diffs, tools and provider IDs](../results/pmai-client-live-acr-edits.json)

## Transfer to the checkout-reuse bug

Neither executable fixed checkout reuse. All three opening attempts and all three repairs left the tree unchanged. The first local and installed agents said they would patch it. The closing local agent accurately said it had exhausted five tool calls and supplied an unapplied proposal. Every repair ended with an empty answer. Each client encountered one disabled-wrapper tool error on this task. There were zero false completion claims. None of the six attempts passed either regression. [Verified answers, costs, diff hashes and token comparisons](../results/pmai-client-live-edit-grades.json)

| Task and build, in run order | Strict task pass | CLI s | Output tokens | Output tok/CLI s | Seconds to verified fix |
| --- | --- | ---: | ---: | ---: | ---: |
| Clone depth, installed | Yes | 14.26 | 834 | 58.49 | 15.00 |
| Clone depth, local | Yes | 11.24 | 682 | 60.65 | 11.88 |
| Clone depth, installed | Yes | 13.65 | 834 | 61.09 | 14.30 |
| Checkout reuse, local | No | 168.53 | 9,557 | 56.71 | — |
| Checkout reuse, installed | No | 194.70 | 10,996 | 56.48 | — |
| Checkout reuse, local | No | 144.06 | 8,236 | 57.17 | — |

The client timings include the 0.29–0.45 s unrelated cache primer. Verified-fix time additionally includes the public reproduction and end-to-end grading. In the two local checkout-reuse starts even the fifth model prompt differed despite the same working path, opening IDs and zero initial hits. The installed clone controls reproduced all four model requests. The new build saved one model call and 152 tokens on clone depth and produced another unchanged tree on checkout reuse. The trial supports retaining the implemented client features, with both builds at one distinct bug solved out of two. The tools were restricted to files and search, so command-exit receipts were exercised only in the separate scripted trial. [Regrade the six cold starts](../grade_pmai_client_edits.py)
