# Durable learning in Inkling Light

Pocket Mai can use this router as an OpenAI-compatible provider. Inkling Light on port 8001 handles ordinary chat and tool calls. You can explicitly capture a turn for review, train a smaller text model from approved examples, and evaluate it before letting it answer a narrow class of requests. Configured OpenAI-compatible servers can answer directly or give a second opinion on specialist output.

| Model selected in Pocket Mai | Behavior |
| --- | --- |
| `learn` | Use an active specialist if exactly one evaluated route matches. Otherwise use the default backend. |
| `learn-capture` | Use the default backend and collect completed turns for local review or automatic approval. |
| `inkling-light` or another configured backend alias | Send the request directly to that backend. |

## Why keep the training and routing decisions separate?

Light's earlier rank-four Inkling adapter changed full-model output scores. It fixed 4/5 edits after feedback versus 2/5 in its opening control, and claimed success on one failed task. On two independent repositories both arms fixed 1/2 and stock delivered the successful fix sooner. That adapter still executes full Inkling. The small specialist in this pilot can save target compute where it qualifies. Its results need independent grading for correctness and speed. [Adapter trial](../experiments/doc/experiment-target-adapter.md) · [Independent transfer trial](../experiments/doc/experiment-target-adapter-transfer.md)

Keep editable personal preferences and changing project facts in retrieval or explicit prompt context. Use reviewed examples to train durable task behavior. Inkling's speculative draft has a different objective. It learns to predict the answering model's tokens so the verifier can commit more of them per pass. A better drafter can speed up the same answer. A specialist changes which model answers.

## Start the router

Keep the existing Light server running. The router uses Python 3.11+ and the standard library.

```sh
./light/learn/router.sh
curl -fsS http://127.0.0.1:8002/v1/models
```

Add this provider to Pocket Mai’s existing `providers` list.

```json
{"id":"learn-local","kind":"openAICompatible","baseURL":"http://127.0.0.1:8002/v1"}
```

```sh
pmai --model learn-local::learn --tool-agent - 'Summarize README.md.'
pmai --model learn-local::learn-capture --tool-agent - 'Summarize README.md.'
```

The default backend forwards chat, streaming deltas, tool calls, and usage from Light. Pocket Mai still runs tools and sends the results. The router binds to loopback and uses one local review store. Set `LEARN_STATE` to use an isolated state directory. The default is `${XDG_STATE_HOME:-$HOME/.local/state}/light-learn`.

The router logs one line to stdout for each completion with backend-reported token counts. It shows the backend, prompt and completion tokens, elapsed time from routing through completion, and output tok/s. The router requests usage for Light streams and exposes it to the client when requested.

## Learn from ordinary chat

Keep using `learn` and configure `[learning] capture = "normal"` on the router. The [learning controls guide](doc/learning.md) covers capture filters, independent checks, background Pocket Mai and external teachers, and how evidence enters training.

## Rate a reply in Pocket Mai

Select `learn-capture` in the REPL. After an answer, type `/good` or `/bad`, or enter 👍 or 👎 on its own. The commands also take a message number from `/msg list` or a message ID. Pocket Mai saves the vote on the reply and displays it in the conversation.

The router stores completions for `learn-capture` by default. To rate replies routed through `learn` or a named backend, set `"options": {"additional": {"store": true}}` on the Pocket Mai agent. Pocket Mai posts `{"metadata":{"rating":"good"}}` or `{"metadata":{"rating":"bad"}}` to `/v1/chat/completions/{completion_id}` for the original reply. The vote appears in `pending` while the turn is available for review. Approval and specialist activation still use their existing evidence.

## Review a result and build the dataset

Use the [learning data guide](doc/data.md) for automatic approval from independent answer keys, storage locations, audits, corrections, deletion, and backup and restore.

1. Run a task with `learn-capture`. The response includes an `X-Learn-Turn` header. The pending list shows the turn ID, preview, and any rating.
2. Inspect the proposed training turn and its evidence. Use a stable group for the repository or task family so related examples stay on one side of the training/evaluation split.
3. Approve the turn, replace the answer with a correction, or discard it. A successful CLI exit or a claim inside a model reply has no effect on approval.

```sh
./light/learn/router.sh pending
./light/learn/router.sh pending TURN_ID
./light/learn/router.sh approve TURN_ID \
  --domain test-status --group example-repo \
  --evidence 'Checked the actual test receipt for the pinned revision'
# Add --answer-file corrected.txt to use a reviewed replacement.
./light/learn/router.sh discard UNUSED_TURN_ID
./light/learn/router.sh export test-status /path/to/reviewed.json
```

A reviewed example can also come from an existing transcript. Provide a Chat Completions request JSON with the evidence in its messages and a plain-text answer.

```sh
./light/learn/router.sh import request.json answer.txt \
  --domain test-status --group example-repo --evidence 'Checked against the saved receipt'
```

Captured conversations may include source code and tool results. Review what you retain before approving. Use `discard` for pending records and `forget EXAMPLE_ID` to remove an approved record from future exports. Exported datasets and trained weights are separate files and may still contain information from that record. Keep them in the same private workspace. To include corrections from a tool-heavy task in the first text specialist, import the relevant tool evidence as text alongside the reviewed response.

## Train and serve one specialist

Use a small pretrained model with a working chat template. The trainer masks prompt tokens from the loss, fits LoRA on approved assistant answers, and merges the result into a standalone checkpoint. It records the training groups, prompt digests, data digest, settings, and checkpoint digest in `manifest.json`. The text pilot filters out tool calls, tool histories, and over-budget examples. The manifest lists the skipped IDs.

```sh
python3 -m venv /path/to/learn-venv
/path/to/learn-venv/bin/pip install -r light/learn/requirements-train.txt

/path/to/learn-venv/bin/python light/learn/train.py fit \
  /path/to/reviewed.json /path/to/candidate-v1 \
  --base /path/to/pinned-small-chat-checkpoint --threads 4

/path/to/learn-venv/bin/python light/learn/serve_specialist.py \
  /path/to/candidate-v1 --port 8003
```

For CPU-only training, install a CPU build of PyTorch for your architecture before the training requirements. For a model hub ID, supply `--revision` with the pinned commit. The bundled pilot backend runs greedy text generation and checks the checkpoint against the manifest at startup. A separately hosted OpenAI-compatible backend such as vLLM can serve the same merged checkpoint. Use an immutable served model ID for remote deployments. On Thor you can use the CPU pilot beside the running GPU engine or put the specialist on another host to measure it without GPU contention.

To fit successive versions, run the following periodically on the training host. It waits for enough approved, eligible examples and skips a dataset and settings combination that already has a candidate. It starts each fit from the pinned base and replays the approved corpus. Training and activation are separate operations.

```sh
/path/to/learn-venv/bin/python light/learn/train.py next test-status /path/to/candidates \
  --base /path/to/pinned-small-chat-checkpoint --min-examples 25 --threads 4
```

## Grade and activate a narrow route

Copy [router.example.toml](router.example.toml) to a private config file. Set the candidate backend’s URL and `version` to the artifact digest from `manifest.json`. For the bundled server, also use that digest as `model`. If Pocket Mai sends options the candidate does not implement, list those explicitly in `drop_fields` after checking that the candidate still satisfies the request.

Create a JSON array with at least five distinct requests across at least two held-out groups. Supply one independently derived `expected_text` or `expected_json` per request. This is a single example entry.

```json
{
  "id": "failed-regression",
  "group": "held-out-repository",
  "request": {
    "messages": [
      {"role":"user","content":"Report test status as JSON. Receipt for the regression check shows exit code 1. Return only the passed field."}
    ],
    "temperature": 0,
    "max_tokens": 32
  },
  "expected_json": {"passed":false}
}
```

The gate rejects training-group and exact prompt overlap. It runs both backends with the same inputs, alternates order, and records per-case grades, timings, and provider usage. A candidate needs every answer correct, lower median latency, and p95 at or below the primary’s p95. The measured time includes any configured reviewer call. These checks are a small pilot gate. Use the same prompts, permissions, and workspace through real Pocket Mai runs before broadening a route.

```sh
export LEARN_CONFIG=/path/to/router.toml
./light/learn/router.sh evaluate \
  --domain test-status --backend status-candidate \
  --pattern '^Report test status as JSON\.' \
  --cases /path/to/held-out.json --training /path/to/candidate-v1/manifest.json \
  --report /path/to/evaluation.json
./light/learn/router.sh activate PASSING_EVALUATION_ID
./light/learn/router.sh serve --port 8002
```

The serving process reads activation changes from the local store on each eligible request. Restart it after editing backend configuration. A changed backend URL, model, version, timeout, dropped fields, or reviewer invalidates the corresponding route until it is evaluated again. For the current specialist contract, use `pmai --no-tools --model learn-local::learn` and a user prompt matching the evaluated pattern. Tool requests, unmatched requests, and candidate failures go to the primary. An accepted candidate reply is buffered and returned as a complete answer, including when the client requests SSE.

Use `router.sh routes` to inspect active routes, `router.sh deactivate test-status` to return the domain to Inkling, and `router.sh activate PREVIOUS_PASSING_ID` to restore a previous compatible route.

## Use another model or reviewer

Add another `[backends.NAME]` entry with its `/v1` URL and served model ID. Set `key_env` to the name of an environment variable if that server needs credentials. Select `learn-local::NAME` in Pocket Mai to send a request there directly. Set the top-level `verifier = "NAME"` to have that model review specialist answers. A rejection, invalid verdict, or reviewer error falls back to the primary before the client sees any candidate text.

Both a remote candidate and a remote reviewer receive the relevant conversation. Configure them only for data you are authorized to send. The reviewer receives the conversation and candidate text with a yes/no rubric and makes no tool calls. Its vote is an additional opinion. The held-out gate uses independent expected answers. This HTTP interface can switch providers, but Inkling’s DSpark needs access to the matching target’s hidden states and token-level verification inside its inference engine.

## Follow-up actions

1. **Collect one recurring task with objective labels.** Start with text answers about real test receipts. Include successful runs, failures, and cases where a result is unknown. For status fields the application can derive directly, use the observed exit code as the authority. Keep a fresh cross-repository holdout and review any claimed work against the diff.
2. **Measure a specialist on Thor.** Compare current Light, a small model with one shared adapter, and a task-specific candidate with fallback. Track first-pass correctness, unsupported claims, time to a correct result, p95, fallback rate, and memory. Use the repository’s [Pocket Mai evaluation requirements](../AGENTS.md). Keep failures and timeouts in the comparison.
3. **Extend the contract to tool-assisted repairs.** Replay a real client’s tool history, preserve the call/result IDs, apply the proposed patch in an isolated fixture, run independent tests, and inspect the diff. Add held-out cases with stale evidence or misleading public-test passes before routing live tool calls to a specialist.
4. **Try a custom MoE after several specialists earn traffic.** Compare the request-level router against a shared small backbone with sparse expert adapters and a learned gate. For native token-level experts, initialize from a pretrained checkpoint and measure routing overhead, active weights, peak memory, and batch-one latency. Use an equally budgeted dense specialist as a control. If you want speculative decoding on that model, train its drafter against the new target. [Mixture of LoRA Experts](https://proceedings.iclr.cc/paper_files/paper/2024/hash/ce806d8b4bf38cd92d483e5a0490d983-Abstract-Conference.html) · [Sparse Upcycling](https://arxiv.org/abs/2212.05055) · [Speculator training](https://docs.vllm.ai/projects/speculators/en/stable/user_guide/getting_started/)

## Pilot verification

The local HTTP tests cover streamed tool capture, review and correction, backend credentials, candidate grading, activation, reviewer rejection, and rollback.

```sh
python3 -m unittest discover -s light/learn -v
```

The real Pocket Mai README benchmark passed both direct controls and the capture route. Pocket Mai listed and read the repository README each time. The router reconstructed two streamed tool calls and the final answer. A CPU smoke test with two reviewed examples also wrote and served a merged checkpoint and skipped retraining on an identical repeat. The smoke model scored 0/5 on separate test-status requests while Inkling scored 5/5. The gate rejected the candidate and activation refused it. Inkling Light remains the default.
