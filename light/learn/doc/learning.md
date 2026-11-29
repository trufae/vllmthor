# Learning from normal conversations

Normal Pocket Mai chats can keep using the `learn` model alias. Enable capture on the router to save their completed turns for review. An optional worker can retry a captured task on Inkling or another model when the task has an independent answer key. Candidate training remains a separate job.

## Choose when to capture and approve

Copy [router.example.toml](../router.example.toml) to your private config and set the following. If you already run the router with a config, update its existing `[learning]` section.

```toml
[learning]
capture = "normal"
approval = "oracle"
# capture_pattern = "^Report test status"
```

Launch the router with that config. A server restart applies changes to capture policy, backend configuration, and answer keys.

```sh
LEARN_CONFIG=/path/to/router.toml ./light/learn/router.sh serve
```

- `capture = "normal"` captures ordinary single-choice requests using `learn`. The optional pattern matches the last user message without regard to case. Set `capture = "explicit"` for the original opt-in behavior. `learn-capture` and `store: true` explicitly request capture. `store: false` skips capture for that request.
- `approval = "oracle"` automatically approves eligible replies that match a configured independent answer key. Replies without a matching key stay pending. `approval = "review"` keeps even matching replies in the review queue. Votes provide preference and review signals. They do not establish factual correctness.
- Put `auto_approve_oracles = "oracles.json"` at the top level of the config, before its tables, to load the answer keys. Use the [data guide](data.md#automatically-approve-samples) to create keys from pinned source or checked test results. Pending turns without keys can also be reviewed and approved directly.

## Run a background teacher

Add the worker settings below if you want the router to start a worker alongside the chat service. With `autostart = false`, run `router.sh work` for one pass or `router.sh work --watch` for a separate long-running process. Set `--router-port` on a separate worker if you serve the router on a port other than 8002.

```toml
[learning.worker]
backend = "inkling-light"
method = "pmai"
trigger = "oracle-miss"
autostart = true
interval = 30
limit = 2
timeout = 120
retry_after = 300
```

The worker retries captured plain-text tasks that have an answer key and whose original answer missed the check. `trigger = "rated-bad"` additionally waits for a bad vote on the captured reply. `method = "pmai"` launches Pocket Mai in an isolated session, passes it the conversation as input, and runs a single model turn with tools disabled. `method = "api"` sends the original eligible request directly to the configured Chat Completions server.

The worker sends the conversation to the selected backend. Use a remote backend only when that backend may receive the captured material. To select one, add a `[backends.NAME]` entry with the server URL and model ID, set `key_env` if required, and use that name in `learning.worker.backend`. Inkling Light is the local example. The worker keeps the expected answer in the learner and grades the returned answer locally. A passing replacement is either approved with its teacher recorded or staged for review, according to the approval setting. An incorrect replacement stays out of training. A backend error can retry after `retry_after` seconds. The worker never changes a reply already returned to the user.

Ordinary conversations that lack an independent check can still produce useful examples through review. For a new coding repair, an independent project runner can establish what happened by applying the patch in a fixture checkout, running its tests, and inspecting the diff. The worker in this pilot handles text answers and leaves that tool-assisted grading to an external runner.

## Where evidence enters the model

This is a **training pipeline**. The evidence note records provenance. An answer key checks the answer and remains available for audit. Neither is injected into future chat. During training, the learner renders the approved input messages and answer. It masks the input tokens from the loss and updates the specialist on the answer tokens. Facts and receipts included in the input messages can condition that answer. The note, answer key, and teacher metadata do not become extra model input.

RAG retrieves relevant source or evidence at answer time and inserts it into the current context. That is useful for facts that change, repository contents, and editable preferences. Training is useful for behavior you want the specialist to generalize, such as reporting failed and unrun checks accurately. The router does not query the learning store for facts at inference time. Use `train.py next` to fit new approved data and evaluate the resulting checkpoint before activation.
