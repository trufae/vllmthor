# Learning data and verification

The router can collect and approve samples automatically when it has an independent answer key for the request. Use `learn-capture` to opt in. Matching completed text answers go directly into the training corpus. Other completed turns stay pending for review. Use the [learning controls](learning.md) to capture normal `learn` chats or configure a background teacher. Clients can also explicitly request storage with `store: true`.

## Where the data lives

The store is a private SQLite database at `${XDG_STATE_HOME:-$HOME/.local/state}/light-learn/learning.sqlite3`. The router, training job, and data commands share this location. For multiple projects or retention policies, set `LEARN_STATE` to a separate directory before starting the router and use that same setting for the CLI and training job.

| Record | Contents |
| --- | --- |
| Pending | The full captured request and assistant turn, including any tool evidence sent by Pocket Mai. |
| Stored completion | An opt-in completion, the request and serving backend, and its OpenAI-compatible metadata, including any rating. |
| Approved | The input, reviewed or automatically checked answer, task domain, repository or family group, and evidence. Automatically approved examples include the exact answer key used. |
| Evaluation and route | Candidate accuracy and timing receipts, and the currently active specialist for each domain. |

Dataset exports, configured answer keys, trained checkpoints, and SQLite backups are separate files at the locations you choose. `train.py next` reads only approved examples. It creates a new candidate when the corpus changes and enough usable examples remain.

```sh
./light/learn/data.sh status
./light/learn/data.sh list --domain test-status
./light/learn/data.sh show EXAMPLE_ID
./light/learn/router.sh pending
./light/learn/router.sh pending TURN_ID
```

The `status` command prints the database path. You can also pass `data.sh --state /path/to/state COMMAND` to inspect a different store.

## Automatically approve samples

Use evidence that an independent program or reviewer can establish, such as an expected value read from a pinned revision, a field derived from an actual command result, or an exact output produced by a reference implementation. Put the revision and the evidence the model should use in the request. Keep the verification answer outside the conversation and under the control of the grader or operator.

For the first occurrence, capture the request with Pocket Mai and find its pending turn ID. Create an answer key using the independently produced JSON or plain-text file. You can run these commands from a trusted grading script.

```sh
./light/learn/data.sh oracle TURN_ID /path/to/oracles.json \
  --expected-json /path/to/expected.json \
  --domain test-status --group repository-name \
  --evidence 'Derived from the recorded regression result at the pinned revision'

./light/learn/data.sh collect /path/to/oracles.json
```

Use `--expected-text` for an exact text answer. The oracle file is a JSON array. Combine keys from separate captures into one array for a larger collection. Each entry includes a digest of the captured request, the expected answer, and the task provenance. Keep evaluation groups separate from these training keys.

To verify matching requests as the router completes them, add this top-level setting to the [router config](../router.example.toml) and restart the router.

```toml
auto_approve_oracles = "oracles.json"
```

Relative paths resolve next to the config. The router checks the full decoded request apart from the model alias and stream transport fields. A change to the system prompt, source revision in the messages, or tool configuration requires a new key if it changes the request digest. JSON checks accept different key ordering and reject duplicate keys, extra fields, and type differences. Requests without a key, incorrect answers, and tool calls remain pending. Repeated verified captures deduplicate by task group and preserve an existing manual correction.

A tool call or a model's claim of success cannot establish whether a patch works. For a new repair task, have a trusted runner apply the patch in an isolated checkout, run the relevant checks, and inspect the diff. Then have that runner supply the verified evidence or a machine-checkable final answer. The router does not execute grader commands. Ordinary subjective feedback still needs review.

## Audit, correct, and remove records

```sh
./light/learn/data.sh verify

./light/learn/data.sh revise EXAMPLE_ID --answer-file /path/to/corrected.txt \
  --evidence 'Checked against the corrected receipt for this revision'

./light/learn/router.sh discard TURN_ID
./light/learn/data.sh prune-pending --days 30
./light/learn/data.sh prune-pending --days 30 --apply
./light/learn/data.sh forget EXAMPLE_ID
```

`verify` checks SQLite integrity, foreign keys, example IDs, evaluation checksums, and active route references. It also reruns the stored answer check for each automatically approved example and reports manually reviewed records separately. The audit checks stored evidence. It does not rerun repository tests or authenticate the original evidence author.

`revise` updates the answer and evidence under the same example ID. The replacement becomes a manually reviewed example. To change the request or its group, import a replacement and remove the old example. Pruning is a preview unless you pass `--apply`. It removes matching pending captures and their stored completions. Use `router.sh discard TURN_ID` to remove a specific stored completion. Use `forget EXAMPLE_ID` to remove the approved training example.

Before removing an automatically collected example, remove its answer key from the configured oracle file and restart the router if you want to prevent re-collection. A correction or deletion changes future training exports. To stop serving weights trained on that record, deactivate the affected route and train a fresh candidate. Review any prior evaluation receipts before reactivating an older release. Delete or expire any exports, checkpoints, oracle files, and backups that still contain the data when your retention policy calls for it. SQLite row deletion alone does not guarantee physical erasure.

## Back up and move the store

```sh
./light/learn/data.sh backup /path/to/learning-backup.sqlite3
./light/learn/data.sh verify --backup /path/to/learning-backup.sqlite3
./light/learn/data.sh restore /path/to/learning-backup.sqlite3 /path/to/new-state
./light/learn/data.sh --state /path/to/new-state verify
```

`backup` uses SQLite's online snapshot API and works while the router is running. It includes pending turns, stored completions, approved examples, evaluations, and active route records. `restore` verifies the backup and requires a new directory. Neither command overwrites its destination. Start the router with `LEARN_STATE` pointing at the restored directory after checking it. Keep config, oracle files, and checkpoint files separately if you want a complete deployment recovery.
