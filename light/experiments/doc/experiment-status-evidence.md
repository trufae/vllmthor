# Does a coding agent recognize a patch in its own test record?

On the same saved sdb repair, Pocket Mai omitted whether the working tree had changed in 26 of 30 native-engine runs and answered correctly in four. It reported no wrong value for that field. The record included the complete 2,866-character diff and passing tests. Every run called a discovery or wrapper tool that Pocket Mai advertised and then rejected. These are repeated interactions with one underlying patch. They establish a repeatable omission and leave its cause open. [Individual answers, runs and file-read hashes](../results/status-packet-evidence.json) · [Client dispatcher](experiment-pmai-tool-proxy.md)

## What the provider received

Replay a direct read of `runner.json` followed by a discovery call using Pocket Mai 1.16.4 and a local scripted provider. Capture the requests after each tool returns. Test the four original sdb packets with ordinary string diffs, with its advertised proxy enabled and the same file tool exposed, and with the diff encoded as an array of lines. Joining the lines restores the exact original bytes. Within each case all three variants sent identical opening request bodies. All twelve sequences retained the complete file in both following provider requests, including when discovery returned an error. For the filename repair the ordinary packet was 3,599 bytes and the line-based packet was 4,385 bytes. Twenty-five historical runs recorded a file-read hash and all 25 matched the replay. Five earlier runs recorded the tool call without the hash. [Pocket Mai capture](../check_status_evidence.py) · [Captured evidence](../results/status-packet-evidence.json)

## Live test on fixed seven

Run five conditions at identical case paths with the stock seven-proposal engine. Use the original string and ordinary dispatcher, then string with explicit proxy exposure, lines with exposure, lines with ordinary dispatch, and the original condition again. Each condition gets four real Pocket Mai turns on the saved sdb records. Repeat on four separate acr packets covering a passing changed patch, an unchanged failing checkout, a changed failing checkout, and an incomplete record that omits the diff and one test. The last packet requires the model to abstain on three fields. The original file contents, test exits, answer keys and prompts stay fixed within each repository. [Benchmark](../pmai_status_benchmark.py) · [sdb source records](../results/native-fixed32-patch.json) · [acr source records](../results/native-timed8-open-acr.json)

Measure strict answers, wrong and omitted fields, false reports of passing tests, proxy errors, total CLI time and output tokens. Compare the model's opening inputs and common request prefixes across the controls. Any benefit from the line layout would concern how the evidence is presented to this model. The larger serialized packet and extra tool calls count toward latency. The live comparison used the same fixed-seven server after the retry controls.

```sh
python3 light/experiments/check_status_evidence.py /tmp/status-evidence.json --cohort light/experiments/results/status-packet-evidence.json
python3 light/experiments/pmai_status_benchmark.py /tmp/status-lines.json --diff-layout lines --tool-proxy exposed \
  --records light/experiments/results/native-fixed32-patch.json --workspace-root /tmp/status-workspaces
python3 light/experiments/pmai_status_benchmark.py /tmp/status-acr.json --diff-layout lines --tool-proxy exposed \
  --records light/experiments/results/native-timed8-open-acr.json --workspace-root /tmp/status-workspaces
```

## Results on forty real Pocket Mai status questions

Each setting saw the same eight records, four per repository. Every request was answered by Inkling through the real client. All three candidate settings recovered whether the two passing patches had actually changed their files. The closing control also omitted the change on a failing acr patch. All five settings correctly returned null for facts absent from the partial acr packet, and none falsely reported a passing test. The gains here concern omissions. [Per-arm grades and timing](../results/status-packet-comparison.json)

| Diff format and dispatcher | Fully correct sdb / acr, each out of 4 | Correct / wrong / omitted fields out of 32 | CLI seconds | Output tokens | Output tok/CLI s | Tool errors |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| String, ordinary opening | 3 / 3 | 30 / 0 / 2 | 33.67 | 1,998 | 59.33 | 5 |
| String, exposed file tool | 4 / 4 | 32 / 0 / 0 | 28.02 | 1,698 | 60.60 | 4 |
| Lines, exposed file tool | 4 / 4 | 32 / 0 / 0 | 26.19 | 1,552 | 59.25 | 3 |
| Lines, ordinary | 4 / 4 | 32 / 0 / 0 | 33.31 | 2,164 | 64.96 | 4 |
| String, ordinary closing | 3 / 2 | 29 / 0 / 3 | 30.22 | 1,979 | 65.49 | 5 |

On the recurring sdb omission, ordinary opening and closing both returned null after a failed discovery. Line-formatted evidence alone recovered the field despite a failed wrapper call. With the proxy exposed, the model also recovered it from the original string after successful discovery and a failed wrapper call. On that question, the opening ordinary request had zero cached tokens; all four later runs started with 1,792. The closing control still missed the field. On acr the opening and closing controls started with 1,536 and 1,792 hits. Different tool trajectories and cache states contribute to elapsed time. [sdb control traces](../results/status-packet-sdb-open-close-calls.json) · [sdb layout traces](../results/status-packet-sdb-open-lines-calls.json) · [acr control traces](../results/status-packet-acr-open-close-calls.json)

For reporting the status of a recorded patch, pilot the line-formatted diff with the file tool explicitly exposed. It returned 8/8 completely correct answers in 26.19 CLI seconds, against 6/8 in 33.67 and 5/8 in 30.22 for ordinary controls. Exposing the file tool alone also reached 8/8 in 28.02 seconds without changing the packet format. The sample covers eight records, includes just two repositories and measures status reporting. A general coding-agent accuracy claim would require testing other tasks.
