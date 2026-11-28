# When Pocket Mai exits successfully with an empty answer

In nine engine runs on the same five pinned sdb and acr bugs, Pocket Mai exited with status zero 80 times. **Seventeen of those attempts printed no final answer.** Seven ended at a model output limit. Ten ended on a tool call. Four of the latter changed the diff. One of the four passed the project checks but made the public sdb API exit its caller. None of the seventeen produced a fix that passed independent review. [Nine matched engine configurations](experiment-matched-coding-outcomes.md) · [Individual outcomes, final request IDs and stop reasons](../results/pmai-empty-client-exits.json)

| Last model response in an empty, zero-exit attempt | Attempts | Changed the diff during that attempt | Project passes | Passes after independent review |
| --- | ---: | ---: | ---: | ---: |
| Output limit | 7 | 0 | 0 | 0 |
| Tool call | 10 | 4 | 1 | 0 |

The 17 attempts consumed 119,314 generated tokens in 1,894.34 CLI seconds, or 62.99 output tokens per CLI second. This measures the total cost of those attempts. It does not estimate time recoverable by a client patch. The other 63 successful client exits printed text. One additional attempt timed out. All of the empty answers occurred on two repeated repository bugs, terminal flags and checkout reuse. [Public library return-path regression](experiment-claim-audit.md#a-passing-terminal-command-can-terminate-its-library-caller)

For automated coding runs, expose whether a final answer was delivered, the last provider stop reason, the client loop stop reason when known, and the tool effects the client actually observed. A tool call as the final provider event can leave a real change on disk. A caller deciding whether to retry can inspect that change and run the relevant test. When the task requires an answer, an empty stdout and process exit zero are insufficient to mark it complete.

### Reproduction on both Swift builds

The installed client and local build at `1f9516ed` each ran four prescribed trajectories against the same pinned acr source. With one allowed model turn, a reasoning-only length stop and a valid file read each produced status 0 and empty stdout. With two turns, the same read followed by a final answer printed that answer on both clients. An immediate text reply also printed normally with one turn. Every read matched the content hash from the original model-driven edit. This replay tests CLI signaling. Its provider supplies the replies. [Eight CLI captures](../results/pmai-empty-exit-replay.json) · [Replay](../check_pmai_exit_replay.py)

On rechecking the stderr handling, the benchmark's normal wrapper had discarded stderr for successful exits. With stderr preserved, both the original installed binary and the new `969efcb8` binary printed a model-turn-limit warning in both prescribed one-turn pauses. Both still returned status zero with empty stdout. A human already has the reason on stderr. An automated caller could use the same reason as structured data. [Fresh captures from both executables](../results/pmai-installed-empty-exits.json)

The Swift runtime already puts the limit that paused a run in `AgentResult.interruption`, along with the tool count and transcript. On an interrupted run the top-level terminal writer suppresses the fallback reply, and the progress display labels the run paused when enabled. Carry this available information to a machine-readable one-shot result, preserving ordinary final text for existing callers. The recorded provider stop describes the last model response. Only the client knows its exact loop termination reason.

On a separate sdb source question that required only a JSON reply, both 384-token controls returned 0/4 answers and took 62.89–63.55 s. Raising the per-request allowance to 768 gave 4/4 correct answers in 33.32 s. Raising it again to 1,536 gave identical model inputs and outputs on all five calls. That concrete recovery applies to the measured question. A tool-ending edit needs its own recovery decision. [Budget comparison](experiment-snapshot-answer-budget.md)

The audit uses the nine launches whose initial input token IDs, cache counts and client budgets matched across five coding tasks and twelve questions. The scoring joins the final completion ID and full usage ledger to the server log, compares each diff with that of the preceding attempt on the same task, and reuses the independent grading rules. These are observations from real CLI runs on multiple engine settings. The proposed structured outcome has yet to be trialled in Swift. [Audit](../check_empty_client_exits.py)

```sh
python3 light/experiments/check_empty_client_exits.py light/experiments/results/pmai-empty-client-exits.json --logs "$LIGHT_TRIAL_LOGS"
python3 light/experiments/check_pmai_exit_replay.py /tmp/pmai-empty-exit-replay.json --candidate "$HOME/prg/pmai/MaiCore/.build/debug/pmai"
```
