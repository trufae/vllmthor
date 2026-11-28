# Patch, test and repair on historical sdb bugs

The repository benchmark exports the parent of each fix into a fresh workspace. Pocket Mai can grep, read ranges and patch files. The runner builds the edited C file in a separate checkout, executes a CLI diagnostic, and grades it with the upstream regression script and the existing database deletion test. A pass requires a changed target file, an otherwise intact workspace, a successful agent exit and passing checks. Both unmodified parents failed their diagnostics and upstream regression scripts. Both reference fixes passed. [Runner](../pmai_repo_benchmark.py) · [Terminal option regression](https://github.com/radareorg/sdb/commit/070d0bd5e3f78a15535a9e0aa602c8ff34a4067e) · [Recursive filename regression](https://github.com/radareorg/sdb/commit/105c54560e8a23b7699112fad5bc7416aa20fbe1)

- **Terminal flags.** The parent printed the version followed by usage and exited with status 1. The public diagnostic checks `sdb -v`. The upstream script also checks help, error handling, base64 and JSON output.
- **Recursive output.** On a real `.sdb.txt` input, the parent generated `palette.sdc` where the build expected `palette.c`. The public diagnostic checks the local output files. The upstream script also exercises `SDB_OUTPUT_DIR`, compiles and runs the generated C and queries the resulting database.

The baseline asks for a patch and supplies the real diagnostic after a failure. The tuned workflow also puts the original failure in the first prompt and names the available navigation and patch tools. On the first baseline terminal-flags run the agent searched for unavailable tools and ran into the output cap. Each profile has the same seven-turn, six-tool-call, 2,048-token-per-turn and 180-second-per-attempt limits. Only the public diagnostic can trigger a repair. The upstream regression outputs stay outside the chat.

| Historical sdb workflow | Terminal flags | Recursive filenames | Total task time | Provider output / wall time |
| --- | --- | --- | ---: | ---: |
| First patch only | Fail | Fail | 160.14 s | 8,783 tokens / 54.8 tok/s |
| Add one repair with the failing diagnostic | Fail | Fail | 313.93 s | 18,295 tokens / 58.3 tok/s |
| Give the reproduction and file-tool guidance up front, then allow one diagnostic repair | Fail | Pass on repair | 132.62 s | 8,140 tokens / 61.4 tok/s |

Times are summed across both tasks, including unsuccessful attempts, builds and the public diagnostics. The tuned arm includes the cost of obtaining the initial diagnostics. Provider counts include reasoning and tool calls across all turns. Grading with withheld regression tests and preparing the reference snapshots are outside the timed path. Each case ran once per profile on the same running Thor, in opposite orders with fresh workspace paths. The engine's caches could warm between runs. [Baseline records](../results/patch-sdb.json) · [Tuned records](../results/patch-sdb-tuned.json)

**Decision.** Keep the tuned workflow experimental. On recursive filenames, the first tuned attempt only inspected the sources. Its repair changed `src/tool.c` and finished the task in **50.36 s** including the first attempt. Reapplying the saved diff to a fresh parent checkout reproduced the passing CLI, generated-C and database checks. On terminal flags, both tuned attempts spent their tool budgets inspecting the file and left it unchanged after **82.26 s**. All four baseline CLI invocations exited successfully and also left their target files unchanged. The evidence supports checking the diff and executing the tests before reporting success. Two defects in one project leave the effect on general coding performance open.

Reproduce with a local clone containing the pinned commits, a C compiler, GNU Make, Pocket Mai and a running Light server. The second command reverses case order.

```bash
python3 light/experiments/pmai_repo_benchmark.py /tmp/sdb-baseline.json --repo /path/to/sdb
python3 light/experiments/pmai_repo_benchmark.py /tmp/sdb-tuned.json --repo /path/to/sdb --diagnose-first --tasks recursive_output terminal_flags
```
