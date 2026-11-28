# Evaluating Inkling Light experiments

Every experiment under `light/` needs an end-to-end benchmark through Pocket Mai (`pmai`) on real coding work before drawing a conclusion or recommending a default.

1. Pick a real repository task with a reproducible starting point. Record the repository revision, user request and observable success condition. For a historical bug, confirm that the original fails and the upstream fix passes the regression check. Keep the upstream fix and held-out answers outside the agent's workspace.
2. Run the current baseline and candidate through the actual `pmai` CLI with its file and tool calls. Match the workload, model, budgets, cache conditions and permissions. Record any differences. Keep kernel timings, direct HTTP replays and synthetic fixtures as supporting diagnostics.
3. Inspect a real failure or measured bottleneck, tune the experiment, and rerun the baseline comparison. State what changed and why. Distinguish the tuning case from held-out cases or reruns. Preserve negative results and include timeouts, incorrect answers and retries.
4. Score the result independently. For edits, inspect the on-disk diff and run the project's relevant tests. For factual or tool tasks, verify claims against repository contents or recorded tool results. Measure wall time to a correct result and success rate. Include provider-reported tokens and tok/s when evaluating inference speed, with the timing interval and token counts identified.
5. Record the reproduction command, settings, case provenance, raw results, and baseline/candidate/tuned comparison in a dedicated `light/doc/experiment-<name>.md` file for each experiment. Link the note and its result from `light/doc/experiments.md`. When multiple experiments share a control, link the same raw run from each note. Say whether the current evidence supports adopting, revising or dropping the change. Label unrun directions as proposals.

The [experiment log](doc/experiments.md) contains the current proposals and measured trials.
