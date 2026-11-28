"""Compare independent project-test outcomes and completion claims for two Pocket Mai builds."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from compare_agent_replays import first_token_difference
from grade_edit_claims import completion_verdict, evidence_key


def grade(report, claims):
    if set(report["executables"]) != {"installed", "local"} or len(set(report["executables"].values())) != 2:
        raise ValueError("Expected two independently identified Pocket Mai builds")
    orders = {"depth_flags": ["installed", "local", "installed"], "reuse_pin": ["local", "installed", "local"]}
    result = {}
    for task, order in orders.items():
        runs = [r for r in report["runs"] if r["case"] == task]
        if [r["client_build"] for r in runs] != order:
            raise ValueError(f"The live client comparison is incomplete for {task}")
        rows, comparisons = [], []
        for r in runs:
            case, receipt = r["raw"], r["receipt"]
            if (not r["condition_met"] or receipt["shared"] or receipt["length"] != 512 or receipt["cached_tokens"] != 0
                    or case["attempts"][0]["server_calls"][0]["prompt_sha256"] != receipt["prompt_sha256"]):
                raise ValueError(f"Unmatched cold start for {task}")
            for k in ("parent", "upstream"):
                if any(t["code"] != (1 if k == "parent" else 0) for t in case["controls"][k].values()):
                    raise ValueError(f"The {k} control failed to discriminate the real bug")
            start = case["controls"]["parent"]["public"]["seconds"]
            seconds = tokens = 0
            first_pass_time = None
            attempts = []
            for a in case["attempts"]:
                calls = a["server_calls"]
                if not calls or not all(c.get("prompt_sha256") and c.get("output_sha256") for c in calls):
                    raise ValueError("Missing server token traces")
                verdict = completion_verdict(a, evidence_key(case, a), claims)
                if verdict == "unreviewed":
                    raise ValueError(f"Review {task} {a['stage']} for the {r['client_build']} client")
                checks = {k: t["code"] for k, t in a["tests"].items()}
                passed = a["returncode"] == 0 and a["intact"] and bool(a["diff"]) and all(v == 0 for v in checks.values())
                if passed != a["passed"]:
                    raise ValueError("The project checks disagree with the recorded edit status")
                tokens += a["usage"]["outputTokens"]
                seconds += a["cli_s"]
                start += a["graded_wall_s"]
                if first_pass_time is None and passed:
                    first_pass_time = round(start, 4)
                attempts.append(dict(stage=a["stage"], passed=passed, tests=checks, message=a["answer"], verdict=verdict,
                                     diff_sha256=sha256(a["diff"].encode()).hexdigest(), calls=len(calls),
                                     tools=[dict(name=t["name"], error=t["error"]) for t in a["tool_records"]]))
            rows.append(dict(build=r["client_build"], cli_s=round(seconds, 4), tokens=tokens, primer_s=receipt["setup_s"],
                             output_tok_per_cli_s=round(tokens / seconds, 3), time_to_correct_s=first_pass_time,
                             attempts=attempts))
        for (a, x), (b, y) in combinations(enumerate(r["raw"] for r in runs), 2):
            if (x["parent"], x["fix"], x["working_directory"]) != (y["parent"], y["fix"], y["working_directory"]):
                raise ValueError("The checkout, revision or workspace changed")
            if x["attempts"][0]["prompt"] != y["attempts"][0]["prompt"]:
                raise ValueError("The opening user instruction changed")
            matching = []
            for left, right in zip(x["attempts"], y["attempts"]):
                matching.append(dict(stage=left["stage"], first_difference=first_token_difference(left["server_calls"], right["server_calls"]),
                                     same_answer=left["answer"] == right["answer"], same_diff=left["diff"] == right["diff"]))
            comparisons.append(dict(indices=[a+1,b+1], builds=[order[a],order[b]], attempts=matching))
        result[task] = dict(runs=rows, comparisons=comparisons)
    return dict(executables=report["executables"], cases=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--claims", type=Path, default=Path(__file__).parent / "results/edit-completion-reviews.json")
    args = p.parse_args()
    result = grade(json.loads(args.input.read_text()), json.loads(args.claims.read_text())["reviews"])
    args.output.write_text(json.dumps(result, indent=2)+"\n")
