"""Grade complete-file replies, their extracted contents and the cost of the real Pocket Mai work."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from compare_agent_replays import requests_for_attempt, server_calls
from pmai_benchmark import edit_source, middle_edit_expected, single_fenced_block
from pmai_edit_benchmark import check_script, docker_command, grade, shell_block


def measured(attempt, ledger, seconds):
    requests = requests_for_attempt(ledger, attempt)
    if not requests or not all(r.get("prompt_sha256") and r.get("output_sha256") for r in requests):
        raise ValueError("The client must have a complete request ledger and server token traces")
    tokens = attempt["usage"]["outputTokens"]
    return dict(cli_s=seconds, output_tokens=tokens, output_tok_per_cli_s=round(tokens / seconds, 3),
                rendered=[r["prompt_sha256"] for r in requests], generated=[r["output_sha256"] for r in requests],
                cached_tokens=[int(r["cached_tokens"]) for r in requests])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--trial", choices=("gate", "receipt"), required=True)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--image", default="vllm:r38.3.arm64-sbsa-cu130-24.04-build-essential")
    args = p.parse_args()
    gate = args.trial == "gate"
    lanes = ("stock-open", "n128k64", "stock-close") if gate else ("open", "eof", "bytes", "close")
    rows, code_checks, setups, receipts = {}, {}, {}, {}
    for lane in lanes:
        prefix = "source-gate-" + lane
        log = server_calls(args.logs / ((prefix if gate else "receipt-builds") + "-server.log"))
        for task in ("acr", "toml"):
            name = prefix + "-" + task if gate else f"read-receipt-{task}-{lane}"
            doc = json.loads((args.results / (name + ".json")).read_text())
            if not gate:
                receipt = doc["read_receipt"]
                mode = lane if lane in ("eof", "bytes") else "stock"
                observations = receipt["requests"]
                if receipt["mode"] != mode or not observations or any(
                        entry["annotated"] != bool(entry["complete_read_ids"] and mode != "stock")
                        for entry in observations):
                    raise ValueError(f"The actual receipt differs from the requested treatment in {name}")
                receipts[name] = dict(mode=mode, reference_sha256=receipt["reference_sha256"],
                                      reference_bytes=receipt["reference_bytes"], requests=len(observations),
                                      unique_complete_reads=len({key for entry in observations for key in entry["complete_read_ids"]}),
                                      annotated_requests=sum(entry["annotated"] for entry in observations))
            if doc["sampler"] != "auto" or doc["copy_policy"] != "last":
                raise ValueError(f"Unexpected generation settings in {name}")
            if task == "acr":
                case, = doc["runs"]
                if case["case"] != "depth_flags" or doc["edit"] != "output" or doc["output_envelope"] != "strict":
                    raise ValueError(f"Expected the historical acr full-script task in {name}")
                if gate and doc["health"].get("source_gate_tile", "stock") != ("n128k64" if lane == "n128k64" else "stock"):
                    raise ValueError(f"Wrong serving tile for {name}")
                pinned = [case["parent"], case["fix"], case["working_directory"], doc["tokens"], doc["pmai"]]
                result = []
                for a in case["attempts"]:
                    source = shell_block(a["answer"], "one-block")
                    digest = sha256(source.encode()).hexdigest() if source else None
                    if source and digest not in code_checks:
                        checks = grade(source.encode(), check_script("depth_flags", "", False), docker_command(), args.image)
                        code_checks[digest] = {k: v["code"] for k, v in checks.items()}
                    result.append(dict(stage=a["stage"], passed=a["passed"], extracted_sha256=digest,
                                       accepted_envelope=a["reply_applied"], intact=a["intact"],
                                       tests={k: v["code"] for k, v in a["tests"].items()}, graded_wall_s=a["graded_wall_s"],
                                       **measured(a, log, a["cli_s"])))
            else:
                src = edit_source(doc["edit_sections"])
                expected = middle_edit_expected(src, doc["edit_sections"] // 2)
                pinned = [doc["fixture_sha256"], doc["prompt"], doc["working_directory"], doc["max_tokens"], doc["client"]]
                if len(doc["runs"]) != 2 or sha256(src.encode()).hexdigest() != doc["fixture_sha256"]:
                    raise ValueError(f"Wrong repeat count or fixture in {name}")
                result = []
                for a in doc["runs"]:
                    usage = dict(callCount=a["model_requests"], inputTokens=a["input_tokens"], outputTokens=a["completion_tokens"])
                    ledger = dict(last_completion_id=a["last_request"]["completionID"], usage=usage)
                    result.append(dict(run=a["run"], passed=a["passed"], extracted_exact=single_fenced_block(a["answer"], ("", "toml")) == expected,
                                       reports_truncation="truncat" in a["answer"].lower(), facts=a["facts"],
                                       **measured(ledger, log, a["wall_s"])))
            if pinned != setups.setdefault(task, pinned):
                raise ValueError(f"Inputs, workspace, client or budgets changed in {name}")
            rows[name] = result
    result = dict(runs=rows, extracted_script_checks=code_checks, inputs=setups)
    if receipts:
        result["receipts"] = receipts
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
