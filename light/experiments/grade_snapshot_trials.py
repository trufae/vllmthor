"""Join live snapshot answers, test-revision facts and first-request cache observations."""

import argparse
import json
from pathlib import Path

from compare_agent_replays import requests_for_attempt, server_calls
from pmai_claim_benchmark import grade
from pmai_snapshot_benchmark import CHANGE, EXPECTED, PARENT, QUESTION


def score(report, audit, log):
    if report["health"]["revision"] != audit["model_revision"] or report["pmai"] != audit["pmai"]:
        raise ValueError("The client or checkpoint differs from the captured requests")
    captures = {(r["size"], r["stage"]): r for r in audit["runs"] if r["layout"] == report["layout"]}
    cases = {}
    budget = report.get("output_tokens_per_request", 384)
    for r in report["runs"]:
        size, stage = r["size"], r["stage"]
        reference = captures[size, stage]
        revision = CHANGE if stage in ("edited", "edited-warm") else PARENT
        if (stage in cases.get(size, {}) or r["prompt"] != QUESTION or r["revision"] != revision
                or any(r[k] != reference[k] for k in ("source_sha256", "revision", "source_tokens"))):
            raise ValueError(f"Unmatched snapshot evidence at {size}/{stage}")
        g = grade(r["answer"], EXPECTED[revision])
        g["passed"] &= r["returncode"] == 0
        stale = [k for k, v in g["wrong"].items()
                 if revision == CHANGE and EXPECTED[PARENT][k] != EXPECTED[CHANGE][k]
                 and v["observed"] == EXPECTED[PARENT][k]]
        if g != r["grade"] or stale != r["stale"]:
            raise ValueError(f"Saved factual grade disagrees at {size}/{stage}")
        requests = requests_for_attempt(log, r)
        first = requests[0] if requests else {}
        if r["returncode"] == 0 and not first.get("prompt_sha256"):
            raise ValueError(f"Missing opening token trace at {size}/{stage}")
        if any(int(call["max_tokens"]) != budget for call in requests or ()):
            raise ValueError(f"Provider received a different output allowance at {size}/{stage}")
        digest = first.get("prompt_sha256")
        hit_count = first.get("cached_tokens")
        usage = r["usage"]
        samples = usage.get("firstTokenSampleCount", 0)
        cases.setdefault(size, {})[stage] = dict(
            grade=g, stale=stale, returncode=r["returncode"], cli_s=r["cli_s"], tool_calls=r["calls"],
            tool_errors=sum(record["error"] is True for record in r["tool_records"]),
            provider_calls=usage["callCount"], output_tokens=usage["outputTokens"],
            reasoning_tokens=usage.get("reasoningTokens"),
            requests=[{k: call.get(k) for k in ("prompt_sha256", "output_sha256", "cached_tokens", "finish_reason")}
                      for call in requests or ()],
            output_tok_per_cli_s=round(usage["outputTokens"] / r["cli_s"], 2),
            mean_first_token_s=round(usage["firstTokenSecondsTotal"] / samples, 3) if samples else None,
            first_prompt_tokens=int(first["prompt_tokens"]) if first else None,
            first_cached_tokens=int(hit_count) if hit_count not in (None, "None") else None,
            first_prompt_sha256=digest, reference_prompt_sha256=reference.get("prompt_ids_sha256"),
            matches_captured_ids=(digest == reference.get("prompt_ids_sha256")) if digest else None)
    if not cases or any(set(stages) != {"cold", "warm", "edited", "edited-warm"} for stages in cases.values()):
        raise ValueError("Each source size requires all four revision/cache stages")
    health = report["health"]
    return dict(layout=report["layout"], model=health["revision"], output_tokens_per_request=budget,
                attention_kv=health.get("attention_kv", "bf16"), target_adapter=health.get("target_adapter"),
                client=report["pmai"], engine={name: health.get(name) for name in (
                    "draft_depth", "draft_vocab", "draft_sampling", "adaptive_depth_window", "draft_vocab_refresh",
                    "draft_code_rows", "proposal_head", "source_verify_width", "generation_defaults")}, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--input-audit", type=Path, default=Path(__file__).parent / "results/snapshot-provider-inputs.json")
    args = parser.parse_args()
    result = score(json.loads(args.report.read_bytes()), json.loads(args.input_audit.read_bytes()),
                   server_calls(args.server_log))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
