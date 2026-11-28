"""Measure the fewest DSpark verifier blocks a fixed shortlist permits on recorded output IDs."""

import _light_path

import argparse
import hashlib
import json
from pathlib import Path


def fewest_blocks(tokens, allowed, depth):
    # Give the decoder the first prefill token for free. Each subsequent block can
    # match at most depth draft tokens, followed by one unconstrained target token.
    start = 1
    blocks = 0
    while start < len(tokens):
        end = start
        while end < min(start + depth, len(tokens)) and (allowed is None or tokens[end] in allowed):
            end += 1
        start = end + 1
        blocks += 1
    return blocks


def measure(path, candidates, revision):
    data = json.loads(path.read_text())
    health = data["light"]
    depth = health["draft_depth"]
    if (health["revision"] != revision or health["draft_vocab"] not in (0, 32768)
            or health.get("draft_vocab_refresh") or health.get("adaptive_depth_window")
            or any(r["arm"] != "checked" for r in data["records"])):
        raise ValueError(f"Expected a checked replay with a fixed vocabulary and depth in {path}")
    active = str(health.get("draft_code_rows", 0)) if health["draft_vocab"] else "full"
    result = {}
    for name, prompt in data["prompts"].items():
        records = [r for r in data["records"] if r["prompt"] == name and r["arm"] == "checked"]
        outputs = {r["digest"]: r["token_ids"] for r in records if "token_ids" in r}
        for digest, ids in outputs.items():
            if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != digest:
                raise ValueError(f"Recorded output digest differs in {path}: {name}")
        sequences = [outputs[r["digest"]] for r in records]
        if not records or any(len(seq) != r["tokens"] for seq, r in zip(sequences, records, strict=True)):
            raise ValueError(f"Missing or truncated checked output in {path}: {name}")
        shortlists = {label: set(vocab.base_tokens(prompt["ids"])) for label, vocab in candidates.items()}
        shortlists["full"] = None
        totals = {}
        for label, allowed in shortlists.items():
            totals[label] = {
                "outside": sum(t not in allowed for seq in sequences for t in seq) if allowed is not None else 0,
                "minimum_blocks": sum(fewest_blocks(seq, allowed, depth) for seq in sequences),
            }
        observed = prompt["draft_counters_after"]["blocks"] - prompt["draft_counters_before"]["blocks"]
        if observed < totals[active]["minimum_blocks"]:
            raise ValueError(f"The measured verifier block count is below the oracle on {path}: {name}")
        result[name] = dict(repeats=len(records), tokens=sum(map(len, sequences)), output_digests=list(outputs),
                            measured_blocks=observed, oracle=totals)
    return dict(active_rows=active, draft_depth=depth, prompts=result)


def main():
    from verified_vocab import DraftVocabulary

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checked", type=Path, nargs="+")
    args = parser.parse_args()
    prior = Path(__file__).parent / "results/code-vocab-prior.json"
    revision = json.loads(prior.read_text())["revision"]
    candidates = {}
    for rows in (0, 256, 1024, 4096):
        vocab = DraftVocabulary(32768)
        if rows:
            vocab.add_code_rows(rows, revision)
        candidates[str(rows)] = vocab
    result = dict(shortlist_size=32768, prior_sha256=hashlib.sha256(prior.read_bytes()).hexdigest(),
                  runs={p.name: measure(p, candidates, revision) for p in args.checked})
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
