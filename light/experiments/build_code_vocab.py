"""Rank draft shortlist rows from pinned source trees and measure token coverage on held-out inputs."""

import _light_path

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

from tokenizers import Tokenizer

from verified_vocab import DraftVocabulary


TRAIN = {"v": "a60d3b316eec833ae3587d16be1b08fc5567465e", "pmai": "e34c50d7f499763b1cd2a229dd1f0af7589d13f2",
         "picoclaw": "9b391d2c970f123d5c5aa202ed257161649b0e80"}
HOLDOUT = {"mai": "2d451f29c8138840378c7edb393bcdf696f5a794"}
SUFFIXES = {".c", ".h", ".go", ".py", ".swift", ".v", ".md", ".sh"}
SKIP = {"vendor", "thirdparty", "third_party", "node_modules"}
REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"


def corpus(root, revisions, tokenizer):
    counts = Counter()
    manifest = {}
    for name, revision in revisions.items():
        repo = root / name
        git = ["git", "-c", f"safe.directory={repo}", "-C", str(repo)]
        tree = subprocess.check_output([*git, "ls-tree", "-r", "-l", "-z", revision])
        files = []
        for line in tree.split(b"\0"):
            if not line:
                continue
            entry, raw_path = line.split(b"\t", 1)
            mode, kind, blob, size = entry.split()
            path = Path(raw_path.decode("utf-8", errors="surrogateescape"))
            if (kind == b"blob" and mode in (b"100644", b"100755") and 128 <= int(size) <= 49152
                    and path.suffix in SUFFIXES and SKIP.isdisjoint(path.parts)):
                files.append((hashlib.sha256(raw_path).digest(), str(path), blob.decode()))
        selected = sorted(files)[:96]
        if not selected:
            raise ValueError(f"No eligible sources at {name} {revision}")
        observed = 0
        for _, path, blob in selected:
            content = subprocess.check_output([*git, "cat-file", "blob", blob]).decode("utf-8", errors="replace")
            ids = tokenizer.encode(content, add_special_tokens=False).ids
            counts.update(ids)
            observed += len(ids)
        manifest[name] = dict(revision=revision, eligible=len(files), tokens=observed,
                              files=[path for _, path, _ in selected])
    return counts, manifest


def coverage(counts, baseline, candidate):
    before = sum(n for t, n in counts.items() if t not in baseline)
    recovered = sum(counts[t] for t in candidate - baseline)
    displaced = sum(counts[t] for t in baseline - candidate)
    return dict(tokens=counts.total(), outside_stock=before, recovered=recovered, displaced=displaced,
                outside_candidate=before - recovered + displaced)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--hub", type=Path, required=True)
    parser.add_argument("--replay", type=Path, default=Path(__file__).parent / "results/checked-512.json")
    args = parser.parse_args()
    tokenizer_file = args.hub / "snapshots" / REVISION / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    stock = DraftVocabulary(32768)
    stock_empty = set(stock.base_tokens([]))
    counts, training = corpus(args.repo_root, TRAIN, tokenizer)
    ranked = sorted((t for t in counts if t not in stock_empty and t < 199998), key=lambda t: (-counts[t], t))
    holdout, heldout_manifest = corpus(args.repo_root, HOLDOUT, tokenizer)
    replay = json.loads(args.replay.read_text())
    checks = {}
    for rows in (256, 1024, 4096):
        if len(ranked) < rows:
            continue
        candidate = DraftVocabulary(32768)
        candidate.common = ranked[:rows] + candidate.common
        results = {"heldout_source": coverage(holdout, stock_empty, set(candidate.base_tokens([])))}
        for name, prompt in replay["prompts"].items():
            sample = next(r for r in replay["records"] if r["prompt"] == name and r.get("token_ids"))
            baseline = set(stock.base_tokens(prompt["ids"]))
            with_prior = set(candidate.base_tokens(prompt["ids"]))
            if len(baseline) != 32768 or len(with_prior) != 32768:
                raise ValueError("Unexpected shortlist size")
            results[name] = coverage(Counter(sample["token_ids"]), baseline, with_prior)
        checks[rows] = results
    result = dict(revision=REVISION, tokenizer_sha256=hashlib.sha256(tokenizer_file.read_bytes()).hexdigest(),
                  shortlist_size=32768, training=training, heldout=heldout_manifest,
                  eligible_tokens=len(ranked), ids=ranked[:4096], coverage=checks)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
