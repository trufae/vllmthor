"""Measure compact Qwen4 token counts and export exact ID lists without copying weights."""

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer

from qwen4_chars import MODES, character_ids
from safe_model import convert
from thor_latin import latin_vocabulary, select_vocabulary
from weights import read_json


def measure(source, mode, docs, original, draft, output):
    args = SimpleNamespace(
        source=source,
        qwen4_ple=True,
        keep_ids=character_ids(source, mode),
        keep_chars=set(),
        profile="latin",
        base_limit=None,
    )
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        plan = convert(args, target, metadata_only=True)
        tokenizer = Tokenizer.from_file(str(target / "tokenizer.json"))
        shortlist = select_vocabulary(read_json(target / "tokenizer.json"))
        if [plan.sel.ids[i] for i in shortlist] != draft:
            raise ValueError(f"{mode} changes the draft shortlist")
    stats = {}
    for path in docs:
        text = path.read_text(encoding="utf-8")
        before = original.encode(text, add_special_tokens=False).ids
        after = tokenizer.encode(text, add_special_tokens=False).ids
        if tokenizer.decode(after, skip_special_tokens=False) != text:
            raise ValueError(f"{mode} failed to round trip {path}")
        stats[path.name] = {
            "original": len(before),
            "compact": len(after),
            "identical": before == [plan.sel.ids[i] for i in after],
        }
    (output / f"{mode}-removed.json").write_text(
        json.dumps(plan.sel.removed_ids) + "\n"
    )
    return {
        "entries": tokenizer.get_vocab_size(),
        "draft_candidates": len(draft),
        "texts": stats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("texts", type=Path, nargs="+")
    args = parser.parse_args()
    if len(set(p.name for p in args.texts)) != len(args.texts):
        parser.error("provide unique document filenames")
    args.output.mkdir(exist_ok=True, parents=True)
    vocab = args.source / "tokenizer-compat/tokenizer.json"
    orig = Tokenizer.from_file(str(vocab))
    draft = latin_vocabulary(vocab)
    results = {}
    for mode in MODES:
        row = measure(args.source, mode, args.texts, orig, draft, args.output)
        results[mode] = row
        print(
            mode,
            row["entries"],
            {name: item["compact"] for name, item in row["texts"].items()},
            flush=True,
        )
    (args.output / "chars.json").write_text(json.dumps(results, indent=2) + "\n")
