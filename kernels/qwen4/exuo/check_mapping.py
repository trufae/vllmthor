"""Audit Thor's draft shortlist, tokenizer and a sample of the PLE table offline."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from verify import safetensors
from verify_qwen4 import check_special_ids
from weights import read_json
import ple_nvfp4 as ple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tuning"))
from thor_latin import latin_vocabulary, select_vocabulary


def audit(source, target, texts):
    original = source / "tokenizer-compat/tokenizer.json"
    compact = target / "tokenizer.json"
    ids = read_json(target / "decn.json")["new_to_old"]
    check_special_ids(source, target, ids)
    candidates = select_vocabulary(read_json(compact))
    if [ids[i] for i in candidates] != latin_vocabulary(original):
        raise ValueError("compact draft shortlist differs from source ID sequence")
    before, after = [Tokenizer.from_file(str(p)) for p in (original, compact)]
    files = []
    for path in texts:
        text = path.read_text(encoding="utf-8")
        full, small = [
            t.encode(text, add_special_tokens=False).ids for t in (before, after)
        ]
        files.append(
            dict(
                file=path.name,
                original=len(full),
                compact=len(small),
                identical=full == [ids[i] for i in small],
                roundtrip=after.decode(small, skip_special_tokens=False) == text,
            )
        )
    return dict(candidates=len(candidates), files=files)


def sample_table(source, target):
    # Decode a window at a different offset in each shard, independently of
    # the export lookup table. This is a numeric check, not an accuracy score.
    old, new = (dict(safetensors(path)) for path in (source, target))
    formats = read_json(target / "config.json")["text_config"]
    fp4 = formats.get("ple_embedding_dtype") == "nvfp4"
    global_old = float(old[ple.GLOBAL][2].view("<f4")[0])
    global_new = float(new[ple.GLOBAL + ("_2" if fp4 else "")][2].view("<f4")[0])
    e4 = np.zeros(127)
    for i in range(127):
        exp, mantissa = divmod(i, 8)
        e4[i] = (1 + mantissa / 8) * 2 ** (exp - 7) if exp else mantissa / 512
    e2 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    rng = np.random.default_rng(42)
    rows = 0
    xx = xy = yy = 0.0
    for i in range(formats["split_ngram_parts"]):
        name = f"{ple.PREFIX}.shard_{i}.weight"
        count = old[name][0][0]
        start = int(rng.integers(0, max(1, count - 1024 + 1)))
        s = slice(start, min(start + 1024, count))
        raw = old[name][2].reshape(count, 128)[s]
        x = np.where(raw & 128, -1.0, 1.0) * e4[raw & 127] * global_old
        if fp4:
            packed = new[name][2].reshape(count, 64)[s]
            codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(-1, 128)
            scales = new[name + "_scale"][2].reshape(count, 8)[s]
            y = np.where(codes & 8, -1.0, 1.0) * e2[codes & 7] * global_new
            y *= np.repeat(e4[scales], 16, axis=-1)
        else:
            if global_new != global_old or not np.array_equal(
                new[name][2].reshape(count, 128)[s], raw
            ):
                raise ValueError(f"unmodified FP8 rows changed in {name}")
            y = x
        rows += len(x)
        xx += float(np.sum(x * x))
        xy += float(np.sum(x * y))
        yy += float(np.sum(y * y))
    return dict(
        rows=rows,
        cosine=xy / (xx * yy) ** 0.5,
        relative_l2=(max(0.0, xx + yy - 2 * xy) / xx) ** 0.5,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--text", type=Path, nargs="+", default=[])
    parser.add_argument("--sample-ple", action="store_true")
    args = parser.parse_args()
    target = args.bundle / "target"
    result = audit(args.source, target, args.text)
    if args.sample_ple:
        result["ple"] = sample_table(args.source, target)
    print(json.dumps(result, indent=2))
