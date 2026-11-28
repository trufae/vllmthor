"""Run Light with one bounded Nsight capture from actual Pocket Mai traffic."""

import _light_path

from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import runpy
from time import perf_counter
from uuid import uuid4

import torch
from target import Target, native_params


path = os.environ.get("LIGHT_PROFILE_PATH", "decode")
claimed = False


@contextmanager
def capture(metadata):
    global claimed
    claimed = True
    torch.cuda.synchronize()
    try:
        with torch.cuda.profiler.profile():
            try:
                yield
            finally:
                torch.cuda.synchronize()
    finally:
        Path("/trace/range.json").write_text(json.dumps(metadata, indent=2) + "\n")


stream = Target.stream
score = Target.score_tokens


def traced_stream(target, ids, *args, **kwargs):
    if claimed:
        yield from stream(target, ids, *args, **kwargs)
        return
    with closing(stream(target, ids, *args, **kwargs)) as native:
        # Skip prefill and the first decode transition.
        for _ in range(2):
            block = next(native, None)
            if block is None:
                return
            yield block
        counts = []
        with capture(dict(path="decode", prompt_tokens=len(ids), committed_per_step=counts)):
            for _ in range(16):
                with torch.cuda.nvtx.range("light_verified_block"):
                    block = next(native, None)
                if block is None:
                    return
                counts.append(len(block))
                yield block
        yield from native


def traced_score(target, prefix, proposal):
    if claimed or len(proposal) < 96:
        return score(target, prefix, proposal)
    metadata = dict(path="copy", prefix_tokens=len(prefix), proposed=len(proposal))
    with capture(metadata), torch.cuda.nvtx.range("light_source_verify"):
        best, gaps = score(target, prefix, proposal)
        metadata["accepted"] = next((i for i, pair in enumerate(zip(best, proposal)) if pair[0] != pair[1]),
                                    len(proposal))
        return best, gaps


def repeated_score(target, prefix, proposal):
    if claimed or len(proposal) < 96:
        return score(target, prefix, proposal)

    def digest(ids):
        return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()

    inputs = prefix + proposal
    report = dict(path=path, prefix_tokens=len(prefix), proposed=len(proposal),
                  prefix_sha256=digest(prefix), proposal_sha256=digest(proposal), scores=[])
    with capture(report):
        for name in ("original", "repeat_1", "repeat_2"):
            salt = None
            if name != "original":
                salt = uuid4().hex
                cached = report["scores"][0]["cached_tokens"]
                if cached is None:
                    report["repeat_skipped"] = "The engine did not report the original cache hits"
                    break
                if cached:
                    with torch.cuda.nvtx.range("light_seed_" + name):
                        target.generate_one({"prompt_token_ids": inputs[:cached+1], "cache_salt": salt},
                                            native_params(1, None, False))
                        torch.cuda.synchronize()
            row = dict(name=name)
            with torch.cuda.nvtx.range("light_score_" + name):
                start = perf_counter()
                leaders, gaps = score(target, prefix, proposal, cache_salt=salt, stats=row)
                torch.cuda.synchronize()
                row["elapsed_ms"] = (perf_counter()-start)*1000
            row.update(leaders_sha256=digest(leaders),
                       matched=next((i for i, pair in enumerate(zip(proposal, leaders, strict=True))
                                     if pair[0] != pair[1]), len(proposal)))
            if name == "original":
                original = leaders, gaps
                original_hits = row["cached_tokens"]
            row["same_cache_hits"] = row["cached_tokens"] == original_hits
            row["same_leaders"] = leaders == original[0]
            report["scores"].append(row)
    return original


if __name__ == "__main__":
    if path == "decode":
        Target.stream = traced_stream
    elif path == "copy":
        Target.score_tokens = traced_score
    elif path == "copy-repeat":
        Target.score_tokens = repeated_score
    else:
        raise ValueError("LIGHT_PROFILE_PATH must be decode, copy or copy-repeat")
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "server.py"), run_name="__main__")
