"""Grade the LRU implementation in archived 512-token code replies. Run inside the CPU benchmark container."""

import argparse
import ast
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
from types import ModuleType


def oracle(cache_type):
    missing = object()

    def read(cache, key):
        try:
            return cache.get(key)
        except KeyError:
            return missing

    def missing_value(cache):
        return read(cache, "__absent__")

    results = {}
    for capacity in (1, 2, 5):
        cache = cache_type(capacity)
        absent = missing_value(cache)
        reference = {}
        generator = random.Random(349)
        for i in range(300):
            k = str(generator.randrange(8))
            if generator.random() < 0.55:
                value = i + 100
                cache.put(k, value)
                reference.pop(k, None)
                reference[k] = value
                if len(reference) > capacity:
                    del reference[next(iter(reference))]
            else:
                actual = read(cache, k)
                wanted = reference.get(k, absent)
                if actual != wanted:
                    results[str(capacity)] = dict(passed=False, operation=i, key=k,
                                                  expected="missing" if k not in reference else wanted,
                                                  actual=repr(actual) if actual is not missing else "missing")
                    break
                if k in reference:
                    reference[k] = reference.pop(k)
        else:
            results[str(capacity)] = dict(passed=True, operations=300)
    return results


def oracle_controls():
    class Control:
        promote_reads = True
        promote_updates = True

        def __init__(self, capacity):
            self.capacity = capacity
            self.store = OrderedDict()

        def get(self, key):
            if self.promote_reads and key in self.store:
                self.store.move_to_end(key)
            return self.store.get(key)

        def put(self, key, value):
            if self.promote_updates and key in self.store:
                self.store.move_to_end(key)
            self.store[key] = value
            if len(self.store) > self.capacity:
                self.store.popitem(last=False)

    class IgnoreReads(Control):
        promote_reads = False

    class IgnoreUpdates(Control):
        promote_updates = False

    controls = {c.__name__: oracle(c) for c in (Control, IgnoreReads, IgnoreUpdates)}
    if not all(r["passed"] for r in controls["Control"].values()):
        raise ValueError("LRU reference failed")
    if any(all(r["passed"] for r in controls[k].values()) for k in ("IgnoreReads", "IgnoreUpdates")):
        raise ValueError("LRU comparison did not detect a broken recency rule")
    return controls


def worker():
    source = sys.stdin.read()
    module = ModuleType("generated_lru")
    sys.modules[module.__name__] = module
    namespace = vars(module)
    exec(compile(source, "<generated LRU>", "exec"), namespace)
    candidates = [cls for cls in namespace.values() if isinstance(cls, type) and
                  getattr(cls, "__module__", "") == module.__name__ and hasattr(cls, "put") and hasattr(cls, "get")]
    if len(candidates) != 1:
        print(json.dumps(dict(status="ungraded API", candidates=[c.__name__ for c in candidates])))
        return
    tests = oracle(candidates[0])
    print(json.dumps(dict(status="graded", implementation=candidates[0].__name__, checks=tests,
                          passed=all(t["passed"] for t in tests.values()))))


def grade(text):
    blocks = re.findall(r"(?ms)^```(?:python|py)\s*\n(.*?)^```[ \t]*$", text)
    programs = []
    for block in blocks:
        try:
            nodes = ast.parse(block).body
        except SyntaxError:
            continue
        if any(isinstance(node, ast.ClassDef) for node in nodes):
            programs.append(block)
    evidence = dict(closed_python_blocks=len(blocks),
                    unclosed_final_fence=sum(line.strip().startswith("```") for line in text.splitlines()) % 2 == 1)
    if len(programs) != 1:
        return dict(**evidence, status="ungraded implementation blocks", count=len(programs))
    try:
        proc = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--worker"],
                              input=programs[0], capture_output=True, timeout=4, text=True)
        if proc.returncode:
            return dict(**evidence, status="execution failed", error=proc.stderr[-500:])
        return {**evidence, **json.loads(proc.stdout)}
    except subprocess.TimeoutExpired:
        return dict(**evidence, status="execution timeout")


def run(args):
    from tokenizers import Tokenizer

    revision = (args.hub / "refs/main").read_text().strip()
    tokenizer = Tokenizer.from_file(str(args.hub / "snapshots" / revision / "tokenizer.json"))
    digests, trials = {}, {}
    for path in sorted(args.files):
        trial = json.loads(path.read_text())
        prompt = trial["prompts"]["code"]["text"]
        if not prompt.startswith("Implement a typed Python LRU cache"):
            raise ValueError(f"Different coding task in {path}")
        rows = [r for r in trial["records"] if r["prompt"] == "code"]
        for row in rows:
            ids, digest = row.get("token_ids"), row["digest"]
            if ids is not None:
                if hashlib.sha256(json.dumps(ids).encode()).hexdigest() != digest:
                    raise ValueError(f"Invalid token digest in {path}")
                if digest not in digests:
                    digests[digest] = grade(tokenizer.decode(ids, skip_special_tokens=False))
        trials[path.name] = [r["digest"] for r in rows]
    unavailable = sorted({d for rows in trials.values() for d in rows} - digests.keys())
    return dict(tokenizer=revision, oracle_controls=oracle_controls(), unique_implementations=digests,
                missing_token_payloads=unavailable, trials=trials)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("files", nargs="+", type=Path)
        p.add_argument("--hub", type=Path,
                       default=Path("/root/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini"))
        print(json.dumps(run(p.parse_args()), indent=2))
