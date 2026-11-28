"""Group SM110 relative-attention compiler inputs by the alignment flags changed upstream."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import subprocess


KERNEL = "_rel_attention_kernel"
ARGS = ("SeqLens", "num_tokens", "stride_lse_h")
ALIGN = re.compile(r"(%(?:SeqLens|num_tokens|stride_lse_h): [^ {},]+) \{tt.divisibility = 16 : i32\}")


def executable_hash(path):
    table = subprocess.run(["readelf", "-SW", path], check=True, capture_output=True, text=True).stdout
    section = re.search(r"\]\s+\.text\._rel_attention_kernel\s+PROGBITS\s+\S+\s+([\da-fA-F]+)\s+([\da-fA-F]+)", table)
    if not section:
        raise ValueError(f"Missing executable section in {path}")
    offset, size = (int(x, 16) for x in section.groups())
    code = path.read_bytes()[offset:offset+size]
    if not size or len(code) != size:
        raise ValueError(f"Invalid code size in {path}")
    return sha256(code).hexdigest()


def trace_resources(path, inventory):
    candidates = [r for g in inventory["groups"].values() for r in g]
    query = """SELECT blockX*blockY*blockZ, dynamicSharedMemory, registersPerThread,
                      count(*), sum(end-start)*1e-6
               FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
               WHERE s.value=? GROUP BY 1,2,3 ORDER BY sum(end-start) DESC"""
    rows = []
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for threads, shared, registers, launches, elapsed in db.execute(query, (KERNEL,)):
            matches = [r for r in candidates if (r["threads"], r["shared"], r["registers"]) == (threads, shared, registers)]
            rows.append(dict(threads=threads, shared=shared, registers=registers, launches=launches,
                             summed_ms=round(elapsed, 4), compatible_cache_keys=[r["cache_key"] for r in matches],
                             different_compatible_binaries=len({r["code_sha256"] for r in matches})))
    if not rows:
        raise ValueError(f"No relative-attention launches in {path}")
    return rows


def audit(directory):
    groups = defaultdict(list)
    for path in sorted(directory.glob(f"*/{KERNEL}.json")):
        metadata = json.loads(path.read_text())
        source = path.with_suffix(".source").read_text()
        if metadata["target"] != {"backend": "cuda", "arch": 110, "warp_size": 32}:
            continue
        if '/vllm/models/inkling2/nvidia/ops/attention_sm90.py"' not in source.splitlines()[0]:
            continue
        signature, = [line for line in source.splitlines() if f"tt.func public @{KERNEL}(" in line]
        aligned = {arg.split(":")[0].removeprefix("%") for arg in ALIGN.findall(signature)}
        flags = {name: ("aligned" if name in aligned else "runtime" if "%" + name + ":" in signature else "constant")
                 for name in ARGS}
        normalized = source.replace(signature, ALIGN.sub(r"\1", signature))
        version = re.search(r"(?m)^\.version (\d+\.\d+)$", path.with_suffix(".ptx").read_text())[1]
        # Keep all compiler settings and generated resource requirements apart from the cache key itself.
        options = json.dumps({k: v for k, v in metadata.items() if k != "hash"}, sort_keys=True)
        key = sha256((options + "\n" + version + "\n" + normalized).encode()).hexdigest()
        cubin = path.with_suffix(".cubin")
        usage = subprocess.check_output(["cuobjdump", "--dump-resource-usage", cubin], text=True)
        registers = int(re.search(r"Function _rel_attention_kernel:\s+REG:(\d+)", usage)[1])
        groups[key].append(dict(cache_key=path.parent.name, flags=flags, ptx_version=version,
                                threads=metadata["num_warps"]*metadata["warp_size"], shared=metadata["shared"],
                                registers=registers,
                                input_sha256=sha256(source.encode()).hexdigest(),
                                code_sha256=executable_hash(cubin)))
    if not groups:
        raise ValueError("No stock SM110 relative-attention compiler entries found")
    counts = Counter()
    for group in groups.values():
        counts["entries"] += len(group)
        counts["distinct_inputs"] += len({r["input_sha256"] for r in group})
        counts["groups"] += 1
        if len({r["input_sha256"] for r in group}) > 1:
            counts["groups_differing_only_in_targeted_alignment"] += 1
            counts["such_groups_with_identical_code"] += len({r["code_sha256"] for r in group}) == 1
    return dict(kernel=KERNEL, arguments=ARGS, counts=dict(counts), groups=groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, default=Path("/var/cache/light/triton"))
    p.add_argument("--inventory", type=Path, help="Use a saved cache audit to interpret Nsight traces")
    p.add_argument("--traces", type=Path, nargs="+", help="Nsight SQLite exports in distinct named directories")
    args = p.parse_args()
    result = json.loads(args.inventory.read_text()) if args.inventory else audit(args.cache)
    if args.traces:
        if len({path.parent.name for path in args.traces}) != len(args.traces):
            p.error("Trace directory names must be unique")
        result = {path.parent.name: trace_resources(path, result) for path in args.traces}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
