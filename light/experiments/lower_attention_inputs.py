"""Lower saved Thor attention inputs to PTX on CPU with and without the upstream alignment attributes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget, Language
from triton.compiler.compiler import make_backend

from check_attention_specializations import ALIGN, KERNEL


def lower(source, file, settings, version):
    options = {k: settings[k] for k in ("num_warps", "num_stages", "num_ctas", "enable_fp_fusion")}
    options["ptx_version"] = int(version.replace(".", ""))
    backend = make_backend(GPUTarget("cuda", 110, 32))
    opts = backend.parse_options(options)
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    file.write_text(source)
    module = ir.parse_mlir_module(str(file), context)
    module.context = context
    stages = {}
    backend.add_stages(stages, opts, Language.TRITON)
    metadata = dict(vars(opts))
    for name, stage in stages.items():
        module = stage(module, metadata)
        if name == "ptx":
            return module
    raise ValueError("The installed compiler has no PTX stage")


def digest(code):
    return sha256(code.encode()).hexdigest()


def entry_body(ptx):
    definition = ptx.split(".entry " + KERNEL + "(", 1)[1]
    return definition.split("{", 1)[1].rsplit("\n}", 1)[0]


def score(args):
    cache = json.loads(args.groups.read_text())
    rows = []
    with TemporaryDirectory() as tmp:
        file = Path(tmp) / "attention.mlir"
        for group, entries in cache["groups"].items():
            shared = None
            for entry in entries:
                key, version = entry["cache_key"], entry["ptx_version"]
                path = args.cache / key / KERNEL
                original = path.with_suffix(".source").read_text()
                if digest(original) != entry["input_sha256"]:
                    raise ValueError(f"Compiler input differs from the recorded cache audit for {key}")
                settings = json.loads(path.with_suffix(".json").read_text())
                reference = path.with_suffix(".ptx").read_text()
                stock = lower(original, file, settings, version)
                sig, = [s for s in original.splitlines() if f"tt.func public @{KERNEL}(" in s]
                candidate = original.replace(sig, ALIGN.sub(r"\1", sig))
                if shared is None:
                    shared = lower(candidate, file, settings, version)
                rows.append(dict(group=group, cache_key=key, ptx_version=version,
                                 cached_ptx=digest(reference), stock_ptx=digest(stock), candidate_ptx=digest(shared),
                                 stock_reproduced=stock == reference, entry_body_equal=entry_body(stock) == entry_body(shared)))
    return dict(groups=args.groups.name, entries=len(rows), stock_reproduced=sum(r["stock_reproduced"] for r in rows),
                identical_ptx=sum(r["stock_ptx"] == r["candidate_ptx"] for r in rows),
                identical_entry_bodies=sum(r["entry_body_equal"] for r in rows), runs=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--groups", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("/var/cache/light/triton"))
    args = p.parse_args()
    result = score(args)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if result["stock_reproduced"] != result["entries"]:
        raise SystemExit("Some stock PTX failed to reproduce. Check before interpreting the comparison.")
