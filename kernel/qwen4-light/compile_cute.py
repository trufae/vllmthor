#!/usr/bin/env python3
"""Compile the seven archived Qwen4 HC CuTe DSL variants for SM110a."""

import argparse
import importlib
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parent
PACKAGE = "vllm.models.qwen4_exp.nvidia.ops.cute_dsl"
SOURCE = ROOT / "py" / Path(*PACKAGE.split("."))
VARIANTS = (
    ("fma", 1, 8192, 128),
    ("fma", 2, 8192, 128),
    ("fma", 3, 8192, 128),
    ("fma", 4, 8192, 128),
    ("mma", 6, 4, 16),
    ("mma", 6, 5, 16),
    ("mma", 6, 5, 8),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cubin-dir", type=Path, help="keep compiler-generated cubins here")
    args = parser.parse_args()
    destination = ROOT / "ptx" / "cute"
    destination.mkdir(parents=True, exist_ok=True)
    if args.cubin_dir:
        args.cubin_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qwen4-cute-") as temporary:
        dump = Path(temporary)
        os.environ.update(
            CUTE_DSL_ARCH="sm_110a",
            CUTE_DSL_KEEP="ptx,cubin" if args.cubin_dir else "ptx",
            CUTE_DSL_NO_CACHE="1",
            CUTE_DSL_DUMP_DIR=temporary,
        )
        package = importlib.import_module(PACKAGE)
        package.__path__.insert(0, str(SOURCE))
        module = importlib.import_module(PACKAGE + ".hc_down_silu")
        for variant in VARIANTS:
            kernel = module.HcDownSiluGemm(
                rank=256,
                hc=4,
                k=8192,
                prefetch_pdl_weights=variant[:2] == ("fma", 1),
            )
            kernel.compile(variant)
            name = "hc-down-silu-" + "-".join(map(str, variant))
            save_artifact(dump, destination / f"{name}.ptx", variant)
            if args.cubin_dir:
                save_artifact(dump, args.cubin_dir / f"{name}.cubin", variant)
            print(f"ptx/cute/{name}.ptx", flush=True)


def save_artifact(dump, output, variant):
    artifacts = list(dump.glob(f"*{output.suffix}"))
    if len(artifacts) != 1:
        raise RuntimeError(f"Expected one {output.suffix} for {variant}, found {artifacts}")
    output.write_bytes(artifacts[0].read_bytes())
    artifacts[0].unlink()


if __name__ == "__main__":
    main()
