#!/usr/bin/env python3
"""Build the Qwen4 Triton specialization manifest with light/allkernels/py2ptx.py."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import runpy
import shlex
import sys


HERE = Path(__file__).resolve().parent
COMPILER = HERE.parents[1] / "light/allkernels/py2ptx.py"


def compiler_args(row):
    source = Path(row["source"])
    module = ".".join(source.with_suffix("").parts[1:])
    signature = ",".join(value if isinstance(value, str) else repr(value)
                         for value in row["signature"])
    return [
        str(COMPILER), str(HERE / source), "--module-name", module,
        "--kernel", row["entry"], "--signature", signature,
        "--num-warps", str(row["warps"]), "--num-stages", str(row["stages"]),
        "-O", "ptx_version=92", "-O", f"launch_pdl={str(row['pdl']).lower()}",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", default="", help="build entries or variant IDs containing this text")
    parser.add_argument("--dry-run", action="store_true", help="print the py2ptx commands")
    args = parser.parse_args()
    rows = json.loads((HERE / "triton-variants.json").read_text())
    selected = [row for row in rows
                if args.match in f'{row["entry"]}/{row["variant"]}']
    if not selected:
        parser.error(f"no matching variants for {args.match!r}")

    compile_ptx = runpy.run_path(str(COMPILER))["main"]
    original_argv = sys.argv
    failures = []
    try:
        for row in selected:
            command = compiler_args(row)
            if args.dry_run:
                print(shlex.join([sys.executable, *command]))
                continue
            destination = HERE / "ptx" / "triton" / row["entry"] / (row["variant"] + ".ptx")
            sys.argv = command
            output = io.StringIO()
            try:
                with redirect_stdout(output):
                    compile_ptx()
            except SystemExit as error:
                failures.append(destination.relative_to(HERE))
                print(f"{failures[-1]} failed ({error.code})", file=sys.stderr)
                continue
            ptx = output.getvalue()
            if ".target sm_110a" not in ptx:
                raise ValueError(f"{destination}: py2ptx did not return SM110a PTX")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(ptx)
            print(destination.relative_to(HERE), flush=True)
    finally:
        sys.argv = original_argv
    if failures:
        raise SystemExit(f"{len(failures)} Triton variants failed")


if __name__ == "__main__":
    main()
