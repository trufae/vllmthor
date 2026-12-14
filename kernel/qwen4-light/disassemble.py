#!/usr/bin/env python3
"""Verify the rebuilt PTX and write annotated SM110a SASS and resource data."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parents[1] / "kernels" / "qwen4"
AS_FLAGS = ("-lineinfo", "-v", "--regAllocOptLevel=2", "--gpu-name=sm_110a")
INSTRUCTION = re.compile(r"/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]*)")
SOURCE_LINE = re.compile(r'//## File "([^"]+)", line (\d+)')


def run(*args):
    return subprocess.run(args, check=True, text=True, capture_output=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ptx_code(path):
    """Strip source paths and subsequent debug sections from Triton PTX."""
    return re.split(r"^\s*\.file\s", path.read_text(), maxsplit=1, flags=re.MULTILINE)[0].rstrip()


def collect_variants(archive):
    captured = {
        row["ptx"]: row for variants in archive["triton"].values() for row in variants
    }
    for recipe in json.loads((ROOT / "triton-variants.json").read_text()):
        entry = recipe["entry"]
        ptx = Path("ptx/triton") / entry / (recipe["variant"] + ".ptx")
        row = dict(ptx=ptx.as_posix(), source=recipe["source"], entry=entry,
                   origin="Triton AOT example", warps=recipe["warps"], stages=recipe["stages"],
                   pdl=recipe["pdl"])
        if reference := recipe.get("archive"):
            expected = captured[reference]
            row.update(
                origin="Rebuilt Triton capture",
                archive=reference,
                archive_sha256=expected["sha256"],
                launch_shared_bytes=expected["shared_bytes"],
            )
            archived = ARCHIVE / reference
            if digest(archived) != expected["sha256"] or ptx_code(ROOT / ptx) != ptx_code(archived):
                raise ValueError(f"{ptx} differs from its capture before the debug section")
        yield row

    for ptx, reference in archive["cute_recompiled"].items():
        if "/qwen4_exp/" in reference["source"]:
            if digest(ROOT / ptx) != reference["sha256"]:
                raise ValueError(f"{ptx} differs from the archived CuTe DSL PTX")
            path = Path(ptx)
            entry = "hc-down-silu-" + path.stem.split("-")[3]
            yield dict(ptx=ptx, source=reference["source"], entry=entry,
                       origin="Rebuilt CuTe DSL capture", archive=ptx,
                       archive_sha256=reference["sha256"])


def resources(cubin, cuobjdump):
    output = run(cuobjdump, "--dump-resource-usage", cubin).stdout
    return next(dict(zip(("registers", "stack_bytes", "static_shared_bytes", "local_bytes"),
                         map(int, match.groups())))
                for match in re.finditer(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", output))


def annotate(assembly, row, notes):
    phases = notes["lines"]
    offsets = notes.get("offsets", {})
    seen = set()
    body = []
    for line in assembly.splitlines():
        # CUDA's line table embeds the offline build's absolute path.
        line = line.replace(ROOT.as_posix() + "/", "")
        if location := SOURCE_LINE.search(line):
            path, number = location.groups()
            if path == row["source"] and number in phases and number not in seen:
                body.append("\t// " + phases[number])
                seen.add(number)
        if pc := re.match(r"\s*/\*([0-9a-f]+)\*/", line):
            if explanation := offsets.get(pc[1]):
                body.append("\t// " + explanation)
                seen.add(pc[1])
        body.append(line)
    if offsets.keys() - seen:
        raise ValueError(f"{row['ptx']} is missing annotated offsets {sorted(offsets.keys() - seen)}")

    reg = row["registers"]
    stack = row["stack_bytes"]
    shared = row["static_shared_bytes"]
    header = [
        f"// {row['origin']} for SM110a",
        f"// Source {row['source']}",
        f"// PTX {row['ptx']}",
        f"// PTX SHA-256 {row['ptx_sha256']}",
        f"// Resources are {reg} registers/thread, {stack} stack bytes/thread and {shared} static shared bytes/CTA.",
        "// " + notes["summary"],
    ]
    if "launch_shared_bytes" in row:
        header.insert(5, f"// Triton reserves {row['launch_shared_bytes']} dynamic shared bytes/CTA at launch.")
    if phases:
        header.extend(("//", "// Source phases"))
        header.extend(f"//   L{line}  {comment}" for line, comment in phases.items())
    return "\n".join(header + ["", *body]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cute-cubins", type=Path, required=True, help="directory from compile_cute.py")
    parser.add_argument("--ptxas", default="ptxas")
    parser.add_argument("--nvdisasm", default="nvdisasm")
    parser.add_argument("--cuobjdump", default="cuobjdump")
    args = parser.parse_args()
    archive = json.loads((ARCHIVE / "index.json").read_text())
    annotations = json.loads((ROOT / "annotations.json").read_text())
    rows = list(collect_variants(archive))
    with TemporaryDirectory(prefix="qwen4-sass-") as directory:
        for row in rows:
            ptx = ROOT / row["ptx"]
            relative = ptx.relative_to(ROOT / "ptx")
            row["ptx_sha256"] = digest(ptx)
            if relative.parts[0] == "triton":
                cubin = Path(directory) / "kernel.cubin"
                assembled = run(args.ptxas, *AS_FLAGS, ptx, "-o", cubin)
                spills = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", assembled.stderr)
                if spills:
                    row["assembler_spill_store_bytes"], row["assembler_spill_load_bytes"] = map(int, spills.groups())
            else:
                # The CuTe compiler emits a cubin alongside its newer-version PTX.
                cubin = args.cute_cubins / relative.with_suffix(".cubin").name
            row.update(resources(cubin, args.cuobjdump))
            assembly = run(args.nvdisasm, "-c", "-g", cubin).stdout
            if not re.search(r"\.target\s+sm_110a\b", assembly) or not INSTRUCTION.search(assembly):
                raise ValueError(f"No SM110a machine instructions for {ptx}")
            counts = Counter(match[1].partition(".")[0] for match in INSTRUCTION.finditer(assembly))
            row["static_instruction_sites"] = dict(sorted(counts.items()))
            destination = ROOT / "asm" / relative.with_suffix(".asm")
            row["asm"] = destination.relative_to(ROOT).as_posix()
            destination.parent.mkdir(parents=True, exist_ok=True)
            annotation = relative.stem if relative.parts[0] == "cute" else row["entry"]
            destination.write_text(annotate(assembly, row, annotations[annotation]))
            print(row["asm"], flush=True)
    (ROOT / "resources.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
