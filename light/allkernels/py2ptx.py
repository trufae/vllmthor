#!/usr/bin/env python3
"""Compile a Triton kernel from a Python file and write CUDA PTX to stdout."""

import argparse
import ast
from contextlib import redirect_stdout
import json
from pathlib import Path
import re
import runpy
import sys


def architecture(value):
    match = re.fullmatch(r"(?:sm_?)?([1-9]\d{1,2})(a?)", value)
    if match and (not match[2] or int(match[1]) >= 90):
        return int(match[1])
    raise argparse.ArgumentTypeError("expected a compute capability such as sm_80 or sm_110a")


def compiler_option(argument):
    name, separator, value = argument.partition("=")
    if not separator or not name.isidentifier() or not value:
        raise argparse.ArgumentTypeError("expected NAME=VALUE")
    try:
        value = json.loads(value)
    except json.JSONDecodeError:
        pass
    return name, value


def load_kernel(path, name, kernel_only, module_name=None):
    if kernel_only:
        # Use the archive's loader to keep JIT helpers and skip model imports.
        helper = Path(__file__).resolve().parent.parent / "experiments/asm/doc0/compile_ptx.py"
        return runpy.run_path(str(helper))["load_kernel"](path, name)

    from triton.runtime.jit import JITFunction

    sys.path.insert(0, str(path.parent))
    try:
        namespace = runpy.run_path(str(path), run_name=module_name)
    finally:
        sys.path.pop(0)
    kernels = {
        key: value for key, value in namespace.items()
        if isinstance(value, JITFunction) and value.fn.__code__.co_filename == str(path)
    }
    if name is None and len(kernels) == 1:
        return next(iter(kernels.values()))
    if name in kernels:
        return kernels[name]
    if not kernels:
        raise ValueError("no @triton.jit functions found")
    choices = ", ".join(kernels)
    raise ValueError(f"select a kernel with --kernel (available: {choices})")


def specialize(kernel, signature_text):
    from triton.compiler import ASTSource

    params = kernel.params
    specs = re.split(r"[\s,]+", signature_text.strip()) if signature_text else [None] * len(params)
    if len(specs) != len(params):
        raise ValueError(f"expected {len(params)} signature entries in this order: {', '.join(kernel.arg_names)}")

    signature, constants, attrs = {}, {}, {}
    for param, spec in zip(params, specs):
        if spec is None and param.is_constexpr and param.has_default:
            signature[param.name] = "constexpr"
            constants[param.name] = param.default
            continue

        spec = param.annotation_type if spec is None else spec
        if not spec:
            raise ValueError(f"provide a --signature entry for {param.name}")
        try:
            value = ast.literal_eval(spec)
        except (ValueError, SyntaxError):
            if param.is_constexpr:
                raise ValueError(f"{param.name} needs a compile-time literal") from None
            dtype, aligned = spec.removesuffix(":16"), spec.endswith(":16")
            signature[param.name] = dtype
            if aligned:
                attrs[(param.num,)] = [["tt.divisibility", 16]]
        else:
            signature[param.name] = "constexpr"
            constants[param.name] = value

    return ASTSource(kernel, signature, constexprs=constants, attrs=attrs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Python file containing @triton.jit functions")
    parser.add_argument("-k", "--kernel", help="kernel name, optional for a file with one JIT function")
    parser.add_argument("--kernel-only", action="store_true", help="load archived JIT functions without host imports")
    parser.add_argument("--module-name", help="package-qualified module name for relative imports")
    parser.add_argument("-s", "--signature",
                        help="types and literals in parameter order, e.g. '*fp32,i32,128'; :16 marks alignment. "
                             "Defaults to kernel types and constexpr defaults where available")
    parser.add_argument("-a", "--arch", type=architecture, default=110,
                        help="CUDA compute capability, default sm_110 (Triton emits sm_110a)")
    parser.add_argument("--num-warps", type=int, help="override Triton's warp count")
    parser.add_argument("--num-stages", type=int, help="override Triton's pipeline stage count")
    parser.add_argument("-O", "--option", action="append", type=compiler_option, default=[], metavar="NAME=VALUE",
                        help="Triton CUDA compiler option, repeatable, e.g. enable_fp_fusion=false")
    args = parser.parse_args()

    if not args.source.is_file() or args.source.suffix != ".py":
        parser.error(f"expected a Python file: {args.source}")
    if args.kernel_only and not args.kernel:
        parser.error("--kernel-only requires --kernel")
    if args.kernel_only and args.module_name:
        parser.error("--module-name requires normal source loading")

    try:
        with redirect_stdout(sys.stderr):
            import triton
            from triton.backends.compiler import GPUTarget
            from triton.backends.nvidia.compiler import CUDAOptions

            options = dict(args.option)
            if "arch" in options:
                raise ValueError("use --arch to set the target")
            for name in options:
                if name not in CUDAOptions.__dataclass_fields__:
                    raise ValueError(f"unknown CUDA compiler option {name!r}")
            options["arch"] = f"sm{args.arch}"
            for name in ("num_warps", "num_stages"):
                value = getattr(args, name)
                if value is not None:
                    options[name] = value

            kernel = load_kernel(args.source.resolve(), args.kernel, args.kernel_only, args.module_name)
            source = specialize(kernel, args.signature)
            ptx = triton.compile(source, target=GPUTarget("cuda", args.arch, 32), options=options).asm["ptx"]
    except Exception as error:
        if isinstance(error, ModuleNotFoundError) and error.name == "triton":
            parser.exit(1, f"{parser.prog}: run with a Python environment that has Triton installed\n")
        parser.exit(1, f"{parser.prog}: {error or type(error).__name__}\n")

    sys.stdout.write(ptx)


if __name__ == "__main__":
    main()
