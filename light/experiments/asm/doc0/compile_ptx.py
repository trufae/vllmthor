"""Compile one Light specialization to PTX without loading a model or launching a GPU kernel."""

import argparse
import ast
from pathlib import Path
from tempfile import TemporaryDirectory

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def load_kernel(path, name):
    # Keep the source locations and JIT helpers (e.g. routes._maximum). Leave the
    # PyTorch/vLLM host integration out of this ahead-of-time compilation.
    module = ast.parse(path.read_text(), filename=str(path))
    body = []
    for node in module.body:
        if isinstance(node, ast.Import):
            if all(alias.name.split(".")[0] == "triton" for alias in node.names):
                body.append(node)
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "triton":
            body.append(node)
        elif isinstance(node, ast.FunctionDef) and any(
            ast.unparse(decorator) == "triton.jit" for decorator in node.decorator_list
        ):
            body.append(node)
    module.body = body
    namespace = {"__name__": path.stem, "__file__": str(path)}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("entry")
    parser.add_argument("warps", type=int)
    parser.add_argument("signature")
    args = parser.parse_args()
    kernel = load_kernel(args.source.resolve(), args.entry)

    signature, constants, attrs = {}, {}, {}
    for i, (name, spec) in enumerate(zip(kernel.arg_names, args.signature.split(), strict=True)):
        if spec == "None" or spec.isdecimal():
            constants[name] = None if spec == "None" else int(spec)
            signature[name] = "constexpr"
        else:
            dtype = spec.removesuffix(":16")
            signature[name] = dtype
            if dtype.startswith("*") or spec.endswith(":16"):
                attrs[(i,)] = [["tt.divisibility", 16]]
    source = ASTSource(kernel, signature, constexprs=constants, attrs=attrs)
    compiled = triton.compile(source, target=GPUTarget("cuda", 110, 32), options={"num_warps": args.warps})
    with TemporaryDirectory(dir=args.output.parent) as folder:
        tmp = Path(folder) / args.output.name
        tmp.write_text(compiled.asm["ptx"])
        tmp.replace(args.output)


if __name__ == "__main__":
    main()
