"""Rebuild submitted aHolyC formatter patches on two additional brace layouts."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

from pmai_holdout_benchmark import CASES, git, grade, upstream_test


LAYOUTS = {
    "opener_on_next_line": dict(input="I64 ids[4] =\n{\n1,2,\n3,4,\n};\n",
                                expected="I64 ids[4] =\n{\n  1,2,\n  3,4,\n};\n"),
    "nested_initializer": dict(input="I64 grid[2][2] = {\n{\n1,\n2,\n},\n{\n3,\n4,\n},\n};\n",
                               expected="I64 grid[2][2] = {\n  {\n    1,\n    2,\n  },\n  {\n    3,\n    4,\n  },\n};\n"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--repo", type=Path, default=Path.home() / "prg/aholyc")
    parser.add_argument("--image", default="ubuntu:24.04")
    args = parser.parse_args()
    case = CASES["initializer"]
    fix, target = case["fix"], case["target"]
    base = git(args.repo, "rev-parse", fix + "^").decode().strip()
    result = dict(parent=base, upstream=fix, layouts=LAYOUTS, variants={}, reports={})
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        parent, fixtures = folder / "parent", folder / "grader"
        parent.mkdir()
        fixtures.mkdir()
        with tarfile.open(fileobj=io.BytesIO(git(args.repo, "archive", base))) as archive:
            archive.extractall(parent, filter="data")
        for name, rev in (("existing", base), ("upstream", fix)):
            (fixtures / name).write_text(upstream_test(args.repo, case, rev))
        (fixtures / "initializer_layouts.json").write_text(json.dumps(LAYOUTS))
        sources = {"parent": (parent / target).read_bytes(), "upstream": git(args.repo, "show", fix + ":" + target)}
        for report in args.reports:
            row, = [r for r in json.loads(report.read_text())["runs"] if r["case"] == "initializer"]
            if (row["parent"], row["fix"], row["target"]) != (base, fix, target):
                raise ValueError(f"Unexpected checkout in {report}")
            attempt = row["attempts"][-1]
            diff = attempt["diff"]
            key = hashlib.sha256(diff.encode()).hexdigest() if diff else "parent"
            result["reports"][report.name] = dict(variant=key, frozen_pass=attempt["passed"],
                                                   scope_intact=attempt["scope_intact"])
            if key in sources:
                continue
            tree = folder / key
            (tree / target).parent.mkdir(parents=True)
            (tree / target).write_bytes(sources["parent"])
            subprocess.run(["git", "apply", "-"], cwd=tree, input=diff, text=True, check=True)
            sources[key] = (tree / target).read_bytes()
        for key, source in sources.items():
            checked = grade(args, "initializer", parent, source, fixtures, folder)
            result["variants"][key] = dict(source_sha256=hashlib.sha256(source).hexdigest(), **checked)
    variants = result["variants"]
    for label in LAYOUTS:
        if variants["parent"]["checks"][label]["code"] == 0 or variants["upstream"]["checks"][label]["code"] != 0:
            raise ValueError(f"Historical controls do not establish {label}: {variants['upstream']['checks'][label]}")
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
