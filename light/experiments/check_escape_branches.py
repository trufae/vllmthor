"""Check the byte-level explanations given by Pocket Mai for the pinned sdb escape bug."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


EXPORTERS = ("src/main.c", "src/tool.c")
PARENT = "e21cfda10ac7e5dbcbc9f75e66f5518cb647f32d"
FIX = "340cd2be0d1e973a9ca469bba29f4ff44ee50347"
CASES = [(b"ordinary", 0, b"ordinary"), (b'a"z', 0, b'a\\"z'),
         (b"a\\z", 0, b"a\\\\z"), (b"a\rz", 0, b"a\\rz"),
         (b"a\nz", 0, b"a\\nz"), (b"a\tz", 0, b"a\\tz"),
         (b"a,z", 0, b"a,z"), (b"a,z", ord(","), b"a_z")]


def checked_variant(report_name, diff, branches):
    variant = hashlib.sha256(diff.encode()).hexdigest() if diff else PARENT
    if diff and report_name not in branches["submitted_diffs"].get(variant, []):
        raise ValueError(f"Independent helper checks are missing for {report_name}")
    checks = branches["runs"][variant]
    counts = {f: sum(c["passed"] for c in checks[f]["cases"]) for f in EXPORTERS}
    return variant, counts, sum(len(checks[f]["cases"]) for f in EXPORTERS)


def check_helper(source, library, inputs=CASES):
    start = source.index("static char *escape(const char *b, int ch) {")
    helper = source[start:source.index("\n}", start) + 2]
    body = helper.replace("static char *escape(", "char *measured_escape(", 1)
    # The project hook allocates zero-filled storage of the same size as calloc.
    source = """#include <string.h>
#include <stdlib.h>
size_t measured_size;
static void *sdb_gh_calloc(size_t count, size_t size) {
    void *buffer = calloc(count, size);
    measured_size = buffer ? count * size : 0;
    return buffer;
}
""" + body
    subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-x", "c", "-fPIC", "-shared",
                    "-o", library, "-"], input=source, text=True, check=True)
    lib = ctypes.CDLL(str(library))
    escape = lib.measured_escape
    size = ctypes.c_size_t.in_dll(lib, "measured_size")
    escape.argtypes = [ctypes.c_char_p, ctypes.c_int]
    escape.restype = ctypes.c_void_p
    release = ctypes.CDLL(None).free
    release.argtypes = [ctypes.c_void_p]
    release.restype = None
    cases = []
    for value, substitute, expected in inputs:
        address = escape(value, substitute)
        if not address:
            raise MemoryError()
        try:
            buf = ctypes.string_at(address, size.value)
        finally:
            release(address)
        returned = buf.split(b"\0", 1)[0]
        cases.append(dict(input=value.decode(), replacement_char=substitute, expected=expected.decode(),
                          returned=returned.decode(), first_eight_bytes=buf[:8].hex(), passed=returned == expected))
    return dict(helper_source_sha256=hashlib.sha256(helper.encode()).hexdigest(), cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--repo", type=Path, default=Path.home() / "prg/sdb")
    parser.add_argument("--include-failing", action="store_true", help="Check partial edits that failed a project regression")
    parser.add_argument("--check-space", action="store_true", help="Check the claimed expansion of plain spaces")
    args = parser.parse_args()
    inputs = [*CASES, (b"a z", 0, b"a z")] if args.check_space else CASES
    variants = {rev: {f: subprocess.check_output(["git", "-C", args.repo, "show", rev + ":" + f], text=True)
                      for f in EXPORTERS} for rev in (PARENT, FIX)}
    submitted = {}
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for path in sorted(args.reports):
            report = json.loads(path.read_text())
            if "raw" in report:
                row = report["raw"]
            else:
                row, = [case for case in report["runs"] if case["task"] == "generated_escapes"]
            if (row["task"], row["parent"], row["fix"]) != ("generated_escapes", PARENT, FIX):
                raise ValueError(f"Unexpected sdb task in {path}")
            attempt = row["attempts"][-1]
            if not attempt["diff"] or (not attempt["passed"] and not args.include_failing):
                continue
            diff = attempt["diff"]
            key = hashlib.sha256(diff.encode()).hexdigest()
            submitted.setdefault(key, []).append(path.name)
            if key in variants:
                continue
            tree = root / key
            (tree / "src").mkdir(parents=True)
            for f in EXPORTERS:
                (tree / f).write_text(variants[PARENT][f])
            subprocess.run(["git", "apply", "-"], cwd=tree, input=diff, text=True, check=True)
            variants[key] = {f: (tree / f).read_text() for f in EXPORTERS}
        results = {key: {f: check_helper(text, root / (key + "-" + Path(f).stem + ".so"), inputs)
                         for f, text in files.items()} for key, files in variants.items()}
    if not all(c["passed"] for file in results[FIX].values() for c in file["cases"]):
        raise ValueError("Upstream fix failed a branch check")
    report = dict(parent=PARENT, upstream=FIX, submitted_diffs=submitted,
                  method="Compile each pinned escape helper with its function name exported and calloc as the zeroing allocator.",
                  runs=results)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
