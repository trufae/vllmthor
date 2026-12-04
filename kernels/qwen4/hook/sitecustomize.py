"""Use edited PTX for selected Triton compiler cache keys on Qwen4."""

import hashlib
import os
from pathlib import Path
import re
import sys


_entry = re.compile(r"^\s*\.visible\s+\.entry\s+(\w+)", re.MULTILINE)
_version = re.compile(r"^\.version[ \t]+\d+\.\d+[ \t]*$", re.MULTILINE)


def override_path(ptx, metadata):
    """Match the generated instructions and launch metadata across PTX versions."""
    body = _version.sub("", ptx, count=1)
    launch = tuple(metadata[key] for key in ("num_warps", "num_ctas", "num_stages", "shared"))
    digest = hashlib.sha256(f"{launch}\n{body}".encode()).hexdigest()
    return Path(digest) / f"{metadata['name']}.ptx"


def install(directory):
    from triton import knobs

    def inspect_stages(backend=None, stages=None, options=None, language=None, capability=None):
        if stages is None:
            # Keep the compiler hash identical to the stock build. The launcher
            # sets a separate, container-local cache for each experimental run.
            return "", ""
        if "ptx" not in stages:
            return
        generate_ptx = stages["ptx"]

        def replace_ptx(source, metadata):
            ptx = generate_ptx(source, metadata)
            entry = metadata["name"]
            path = directory / override_path(ptx, metadata)
            try:
                replacement = path.read_text()
            except FileNotFoundError:
                return ptx
            if _entry.findall(replacement) != [entry]:
                raise ValueError(f"{path} must export exactly the Triton entry {entry}")
            print(f"Qwen4 PTX replacement: {path}", file=sys.stderr, flush=True)
            return replacement

        stages["ptx"] = replace_ptx

    knobs.runtime.add_stages_inspection_hook = inspect_stages


if override_dir := os.environ.get("QWEN4_PTX_OVERRIDES"):
    install(Path(override_dir))
