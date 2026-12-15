#!/usr/bin/env python3
"""Reclaim old model downloads and caches while keeping run-qwen4-good.sh usable."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


HOME = Path.home().resolve()
HUB = Path(os.environ.get("HF_CACHE") or HOME / ".cache/huggingface").resolve() / "hub"
IMAGE = "vllmqwen-mjolnir:qwen4-pr92"
KEEP = ("RadixArk/Qwen4-35B-A3B-NVFP4", "RadixArk/Qwen4-35B-A3B-Dflash2")
# Explicit lists keep future downloads, private models and local builds out of scope.
OLD_MODELS = (
    "Qwen/Qwen4-35B-A3B-FP8", "Qwen/Qwen3-8B", "jan-hq/Qwen3-4B-no-think",
    "thinkingmachines/TML-d24-varloop-research", "HuggingFaceTB/SmolLM-135M",
    "LiquidAI/LFM2.5-1.2B-Instruct", "gpt2",
)
OLD_TAGS = ("qwen4", "v0.32.0", "nightly", "latest")
GGUFS = {
    ".cache/llama.cpp/ggml-org_gpt-oss-20b-GGUF_gpt-oss-20b-mxfp4.gguf": 12109566560,
    ".lmstudio/models/lmstudio-community/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf": 12109565632,
}
GIB = 1024**3


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def busy(path):
    # lsof returns 1 for no matches. Treat inspection errors as busy.
    args = ["lsof", "-nP", "-t"]
    if path.is_dir():
        args.append("+D")
    result = subprocess.run([*args, path], capture_output=True)
    return result.returncode != 1 or bool(result.stdout or result.stderr)


def repo_path(name):
    return HUB / ("models--" + name.replace("/", "--"))


def running_with_hub():
    for cid in output("docker", "ps", "-q").splitlines():
        mounts = json.loads(output("docker", "inspect", "-f", "{{json .Mounts}}", cid))
        sources = [Path(m["Source"]) for m in mounts if m["Type"] == "bind"]
        if not any(HUB.is_relative_to(p) or p.is_relative_to(HUB) for p in sources):
            continue
        # Only the NVFP4 recipe is known to need neither the old FP8 nor Qwen3.
        if not any(p.name == "NVFP4_SFP8_DFLASH2_FG" for p in sources):
            return True
    return False


def clean_models(apply):
    if not HUB.is_dir() or HUB.is_symlink():
        return
    targets = []
    for name in OLD_MODELS:
        path = repo_path(name)
        if name in KEEP or not path.is_dir() or path.is_symlink():
            continue
        if busy(path) or output("find", path, "-mtime", "-7", "-print", "-quit"):
            print(f"Keep recently written or busy model {name}")
            continue
        print(f"Old Hugging Face model {name}  {output('du', '-sh', path).split()[0]}")
        targets.append("model/" + name)
    if not targets:
        return
    if running_with_hub():
        print("Skipping Hugging Face cleanup because another container mounts the cache.")
        return
    # Use the image's HF client for root-owned downloads and shared blob references.
    # Pinned snapshots can have no branch refs, so never use 'hf cache prune'.
    mounts = ["--mount", f"type=bind,src={HUB},dst=/hub" + ("" if apply else ",readonly")]
    for name in KEEP:
        path = repo_path(name)
        if path.is_dir() and not path.is_symlink():
            mounts.extend(["--mount", f"type=bind,src={path},dst=/hub/{path.name},readonly"])
    subprocess.run([
        "docker", "run", "--pull=never", "--rm", "--runtime=runc", "--network=none",
        "--read-only", "--tmpfs", "/tmp", "-e", "HF_HOME=/tmp/hf", *mounts,
        "--entrypoint", "hf", IMAGE, "cache", "rm", *targets, "--cache-dir", "/hub",
        "--yes" if apply else "--dry-run",
    ], check=True)


def clean_ggufs(apply):
    for relative, size in GGUFS.items():
        path = HOME / relative
        if not path.is_file() or path.resolve() != path:
            continue
        stat = path.stat()
        if stat.st_size != size or stat.st_mtime > time.time() - 30 * 86400 or busy(path):
            print(f"Keep changed, recent or busy file {path}")
            continue
        print(f"Old GPT-OSS download {path}  {size / GIB:.1f} GiB")
        if apply:
            path.unlink()
            etag = path.with_suffix(".gguf.etag")
            if etag.is_file() and not etag.is_symlink():
                etag.unlink()


def clean_images(apply):
    images = output("docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}").splitlines()
    for tag in OLD_TAGS:
        name = f"vllm/vllm-openai:{tag}"
        if name not in images or name in (os.getenv("SERVER_IMAGE"), os.getenv("VLLM_IMAGE")):
            continue
        info = json.loads(output("docker", "image", "inspect", name))[0]
        if not info.get("RepoDigests") or output("docker", "ps", "-aq", "--filter", f"ancestor={info['Id']}"):
            print(f"Keep local or referenced image {name}")
            continue
        print(f"Unused image {name}  {info['Size'] / GIB:.1f} GiB including shared layers")
        if apply:
            subprocess.run(["docker", "image", "rm", "--no-prune", name], check=True)


def clean_packages(apply):
    for name, command in (
        ("pip", [sys.executable, "-m", "pip", "cache", "purge"]),
        ("uv", ["uv", "cache", "prune"]),
    ):
        path = HOME / ".cache" / name
        if path.is_dir() and path.resolve() == path and shutil.which(command[0]):
            print(f"{'Purge pip downloads' if name == 'pip' else 'Prune unused uv entries'} in {path}")
            if apply:
                subprocess.run([*command, "--cache-dir", path], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="remove the listed items")
    mode.add_argument("--dry-run", action="store_true", help="preview only (default)")
    args = parser.parse_args()
    if os.geteuid() == 0:
        parser.error("Run as your regular user without sudo.")
    if not output("docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}").startswith("unix://"):
        parser.error("Use a local Docker context.")
    before = shutil.disk_usage(HOME).free
    print(f"{'Cleaning' if args.apply else 'Preview'}  {before / GIB:.1f} GiB free on {HOME}")
    for cleanup in (clean_models, clean_ggufs, clean_images, clean_packages):
        cleanup(args.apply)
    if args.apply:
        after = shutil.disk_usage(HOME).free
        print(f"{after / GIB:.1f} GiB free on {HOME}  ({(after - before) / GIB:+.1f} GiB)")
    else:
        print("Preview only. Run ./clean-qwen4.py --apply to clean.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Cleanup interrupted. {error}")
