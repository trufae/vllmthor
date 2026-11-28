"""Build an isolated Light benchmark image from pinned upstream Inkling CUDA/Triton operations."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

REVISION = "e5515106efc2cbdd51c84a5428062c6b5db90566"
OPS = "vllm/models/inkling2/nvidia/ops"
# conv_mix and moe_sm90 are under the launcher's Thor-specific patch and numerical checks.
FILES = ("activation.py", "attention.py", "attention_sm90.py", "attn_res.py", "linear.py",
         "ll_gemm_sm120.py", "moe.py", "sconv.py", "trtllm_bmm.py", "trtllm_bmm.cu")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repo", type=Path, required=True, help="vLLM checkout containing the pinned revision")
    p.add_argument("--base", default="vllm/vllm-openai:inkling-2-mini")
    p.add_argument("--variant", choices=("attention", "ops"), required=True)
    args = p.parse_args()
    revision = subprocess.check_output(["git", "-C", args.repo, "rev-parse", REVISION + "^{commit}"], text=True).strip()
    base = json.loads(subprocess.check_output(["docker", "image", "inspect", args.base]))[0]["Id"]
    version_path = subprocess.check_output(["docker", "run", "--rm", "--runtime=runc", "--network=none",
        "--entrypoint", "python3", args.base, "-c", "import importlib.util; print(importlib.util.find_spec('vllm').origin)"],
        text=True).strip()
    destination = str(Path(version_path).parent / "models/inkling2/nvidia/ops") + "/"
    files = FILES if args.variant == "ops" else ("attention_sm90.py",)
    archive = subprocess.check_output(["git", "-C", args.repo, "archive", revision, *[OPS + "/" + f for f in files]])
    tag = f"light-inkling-upstream:{revision[:12]}-{base[7:19]}-{args.variant}"
    hashes = {}
    with tempfile.TemporaryDirectory(prefix="light-upstream-") as tmp:
        context = Path(tmp)
        (context / "ops").mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
            for name in files:
                data = tree.extractfile(OPS + "/" + name).read()
                (context / "ops" / name).write_bytes(data)
                hashes[name] = hashlib.sha256(data).hexdigest()
        (context / "Dockerfile").write_text(f"FROM {args.base}\nCOPY ops/ {destination}\n")
        subprocess.run(["docker", "build", "--network=none", "--pull=false", "-t", tag, str(context)], check=True)
    image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", tag], text=True).strip()
    args.output.write_text(json.dumps(dict(revision=revision, base_image=base, image=image_id, tag=tag,
                                          destination=destination, file_sha256=hashes), indent=2) + "\n")
    print(tag, flush=True)


if __name__ == "__main__":
    main()
