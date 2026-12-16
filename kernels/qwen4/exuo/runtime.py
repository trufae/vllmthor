"""Private adapters for an Exuo Qwen4 bundle in the pinned Thor image."""

from hashlib import sha256
import json
from pathlib import Path
import sys

MODEL = "vllm/models/qwen4_exp/nvidia/model.py"
PLE = "vllm/models/qwen4_exp/nvidia/ngram_embedding.py"
MODEL_SHA = "c8783cd2971a051c795b3cb9e7faf9da2ff06a90b31cff979c2891a4dffe2d9f"
TARGET_REV = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
DRAFT_REV = "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"


def check(bundle, trace):
    def read(name):
        return json.loads((bundle / name).read_bytes())

    info = read("exuo.json")
    target = read("target/config.json")
    text = target["text_config"]
    draft = read("draft/config.json")
    ids = read("target/decn.json")["new_to_old"]
    experts = read("target/experts.json")["new_to_old"]
    index = read("target/model.safetensors.index.json")
    mask = draft["dflash_config"]["mask_token_id"]
    widths = list(map(len, experts))
    calibration = json.loads(trace.read_bytes())
    expected = [
        [
            i
            for i, (x, y) in enumerate(zip(excluded, retained, strict=True))
            if x <= 4 * y
        ]
        for excluded, retained in zip(
            calibration["excluded"], calibration["retained"], strict=True
        )
    ]
    if not (
        info["target_revision"] == TARGET_REV
        and info["draft_revision"] == DRAFT_REV
        and info["trace_sha256"] == sha256(trace.read_bytes()).hexdigest()
        and info["compact_rows"]
        == text["vocab_size"]
        == draft["vocab_size"]
        == draft["draft_vocab_size"]
        == len(ids)
        and ids == sorted(set(ids))
        and mask == len(ids) - 1
        and ids[mask] == 248077
        and experts == expected
        and target["language_model_only"]
        and text["mtp_num_hidden_layers"] == 0
        and widths == text["exuo_experts_per_layer"] == info["expert_counts"]
        and len(widths) == 40
        and min(widths) >= 8
        and max(widths) <= 256
        and 10240 - sum(widths) == info["removed"]
        and not any(
            k.startswith(("mtp.", "model.visual.", "model.audio."))
            for k in index["weight_map"]
        )
        and index["metadata"]["total_size"] == info["compact_tensor_bytes"]
    ):
        raise ValueError(
            "Incompatible Exuo bundle, select a new QWEN4_EXUO_DIR to rebuild"
        )
    for name in (
        "target/tokenizer.json",
        "target/chat_template.jinja",
        "draft/model.safetensors",
    ):
        if (bundle / name).stat().st_size == 0:
            raise ValueError(f"Empty {name}")
    with (bundle / "draft/model.safetensors").open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        expected_size = f.tell() + max(
            s["data_offsets"][1] for n, s in header.items() if n != "__metadata__"
        )
        if f.seek(0, 2) != expected_size:
            raise ValueError("Incomplete Exuo draft")
    total = 0
    for name in set(index["weight_map"].values()):
        path = bundle / "target" / name
        with path.open("rb") as f:
            total += path.stat().st_size - 8 - int.from_bytes(f.read(8), "little")
    if total != info["compact_tensor_bytes"]:
        raise ValueError("Incomplete Exuo target shards")
    print(
        f"Exuo text-only: {len(ids)} rows, {sum(widths)} routed experts, {total / 2**30:.2f} GiB target"
    )


def recipe(text):
    lines = text.splitlines(keepends=True)
    for prefix, before, replacement in (
        ("model: ", "RadixArk/Qwen4-35B-A3B-NVFP4", "/model"),
        ("revision: ", TARGET_REV, None),
        (
            "tokenizer: ",
            f"/data/models/huggingface/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/{TARGET_REV}/tokenizer-compat",
            "/model",
        ),
        ("  model: ", "RadixArk/Qwen4-35B-A3B-Dflash2", "/draft"),
        ("  revision: ", DRAFT_REV, None),
    ):
        old = prefix + before + "\n"
        if lines.count(old) != 1:
            raise ValueError(f"Unrecognized Exuo recipe field {prefix}")
        lines[lines.index(old)] = prefix + replacement + "\n" if replacement else ""
    return "".join(lines)


def patches(base):
    from qwen4_ple import patch

    # vLLM normally creates all 40 routers with one global width. Only override
    # the layer-local copy passed to the sparse block. Keep shared config intact.
    raw = (base / MODEL).read_bytes()
    if sha256(raw).hexdigest() != MODEL_SHA:
        raise ValueError("Unrecognized Exuo model runner")
    original = """                self.mlp = Qwen4ExpSparseMoeBlock(
                    vllm_config=vllm_config,"""
    replacement = """                from copy import copy
                if vllm_config.parallel_config.enable_eplb or vllm_config.parallel_config.tensor_parallel_size != 1:
                    raise ValueError("Exuo requires TP=1 and no expert load balancing")
                local = copy(vllm_config)
                local.model_config = copy(vllm_config.model_config)
                local.model_config.hf_text_config = copy(config)
                local.model_config.hf_text_config.num_experts = config.exuo_experts_per_layer[self.layer_idx]
                self.mlp = Qwen4ExpSparseMoeBlock(
                    vllm_config=local,"""
    model = raw.decode().replace(original, replacement)
    if replacement not in model:
        raise ValueError("Missing Exuo MoE adapter")
    compile(model, MODEL, "exec")
    return {MODEL: model, PLE: patch((base / PLE).read_text())}


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(__file__).with_name("routes.json"))
