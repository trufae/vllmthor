"""Private adapters for an Exuo Qwen4 bundle in the pinned Thor image."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys

MODEL = "vllm/models/qwen4_exp/nvidia/model.py"
PLE = "vllm/models/qwen4_exp/nvidia/ngram_embedding.py"
COMMON_PLE = "vllm/models/qwen4_exp/common/ngram_embedding.py"
COMMON_PLE_SHA = "a339fec0afa5efb2890394e5142d577cddae52316d0508f3ad10f3a9de2505cf"
PLE_SHA = "24bf9e7e4cd2b894cfd3ac8fb5e8974801c882d6884b37e16f705005d5dec6fd"
MODEL_SHA = "c8783cd2971a051c795b3cb9e7faf9da2ff06a90b31cff979c2891a4dffe2d9f"
ROUTERS = "vllm/model_executor/layers/fused_moe/router/"
TOPK = ROUTERS + "fused_topk_router.py"
GATE = ROUTERS + "gate_linear.py"
TOPK_SHA = "152a2b28d21ec87e2594a3c2121b4ff2a3bc809b817121fc0018939bfc61bd75"
GATE_SHA = "12e8230cbd2be664037b2c1a49f414b9aeed11a63086862a6d28cf9ad6adc98c"
TARGET_REV = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
DRAFT_REV = "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"


def check(bundle, trace, threshold=80, ple="fp8", characters="none"):
    def read(name):
        return json.loads((bundle / name).read_bytes())

    info = read("exuo.json")
    target = read("target/config.json")
    text = target["text_config"]
    draft = read("draft/config.json")
    mapping = read("target/decn.json")
    ids = mapping["new_to_old"]
    experts = read("target/experts.json")["new_to_old"]
    index = read("target/model.safetensors.index.json")
    mask = draft["dflash_config"]["mask_token_id"]
    widths = list(map(len, experts))
    calibration = json.loads(trace.read_bytes())
    expected = [
        [
            i
            for i, (x, y) in enumerate(zip(excluded, retained, strict=True))
            if 100 * x <= threshold * (x + y)
        ]
        for excluded, retained in zip(
            calibration["excluded"], calibration["retained"], strict=True
        )
    ]
    if (
        info.get("threshold_percent", 80) != threshold
        or info.get("ple_dtype", "fp8") != ple
        or info.get("keep_characters", "none") != characters
        or mapping.get("keep_characters", "none") != characters
    ):
        raise ValueError(
            "Bundle has a different threshold, character selection or PLE format. Select a new QWEN4_EXUO_DIR."
        )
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
        and (text.get("ple_embedding_dtype") == "nvfp4") == (ple == "nvfp4")
        and text["num_experts_per_tok"] == 8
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
        f"Exuo text-only: {len(ids)} rows, {sum(widths)} routed experts, {total / 2**30:.2f} GiB target, cutoff >{threshold}%, PLE {ple}"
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


def router_patches(base, model, mode, adaptive=0):
    """Keep the original dispatch for prefill. Restore fused top-k on decode."""
    updates = {MODEL: model}

    def replace(name, digest, before, after):
        source = (base / name).read_bytes()
        if sha256(source).hexdigest() != digest or source.count(before.encode()) != 1:
            raise ValueError(f"Unrecognized router in {name}")
        updates[name] = source.decode().replace(before, after)

    if mode == "padded":
        # Only the temporary logits grow. Physical IDs and the weights gathered
        # by the expert GEMMs stay compact. Preserve the existing padding mask.
        original = "    ops.topk_softmax(\n"
        replace(
            TOPK,
            TOPK_SHA,
            original,
            """    if (gating_output.ndim == 2 and gating_output.shape[0] <= 32
            and 0 < gating_output.shape[1] < 256 and topk_indices.shape[1] <= gating_output.shape[1]):
        gating_output = torch.nn.functional.pad(
            gating_output, (0, 256 - gating_output.shape[1]), value=-torch.inf)
"""
            + original,
        )
    elif mode == "aligned":
        # Use a fixed-width projection and a bias masking the trailing slots.
        # Build once after loading the compact weights, before graph capture.
        anchor = "        loaded = loader.load_weights(\n            weights,\n            mapper=mapper,\n        )\n"
        if model.count(anchor) != 1:
            raise ValueError("Missing Qwen4 checkpoint loader")
        updates[MODEL] = model.replace(
            anchor,
            anchor
            + """        with torch.no_grad():
            for layer in self.layers:
                gate = layer.mlp.gate
                width, hidden = gate.weight.shape
                if width == 256:
                    continue
                if not (width < 256 and hidden == 2048 and gate.weight.dtype == torch.bfloat16
                        and gate.bias is None and gate.out_dtype in (None, torch.bfloat16)):
                    raise ValueError("Unsupported Exuo gate")
                full = torch.nn.functional.pad(gate.weight, (0, 0, 0, 256 - width))
                bias = gate.weight.new_zeros(256)
                bias[width:] = -torch.inf
                gate.register_buffer("exuo_weight", full, persistent=False)
                gate.register_buffer("exuo_bias", bias, persistent=False)
        print("Exuo aligned gate buffers ready", flush=True)
""",
        )
        original = "        # Tier 1: cuteDSL ll_bf16_gemm (SM90+, bf16 in, fp32 out,"
        replace(
            GATE,
            GATE_SHA,
            original,
            """        if hasattr(self, "exuo_weight") and x.shape[0] <= 32 and x.dtype == torch.bfloat16:
            return self._return(torch.nn.functional.linear(x, self.exuo_weight, self.exuo_bias))
"""
            + original,
        )
    elif mode != "compact":
        raise ValueError("Unknown Exuo router")
    if adaptive:
        # Patch only softmax after the compiled router has applied its pad mask.
        original = "    return topk_weights, topk_indices\n\n\ndef vllm_topk_sigmoid"
        if TOPK not in updates:
            replace(TOPK, TOPK_SHA, original, original)
        if updates[TOPK].count(original) != 1:
            raise ValueError("Unexpected softmax router")
        updates[TOPK] = updates[TOPK].replace(
            original,
            "    from mjolnir.thor_verify import budget_experts\n"
            f"    budget_experts(topk_weights, topk_indices, {adaptive})\n" + original,
        )
    for path, code in updates.items():
        compile(code, path, "exec")
    return updates


def int3_patches(base, updates):
    """Repack only the resident FP8 table, one shard at a time during loading."""
    for name, digest in [(PLE, PLE_SHA), (COMMON_PLE, COMMON_PLE_SHA)]:
        if sha256((base / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected Qwen4 PLE implementation")
    code = (base / COMMON_PLE).read_text()
    before = "                input_size_per_partition,\n                torch.float8_e4m3fn,"
    if code.count(before) != 1:
        raise ValueError("Unexpected PLE allocation")
    code = code.replace(before, "                56,\n                torch.uint8,")
    start = code.index(
        "    def dequantize(", code.index("class Qwen4ExpPLEFp8EmbeddingMethod")
    )
    end = code.index("# NVFP4 packs", start)
    updates[COMMON_PLE] = (
        code[:start]
        + """    def embedding(self, layer, input_):
        from mjolnir.ple_int3 import lookup
        return lookup(layer, input_)

    def dequantize(self, layer, embeddings, output_dtype):
        return embeddings.to(output_dtype)


"""
        + code[end:]
    )
    anchor = "                expected_shape = (expected_rows, parameter.shape[1])"
    if updates[PLE].count(anchor) != 1:
        raise ValueError("Unexpected PLE shard loader")
    updates[PLE] = updates[PLE].replace(
        anchor,
        """                from mjolnir.ple_int3 import pack_shard
                if not (isinstance(embedding, Qwen4ExpPLEDeviceEmbedding)
                        and isinstance(method, Qwen4ExpPLEFp8EmbeddingMethod)
                        and embedding.tp_size == 1 and suffix == "weight"):
                    raise ValueError("INT3 requires a resident single-device FP8 PLE table")
                loaded_weight = pack_shard(loaded_weight, parameter.device)
"""
        + anchor,
    )
    updates["mjolnir/ple_int3.py"] = Path(__file__).with_name("ple_int3.py").read_text()
    for name in (PLE, COMMON_PLE, "mjolnir/ple_int3.py"):
        compile(updates[name], name, "exec")


def patches(base):
    from qwen4_ple import patch

    active = int(os.environ.get("QWEN4_EXUO_TOP_K", 8))
    if not 4 <= active <= 8:
        raise ValueError("Expected 4..8 active experts")
    edge = int(os.environ.get("QWEN4_EXUO_FULL_EDGE", 0))
    if not 0 <= edge < 20:
        raise ValueError("Expected 0..19 full layers at each end")

    # vLLM normally creates all 40 routers with one global width. Only override
    # the layer-local copy passed to the sparse block. Keep shared config intact.
    raw = (base / MODEL).read_bytes()
    if sha256(raw).hexdigest() != MODEL_SHA:
        raise ValueError("Unrecognized Exuo model runner")
    original = """                self.mlp = Qwen4ExpSparseMoeBlock(
                    vllm_config=vllm_config,"""
    replacement = f"""                from copy import copy
                if vllm_config.parallel_config.enable_eplb or vllm_config.parallel_config.tensor_parallel_size != 1:
                    raise ValueError("Exuo requires TP=1 and no expert load balancing")
                local = copy(vllm_config)
                local.model_config = copy(vllm_config.model_config)
                local.model_config.hf_text_config = copy(config)
                local.model_config.hf_text_config.num_experts = config.exuo_experts_per_layer[self.layer_idx]
                if {edge} <= self.layer_idx < config.num_hidden_layers - {edge}:
                    local.model_config.hf_text_config.num_experts_per_tok = {active}
                self.mlp = Qwen4ExpSparseMoeBlock(
                    vllm_config=local,"""
    model = raw.decode().replace(original, replacement)
    if replacement not in model:
        raise ValueError("Missing Exuo MoE adapter")
    adaptive = int(os.environ.get("QWEN4_EXUO_ADAPTIVE", 0))
    if adaptive and (active != 8 or edge or not 50 <= adaptive <= 99):
        raise ValueError("Expected 50..99 percent with top eight and no edge override")
    updates = router_patches(
        base, model, os.environ.get("QWEN4_EXUO_ROUTER", "padded"), adaptive
    )
    updates[PLE] = patch((base / PLE).read_text())
    if os.environ.get("QWEN4_EXUO_INT3") == "1":
        int3_patches(base, updates)
    return updates


if __name__ == "__main__":
    check(
        Path(sys.argv[1]),
        Path(sys.argv[4])
        if len(sys.argv) > 4
        else Path(__file__).with_name("routes.json"),
        int(sys.argv[2]) if len(sys.argv) > 2 else 80,
        sys.argv[3] if len(sys.argv) > 3 else "fp8",
        sys.argv[5] if len(sys.argv) > 5 else "none",
    )
