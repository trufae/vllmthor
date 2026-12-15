"""Check the draft vocabulary and all FP8 MLP projections on an idle Thor GPU."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from thor_latin import CANDIDATES, TOKENIZER, install_draft_mlp, latin_vocabulary
from tokenizers import Tokenizer
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

WEIGHTS = (
    "models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/"
    "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7/model.safetensors"
)


def check_tokens(path):
    ids = latin_vocabulary(path)
    assert len(set(ids)) == len(ids) == CANDIDATES
    assert set(range(256)).issubset(ids)
    assert {t["id"] for t in json.loads(path.read_bytes())["added_tokens"]}.issubset(
        ids
    )
    tokenizer = Tokenizer.from_file(str(path))
    for text in (
        "def merge(items):\n    return sorted(items)",
        "El año próximo será mejor.",
    ):
        assert set(tokenizer.encode(text).ids).issubset(ids)
    # Verify the filter independently using the original tokenizer's decoder.
    for i in ids:
        if i >= 256:
            assert not any(0x4E00 <= ord(c) <= 0x9FFF for c in tokenizer.decode([i]))
    print(f"Checked {len(ids):,} draft token IDs")


def projection(weight):
    proj = torch.nn.Module()
    proj.register_buffer("weight", weight)
    proj.quant_method = UnquantizedLinearMethod()
    return proj


@torch.inference_mode()
def check_projections(path):
    torch.manual_seed(42)
    layers = []
    with safe_open(str(path), framework="pt", device="cuda:0") as f:
        for i in range(5):
            prefix = f"layers.{i}.mlp."
            up = torch.cat(
                [f.get_tensor(prefix + p + "_proj.weight") for p in ("gate", "up")]
            )
            down = f.get_tensor(prefix + "down_proj.weight")
            layers.append(
                SimpleNamespace(
                    mlp=SimpleNamespace(
                        gate_up_proj=projection(up), down_proj=projection(down)
                    )
                )
            )
    install_draft_mlp(SimpleNamespace(model=SimpleNamespace(layers=layers)))
    worst = 0.0
    for layer in layers:
        for proj in (layer.mlp.gate_up_proj, layer.mlp.down_proj):
            assert proj.thor_fp8.dtype == torch.float8_e4m3fn
            for m in (8, 16, 24, 32, 33):
                x = torch.randn(
                    m, proj.weight.shape[1], dtype=torch.bfloat16, device="cuda"
                )
                expected = torch.nn.functional.linear(x, proj.weight)
                out = proj.quant_method.apply(proj, x)
                assert out.shape == expected.shape and out.dtype == expected.dtype
                if m > 32:
                    torch.testing.assert_close(out, expected, rtol=0, atol=0)
                else:
                    error = (
                        out.float() - expected.float()
                    ).norm() / expected.float().norm()
                    assert error < 0.06, error
                    worst = max(worst, error.item())
    print(
        f"Checked 40 FP8 projections and 10 BF16 fallbacks. Worst relative L2 error {worst:.2%}"
    )


if __name__ == "__main__":
    hub = Path(os.environ["HF_HUB_CACHE"])
    check_tokens(hub / TOKENIZER)
    check_projections(hub / WEIGHTS)
