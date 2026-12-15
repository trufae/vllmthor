"""Optional DFlash2-only optimizations for Latin text and code on Thor."""

import json
import logging
import os
import tempfile
from hashlib import sha256
from pathlib import Path

_log = logging.getLogger("vllm.mjolnir")
TOKENIZER = (
    "models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/"
    "7d83fac3c8f038eebf69d6373e332853fb5001a7/tokenizer-compat/tokenizer.json"
)
TOKENIZER_SHA = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
CANDIDATES = 98304


def latin_vocabulary(path):
    """Keep control symbols, raw bytes and Latin merges. Fill by ASCII merge rank."""
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != TOKENIZER_SHA:
        raise ValueError("unexpected tokenizer")
    tokenizer = json.loads(raw)
    # Reverse the byte-level BPE tokenizer's printable character mapping.
    byte_ids = [
        i
        for i in range(256)
        if not (33 <= i <= 126 or 161 <= i <= 172 or 174 <= i <= 255)
    ]
    unmap = {256 + j: i for j, i in enumerate(byte_ids)}
    symbols = [t["id"] for t in tokenizer["added_tokens"]]
    ascii_ids = []
    for token, idx in tokenizer["model"]["vocab"].items():
        if idx < 256:
            symbols.append(idx)
            continue
        data = bytes(unmap.get(ord(c), ord(c)) for c in token)
        if data.isascii():
            ascii_ids.append(idx)
            continue
        try:
            text = data.decode()
        except UnicodeDecodeError:
            continue
        if all(ord(c) <= 0x024F or 0x2000 <= ord(c) <= 0x206F for c in text):
            symbols.append(idx)
    return sorted((symbols + sorted(ascii_ids))[:CANDIDATES])


def configure_latin():
    """Set up Mjolnir VocabTrim and retain more proposals for verification."""
    ids = latin_vocabulary(Path(os.environ["HF_HUB_CACHE"]) / TOKENIZER)
    if len(set(ids)) != CANDIDATES:
        raise ValueError("unexpected draft vocabulary size")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as vocab:
        json.dump(ids, vocab)
    os.environ.update(
        MJOLNIR_DFLASH2_CANDIDATE_HEAD="vt",
        MJOLNIR_DFLASH2_CANDIDATE_VOCAB=vocab.name,
        MJOLNIR_DFLASH2_CANDIDATE_VOCAB_SIZE=str(CANDIDATES),
        MJOLNIR_ADAPTIVE_VERIFY_THETA0="0.03",
        MJOLNIR_ADAPTIVE_VERIFY_THETA1="0.03",
    )


def install_draft_mlp(draft):
    """Use FP8 copies of the ten draft MLP projections for small decode batches."""
    import torch
    from mjolnir.qwen4exp.skinny_gemm import _register_ops
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class DraftMLP(UnquantizedLinearMethod):
        def apply(self, layer, x, bias=None):
            m = x.numel() // x.shape[-1]
            if (
                m > 32
                or bias is not None
                or x.dtype != torch.bfloat16
                or x.stride(-1) != 1
            ):
                return super().apply(layer, x, bias)
            k = x.shape[-1]
            if k == 2048:
                cfg = (32, 1, 5, 4) if m <= 8 else (64, 1, 3, 4)
            else:
                cfg = (64, 2, 3, 4)
            out = torch.ops.vllm.mjolnir_skinny_fp8_block_mm(
                x.reshape(m, k), layer.thor_fp8, layer.thor_scale, *cfg
            )
            return out.view(*x.shape[:-1], layer.weight.shape[0])

    _register_ops()
    linears = [
        proj
        for layer in draft.model.layers
        for proj in (layer.mlp.gate_up_proj, layer.mlp.down_proj)
    ]
    if len(linears) != 10 or any(
        type(proj.quant_method) is not UnquantizedLinearMethod
        or proj.weight.dtype != torch.bfloat16
        or tuple(proj.weight.shape) not in ((12288, 2048), (2048, 6144))
        for proj in linears
    ):
        _log.warning("Unexpected draft MLP layout, retaining BF16")
        return
    with torch.no_grad():
        for proj in linears:
            n, k = proj.weight.shape
            w = proj.weight.float().reshape(n // 128, 128, k // 128, 128)
            scales = w.abs().amax((1, 3)).clamp_min_(1e-10).div_(448.0)
            q = (w / scales[:, None, :, None]).clamp_(-448, 448).to(torch.float8_e4m3fn)
            proj.register_buffer("thor_fp8", q.view(n, k), persistent=False)
            proj.register_buffer("thor_scale", scales, persistent=False)
            proj.quant_method = DraftMLP()
    _log.info("Thor DFlash2 FP8 draft MLP enabled for %d projections", len(linears))
