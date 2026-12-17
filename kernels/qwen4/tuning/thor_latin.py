"""DFlash2 draft and optional target optimizations for Latin text and code on Thor."""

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
COMPACT_ROWS = 140360


def latin_vocabulary(path, *, compact=False):
    """Keep control symbols, raw bytes and Latin merges. Fill by ASCII merge rank."""
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != TOKENIZER_SHA:
        raise ValueError("unexpected tokenizer")
    return select_vocabulary(json.loads(raw), compact=compact)


def select_vocabulary(tokenizer, *, compact=False):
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
    # Draft-only misses can be corrected by the full target. A restricted
    # target must retain every ASCII merge, including rare code identifiers.
    if compact:
        return sorted(symbols + ascii_ids)
    return sorted((symbols + sorted(ascii_ids))[:CANDIDATES])


def configure_latin(*, compact=False):
    """Set up Mjolnir VocabTrim and retain more proposals for verification."""
    if os.environ.get("QWEN4_EXUO") == "1":
        ids = select_vocabulary(json.loads(Path("/model/tokenizer.json").read_bytes()))
    else:
        ids = latin_vocabulary(
            Path(os.environ["HF_HUB_CACHE"]) / TOKENIZER, compact=compact
        )
    size = COMPACT_ROWS if compact else CANDIDATES
    threshold = 0.03
    if os.environ.get("QWEN4_EXUO") == "1":
        threshold = int(os.environ.get("QWEN4_EXUO_VERIFY_PERCENT", "3")) / 100
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid verification threshold")
    if len(ids) != size or len(set(ids)) != size:
        raise ValueError("unexpected draft vocabulary size")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as vocab:
        json.dump(ids, vocab)
    os.environ.update(
        MJOLNIR_DFLASH2_CANDIDATE_HEAD="vt",
        MJOLNIR_DFLASH2_CANDIDATE_VOCAB=vocab.name,
        MJOLNIR_DFLASH2_CANDIDATE_VOCAB_SIZE=str(size),
        MJOLNIR_ADAPTIVE_VERIFY_THETA0=str(threshold),
        MJOLNIR_ADAPTIVE_VERIFY_THETA1=str(threshold),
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


def compact_ids(weight):
    """IDs in the compact FP8 screen refer to rows of the original BF16 head."""
    import torch

    ids = json.loads(Path(os.environ["MJOLNIR_DFLASH2_CANDIDATE_VOCAB"]).read_text())
    if (
        tuple(weight.shape) != (248320, 2048)
        or len(ids) != COMPACT_ROWS
        or sorted(set(ids)) != ids
        or ids[0] != 0
        or ids[-1] >= weight.shape[0]
    ):
        raise ValueError("unexpected Thor compact projection layout")
    return torch.tensor(ids, dtype=torch.long, device=weight.device)


def install_compact_sampling():
    """Run only the final top-k/top-p filter on the screened vocabulary."""
    import numpy as np
    from vllm.v1.worker.gpu.sample.states import SamplingStates

    original = SamplingStates.apply_top_k_top_p

    def apply(self, logits, expanded_idx_mapping, idx_mapping_np):
        ids = getattr(self, "_thor_ids", None)
        if ids is None or np.any(self.top_k.np[idx_mapping_np] >= ids.numel()):
            return original(self, logits, expanded_idx_mapping, idx_mapping_np)
        # Stop-token masks and temperature have already been applied in the
        # global ID space. Excluded logits are -inf. Rejection needs global IDs.
        small = logits.index_select(1, ids)
        filtered = original(self, small, expanded_idx_mapping, idx_mapping_np)
        return logits.index_copy_(1, ids, filtered)

    SamplingStates.apply_top_k_top_p = apply


def compact_edits(module):
    """Build a shared, restricted FP8 projection. Keep global IDs outside screening."""
    if module == "mjolnir/dflash2_head.py":
        return (
            (
                """        src = w.index_select(0, kept)
    else:
        src = w[:vocab]
    w8, scale = lmhead.quantize_rows(src)
    del src""",
                """        screen = getattr(lm_head, "_thor_screen", None)
        if (screen is not None and screen.weight.data_ptr() == w.data_ptr()
                and torch.equal(kept, screen.token_ids)):
            kept, w8, scale = screen.token_ids, screen.w_fp8, screen.scale
            _log.info("Thor compact draft reuses target FP8 rows")
        else:
            w8, scale = lmhead.quantize_rows(w.index_select(0, kept))
    else:
        w8, scale = lmhead.quantize_rows(w[:vocab])""",
            ),
        )
    if module != "mjolnir/qwen4exp/screened_head.py":
        return ()
    return (
        (
            "        self.vocab_size, self.hidden_size = self.weight.shape",
            """        from mjolnir.thor_latin import compact_ids
        self.token_ids = compact_ids(self.weight)
        self.vocab_size, self.hidden_size = self.token_ids.numel(), self.weight.shape[1]""",
        ),
        (
            "torch.empty_like(self.weight, dtype=torch.float8_e4m3fn)",
            "torch.empty((self.vocab_size, self.hidden_size), device=device, dtype=torch.float8_e4m3fn)",
        ),
        (
            "w32 = self.weight[rows].float()",
            "w32 = self.weight.index_select(0, self.token_ids[rows]).float()",
        ),
        ("w = self.weight[rows].double()", "w = w32.double()"),
        # Store original token IDs in the candidate buffer. Only survivors
        # read the mapping. The exact kernel addresses the full BF16 weight
        # and writes directly into the sampler's global-ID logits.
        ("    t_ptr,\n    logits_ptr,", "    t_ptr,\n    ids_ptr,"),
        (
            '    tl.store(logits_ptr + tok * vocab_size + cols, float("-inf"), mask=mask)\n',
            "",
        ),
        (
            "        tl.store(cand_ptr + tok * vocab_size + offs, cols, mask=keep)",
            """        ids = tl.load(ids_ptr + cols, mask=keep, other=0).to(tl.int32)
        tl.store(cand_ptr + tok * vocab_size + offs, ids, mask=keep)""",
        ),
        (
            "    logits_ptr,\n    vocab_size,\n    hidden_size,",
            "    logits_ptr,\n    vocab_size,\n    full_size,\n    hidden_size,",
        ),
        ("logits_ptr + tok * vocab_size + rows", "logits_ptr + tok * full_size + rows"),
        (
            "torch.empty(num_tokens, vocab_size, device=x.device, dtype=x.dtype)",
            'x.new_full((num_tokens, self.weight.shape[0]), float("-inf"))',
        ),
        (
            "            t,\n            logits,",
            "            t,\n            self.token_ids,",
        ),
        (
            "            logits,\n            vocab_size,\n            self.hidden_size,",
            "            logits,\n            vocab_size,\n            self.weight.shape[0],\n            self.hidden_size,",
        ),
        (
            "        # Compile every kernel specialization",
            "        lm_head._thor_screen = head\n        # Compile every kernel specialization",
        ),
        (
            "            head.check = ScreenCheck(int(os.environ[SCREEN_CHECK_ENV]))",
            """            head.check = ScreenCheck(int(os.environ[SCREEN_CHECK_ENV]))
            head.check.ids = head.token_ids""",
        ),
        (
            "        full = full[:, : screened.shape[1]]",
            """        full = full.index_select(1, self.ids)
        screened = screened.index_select(1, self.ids)""",
        ),
        (
            "    Sampler.add_request = add_request",
            """    Sampler.add_request = add_request
    from mjolnir.thor_latin import install_compact_sampling
    install_compact_sampling()""",
        ),
        (
            "        try:\n            return orig_sample(",
            """        sampler.sampling_states._thor_ids = head.token_ids if head.top_k is not None else None
        try:
            return orig_sample(""",
        ),
        (
            "            head.top_k = None",
            "            sampler.sampling_states._thor_ids = None\n            head.top_k = None",
        ),
    )
