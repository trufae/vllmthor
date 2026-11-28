"""Bounded, low-rank corrections to the frozen Inkling target's output logits."""

from contextlib import contextmanager
from functools import wraps
import math
from pathlib import Path
from unittest.mock import patch

from safetensors import safe_open
import torch
import torch.nn.functional as F


def correction(hidden, down, up, cap):
    normalized = F.layer_norm(hidden.float(), (hidden.shape[-1],))
    return cap * torch.tanh(F.linear(F.linear(normalized, down), up) / cap)


def load_adapter(path, revision, hidden_size, vocab_size, device):
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        meta = weights.metadata()
        if not meta or meta.get("format") != "light-target-logits-v1" or meta.get("revision") != revision:
            raise ValueError("Target adapter format or checkpoint revision mismatch")
        ids, down, up = (weights.get_tensor(key) for key in ("ids", "down", "up"))
    cap = float(meta["cap"])
    if (ids.dtype != torch.long or ids.ndim != 1 or not len(ids) or ids[0] < 0 or ids[-1] >= vocab_size
            or not torch.all(ids[1:] > ids[:-1]) or not math.isfinite(cap) or cap <= 0
            or down.ndim != 2 or down.shape[1] != hidden_size or down.shape[0] < 1
            or up.shape != (len(ids), down.shape[0]) or down.dtype != torch.float32 or up.dtype != torch.float32
            or not torch.isfinite(down).all() or not torch.isfinite(up).all()):
        raise ValueError("Invalid target adapter dimensions, values or output IDs")
    info = dict(weights=Path(path).name, revision=revision, cap=cap, rank=down.shape[0], rows=len(ids))
    return ids.to(device), down.to(device), up.to(device), info


@torch.inference_mode()
def check_target_adapter(target, path):
    model = target.model
    config = model.text_config
    ids, down, up, info = load_adapter(path, target.snapshot.name, config.hidden_size, config.vocab_size,
                                        next(model.parameters()).device)
    ids_in = target.tokenizer.encode("A test finished with exit code 1. Report whether it passed.",
                                     add_special_tokens=False)
    seed, features = target.run(ids_in, rows=len(ids_in))
    hidden = features[:, -1].contiguous()
    base = model.logits_processor(model.lm_head, hidden)
    actual = model.compute_logits(hidden)
    expected = base.clone()
    delta = correction(hidden, down, up, info["cap"]).to(base.dtype)
    expected.index_copy_(-1, ids, base.index_select(-1, ids) + delta)
    maximum = (base.index_select(-1, ids) - actual.index_select(-1, ids)).abs().max().item()
    if not torch.equal(actual, expected) or not math.isfinite(maximum) or maximum == 0:
        raise RuntimeError("Loaded target scores failed the sparse adapter comparison")
    return dict(positions=len(hidden), maximum_logit_change=maximum,
                changed_top1=int((actual.argmax(-1) != base.argmax(-1)).sum()),
                native_next=seed[0], scored_next=int(actual[-1].argmax()))


@contextmanager
def install_target_adapter(path, revision):
    from vllm.models.inkling2.nvidia.model import Inkling2ForConditionalGeneration

    constructor = Inkling2ForConditionalGeneration.__init__

    @wraps(constructor)
    def initialize(model, *args, **kwargs):
        constructor(model, *args, **kwargs)
        config = model.text_config
        ids, down, up, info = load_adapter(path, revision, config.hidden_size, config.vocab_size,
                                           next(model.parameters()).device)
        original = model.compute_logits

        def compute_logits(hidden_states):
            logits = original(hidden_states)
            if logits is not None:
                delta = correction(hidden_states, down, up, info["cap"])
                logits.index_copy_(-1, ids, logits.index_select(-1, ids) + delta.to(logits.dtype))
            return logits

        model.compute_logits = compute_logits
        model.light_target_adapter = info

    with patch.object(Inkling2ForConditionalGeneration, "__init__", initialize):
        yield
