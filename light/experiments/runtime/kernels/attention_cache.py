"""Experimental unit-scale E4M3 cache for selected target attention layers on SM110."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace

import torch


def store_e4m3(layer):
    get_config = layer.get_kv_cache_config

    def cache_config(engine):
        layout = get_config(engine)
        # Inkling's existing FP8 kernels interpret raw bytes as unit-scale E4M3.
        return replace(layout, spec=replace(layout.spec, dtype=torch.uint8))

    layer.get_kv_cache_config = cache_config


@contextmanager
def attention_cache(mode):
    from vllm.models.inkling2.nvidia.attention import Inkling2Attention

    if torch.cuda.get_device_capability() != (11, 0):
        raise ValueError("The experimental target attention cache requires SM110")
    initialize = Inkling2Attention.__init__

    def initialize_cache(layer, config, is_local, *args, **kwargs):
        initialize(layer, config, is_local, *args, **kwargs)
        if mode == "all" or not is_local:
            layer.fp8_kv = True
            for visit in (layer, *layer.pass_caches):
                store_e4m3(visit)

    Inkling2Attention.__init__ = initialize_cache
    try:
        yield
    finally:
        Inkling2Attention.__init__ = initialize


def cache_inventory(model, mode):
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingConvState
    from vllm.models.inkling2.nvidia.attention import Inkling2Attention

    counts, sizes = Counter(), Counter()
    for layer in model.modules():
        if isinstance(layer, Inkling2Attention):
            use_fp8 = mode == "all" or (mode == "global" and not layer.is_local)
            if layer.fp8_kv != use_fp8:
                raise RuntimeError(f"Unexpected FP8 reader setting on {layer.prefix}")
            dtype = torch.uint8 if use_fp8 else torch.bfloat16
            category = ("local" if layer.is_local else "global") + ("_e4m3" if use_fp8 else "_bf16")
            visits = (layer, *layer.pass_caches)
        elif isinstance(layer, InklingConvState):
            dtype, category, visits = torch.bfloat16, "convolution_bf16", (layer,)
        else:
            continue
        for visit in visits:
            cache = visit.kv_cache
            if cache.dtype != dtype or not cache.numel():
                raise RuntimeError(f"{visit.prefix} has unexpected cache {cache.dtype}, {list(cache.shape)}")
            counts[category] += 1
            sizes[category] += cache.numel() * cache.element_size()
    if not any(k.startswith("global_") for k in counts) or not counts["convolution_bf16"]:
        raise RuntimeError("Missing global attention or short-convolution caches")
    return dict(visits=dict(counts), logical_bytes=dict(sizes))
