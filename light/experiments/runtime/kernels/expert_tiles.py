"""Experimental Humming tiles for small expert projections on Thor."""

from contextlib import contextmanager
import json


# Keep four warps and the existing eight-row alignment for each candidate.
TILES = {
    "n128k128": ((8, 128, 128), (8, 64, 64)),
    "n128k64": ((8, 128, 64), (8, 32, 64)),
    "n64k128": ((8, 64, 128), (8, 32, 64)),
}


def schedule(stock, tile, row_interval=(0, 64)):
    if tile == "stock":
        return stock
    block, warp = TILES[tile]
    result = []
    for lower, upper, config in stock:
        begin, end = max(lower, row_interval[0]), min(upper, row_interval[1])
        if begin >= end or config["block_shape"][0] != 8:
            result.append((lower, upper, config))
            continue
        if lower < begin:
            result.append((lower, begin, config))
        result.append((begin, end, dict(config, block_shape=block, warp_shape=warp)))
        if upper > end:
            result.append((end, upper, config))
    return result


@contextmanager
def expert_tiles(tiles, mxfp8_tiles="stock/stock", source_gate_tile="stock"):
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import HummingExperts
    initialize = HummingExperts.__init__

    def initialize_tiles(experts, weights, shapes, nvfp4, *args, **kwargs):
        initialize(experts, weights, shapes, nvfp4, *args, **kwargs)
        pair = tiles if nvfp4 else mxfp8_tiles
        for name, tile in zip(("w13", "w2"), pair.split("/"), strict=True):
            if tile != "stock" or (nvfp4 and name == "w13" and source_gate_tile != "stock"):
                tuning = schedule(experts.tunings[name], tile)
                if nvfp4 and name == "w13":
                    tuning = schedule(tuning, source_gate_tile, row_interval=(799, 800))
                experts.tunings[name] = tuning
                experts.tuning_strs[name] = json.dumps(tuning)

    HummingExperts.__init__ = initialize_tiles
    try:
        yield
    finally:
        HummingExperts.__init__ = initialize
