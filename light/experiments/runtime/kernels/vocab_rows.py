"""Copy displaced DSpark shortlist rows and their token IDs in one GPU launch."""

import triton
import triton.language as tl


@triton.jit
def _copy_vector(src, dst, token, slot, col, WIDTH: tl.constexpr):
    value = tl.load(src + token * WIDTH + col, col < WIDTH, 0)
    tl.store(dst + slot * WIDTH + col, value, col < WIDTH)


@triton.jit
def _replace_rows(positions, tokens, ids, w, scale, fold, fold_scale, bias, fold_weight,
                  out_w, out_scale, out_fold, out_fold_scale, out_bias, out_fold_weight,
                  WIDTH: tl.constexpr, RANK: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    token = tl.load(tokens + row)
    slot = tl.load(positions + row)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    _copy_vector(w, out_w, token, slot, col, WIDTH)
    if tile * BLOCK < RANK:
        _copy_vector(fold, out_fold, token, slot, col, RANK)
        _copy_vector(fold_weight, out_fold_weight, token, slot, col, RANK)
    if tile == 0:
        tl.store(out_scale + slot, tl.load(scale + token))
        tl.store(out_fold_scale + slot, tl.load(fold_scale + token))
        tl.store(out_bias + slot, tl.load(bias + token))
        tl.store(ids + slot, token)


class ShortlistRowCopy:
    def __init__(self, full, local, block=128):
        self.full = full
        self.local = local
        self.block = block
        widths = []
        for source, destination in zip(full, local, strict=True):
            if (not source.is_contiguous() or not destination.is_contiguous()
                    or source.dtype != destination.dtype or source.shape[1:] != destination.shape[1:]):
                raise ValueError("Fused shortlist refresh needs matching contiguous rows")
            widths.append(source.numel() // source.shape[0])
        self.width, scale, self.rank, fold_scale, bias, rank = widths
        if scale != 1 or fold_scale != 1 or bias != 1 or rank != self.rank:
            raise ValueError("Unsupported DSpark scale, bias or recurrent row shape")

    def __call__(self, positions, tokens, ids):
        block = self.block
        grid = (positions.numel(), triton.cdiv(max(self.width, self.rank), block))
        _replace_rows[grid](positions, tokens, ids, *self.full, *self.local,
                            self.width, self.rank, block, num_warps=4)
