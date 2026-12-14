"""Greedy DSpark Markov correction directly on prompt-selected vocabulary rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _score(Fold, Latent, Base, Bias, Counts, Winners, Scores,
           size, penalty, ROWS: tl.constexpr, RANK: tl.constexpr,
           FOLD_ROW: tl.constexpr, FOLD_COL: tl.constexpr, COUNT_STRIDE: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, RANK)
    weight = tl.load(Fold + row[:, None] * FOLD_ROW + col[None, :] * FOLD_COL, row[:, None] < size, 0)
    x = tl.load(Latent + col)
    score = tl.sum(weight.to(tl.float32) * x[None, :].to(tl.float32), axis=1)
    score += tl.load(Base + row, row < size, 0).to(tl.float32)
    score += tl.load(Bias + row, row < size, 0).to(tl.float32)
    score -= penalty * tl.load(Counts + row * COUNT_STRIDE, row < size, 0)
    score = tl.where((row < size) & (score == score), score, -float("inf"))
    top = tl.max(score, 0)
    winner = tl.min(tl.where((row < size) & (score == top), row, 0x7fffffff), 0)
    tl.store(Winners + tl.program_id(0), winner)
    tl.store(Scores + tl.program_id(0), top)


@triton.jit
def _choose(Winners, Scores, Vocab, Counts, Token, ntiles, TILE: tl.constexpr, COUNT_STRIDE: tl.constexpr):
    col = tl.arange(0, TILE)
    scores = tl.load(Scores + col, col < ntiles, -float("inf"))
    best = tl.argmax(scores, axis=0, tie_break_left=True)
    row = tl.load(Winners + best)
    tl.store(Token, tl.load(Vocab + row))
    count = Counts + row * COUNT_STRIDE
    tl.store(count, tl.minimum(tl.load(count) + 1.0, 8.0))


def choose(fold, latent, base, bias, counts, vocab, penalty):
    size, rank = fold.shape
    if not size or counts.ndim != 1 or counts.numel() != size:
        raise ValueError("A nonempty shortlist needs one repetition count per row")
    rows = 16
    tiles = triton.cdiv(size, rows)
    scores = torch.empty(tiles, device=fold.device, dtype=torch.float32)
    winners = torch.empty_like(scores, dtype=torch.int32)
    token = torch.empty(1, device=fold.device, dtype=torch.long)
    _score[(tiles,)](fold, latent.contiguous(), base.contiguous(), bias.contiguous(), counts, winners, scores,
                     size, penalty, rows, rank, fold.stride(0), fold.stride(1), counts.stride(0))
    _choose[(1,)](winners, scores, vocab.contiguous(), counts, token, tiles, triton.next_power_of_2(tiles), counts.stride(0))
    return token
