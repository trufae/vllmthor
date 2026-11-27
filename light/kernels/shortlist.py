"""Greedy DSpark Markov correction directly on prompt-selected vocabulary rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _score(Fold, Latent, Base, Bias, Counts, Winners, Scores,
           size, penalty, ROWS: tl.constexpr, RANK: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, RANK)
    weight = tl.load(Fold + row[:, None] * RANK + col[None, :], row[:, None] < size, 0)
    x = tl.load(Latent + col)
    score = tl.sum(weight.to(tl.float32) * x[None, :].to(tl.float32), axis=1)
    score += tl.load(Base + row, row < size, 0).to(tl.float32)
    score += tl.load(Bias + row, row < size, 0).to(tl.float32)
    score -= penalty * tl.load(Counts + row, row < size, 0)
    score = tl.where(row < size, score, -float("inf"))
    top = tl.max(score, 0)
    winner = tl.min(tl.where(score == top, row, 0x7fffffff), 0)
    tl.store(Winners + tl.program_id(0), winner)
    tl.store(Scores + tl.program_id(0), top)


@triton.jit
def _choose(Winners, Scores, Vocab, Counts, Token, ntiles, TILE: tl.constexpr):
    col = tl.arange(0, TILE)
    scores = tl.load(Scores + col, col < ntiles, -float("inf"))
    best = tl.argmax(scores, axis=0, tie_break_left=True)
    row = tl.load(Winners + best)
    tl.store(Token, tl.load(Vocab + row))
    tl.store(Counts + row, tl.minimum(tl.load(Counts + row) + 1.0, 8.0))


def choose(fold, latent, base, bias, counts, vocab, penalty):
    size, rank = fold.shape
    rows = 16
    tiles = triton.cdiv(size, rows)
    scores = torch.empty(tiles, device=fold.device, dtype=torch.float32)
    winners = torch.empty_like(scores, dtype=torch.int32)
    token = torch.empty(1, device=fold.device, dtype=torch.long)
    _score[(tiles,)](fold, latent, base, bias, counts, winners, scores,
                     size, penalty, ROWS=rows, RANK=rank)
    _choose[(1,)](winners, scores, vocab, counts, token, tiles, triton.next_power_of_2(tiles))
    return token
