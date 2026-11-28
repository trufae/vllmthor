"""Verify prompt-fitted token and activation boundaries against a deterministic CPU teacher."""

import _light_path

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from adaptive import checked_fitted_blocks
from target import Target


def next_token(ids, end_at):
    return 99 if len(ids) == end_at else 1 + (sum(ids[-3:]) + len(ids)) % 37


class Teacher(Target):
    def __init__(self, span, reuse, fallback, end_at):
        self.fitted_span, self.fitted_reuse_features = span, reuse
        self.end_at = end_at
        self.cached_tokens, self.scored = 0, 0
        self.prefix_cache = True
        self.keep, self.held, self.blocks = 0, 0, []
        self.layer_ids, self.native_aux, self.layers = (1,), (2,), (2,)
        self.model = SimpleNamespace(set_aux_hidden_state_layers=self.set_layers)
        self.tokenizer = SimpleNamespace(eos_token_id=99)
        self.fallback = fallback

    def set_layers(self, layers):
        self.layers = layers

    def run(self, ids, *, capture, rows, **options):
        assert self.layers == self.native_aux
        taps = torch.tensor(ids[-rows:])
        self.remember_tail(ids, taps)
        return [next_token(ids, self.end_at)], taps if capture else None

    def score_tokens(self, prefix, proposal):
        self.scored += 1
        ids = list(prefix)
        best = []
        for candidate in proposal:
            best.append(next_token(ids, self.end_at))
            ids.append(candidate)
        if self.keep and not (self.fallback and self.scored % 2):
            assert self.layers == self.layer_ids
            start = len(prefix) - 1
            self.blocks.append((torch.arange(start, len(ids)), torch.tensor(ids[start:])))
        return best, None


class Proposer:
    window = 4

    def __init__(self, mistake, end_at):
        self.mistake, self.end_at = mistake, end_at

    def prepare(self, ids, taps, anchor):
        assert taps.tolist() == ids[-self.window:]
        self.prefix = [*ids, anchor]
        self.position = 0

    def step(self):
        token = next_token(self.prefix, self.end_at)
        if self.position == self.mistake:
            token = 98
        self.position += 1
        self.prefix.append(token)
        return [token]


def check():
    counts = dict(cases=0, reuse_cases=0, reused_anchors=0, missing_tails=0)
    ids = [12, 31, 9, 6, 5, 8]
    for span in (7, 14):
        for cap in (1, 2, 8, 27):
            for mistake in (None, 0, 3, span - 1):
                for reuse, fallback in ((False, False), (True, False), (True, True)):
                    for end_at in (None, len(ids) + 4):
                        teacher = Teacher(span, reuse, fallback, end_at)
                        draft = Proposer(mistake, end_at)
                        engine = SimpleNamespace(target=teacher, draft=draft, limit=len(ids) + cap)
                        stats = {}
                        blocks = list(checked_fitted_blocks(engine, ids, cap, None, False, stats))
                        actual = [token for block in blocks for token in block]
                        expected = []
                        for _ in range(cap):
                            expected.append(next_token(ids + expected, end_at))
                            if expected[-1] == 99:
                                break
                        assert expected == actual
                        assert teacher.finish_reason == ("stop" if expected[-1] == 99 else "length")
                        assert sum(stats["accepted_by_position"]) == stats["matched"]
                        assert teacher.layers == teacher.native_aux and not teacher.blocks
                        counts["cases"] += 1
                        counts["reuse_cases"] += int(reuse)
                        counts["reused_anchors"] += stats.get("reused_anchors", 0)
                        counts["missing_tails"] += stats.get("missing_feature_tails", 0)
    assert counts["reused_anchors"] and counts["missing_tails"]
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with patch.object(torch.cuda, "synchronize"):
        args.output.write_text(json.dumps(check(), indent=2) + "\n")
