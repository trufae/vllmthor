"""A bounded, process-local store of target observations for opt-in conversation fitting."""

from array import array
from collections import OrderedDict
import hashlib
from dataclasses import dataclass

import torch


@dataclass
class Observations:
    ids: list[int]
    taps: torch.Tensor
    importance: list[torch.Tensor]
    fingerprint: bytes
    adapter: dict


def fingerprint(ids, anchor):
    digest = hashlib.blake2s(array("I", ids))
    digest.update(array("I", [anchor]))
    return digest.digest()


class ConversationCache:
    def __init__(self, capacity=8, rows=64):
        self.entries = OrderedDict()
        self.capacity = capacity
        self.rows = rows

    def get(self, key):
        if key not in self.entries:
            return None
        self.entries.move_to_end(key)
        return self.entries[key]

    def update(self, key, ids, taps, draft, signature):
        if key is None:
            return
        previous = self.get(key)
        count = min(self.rows, len(ids))
        ids, taps = ids[-count:], taps[-count:].detach()
        if previous is not None and count < self.rows:
            keep = self.rows - count
            ids = previous.ids[-keep:] + ids
            taps = torch.cat((previous.taps[-keep:], taps))
        self.entries[key] = Observations(ids, taps.clone(), draft.importance, signature, draft.adapter())
        if len(self.entries) > self.capacity:
            self.entries.popitem(last=False)

    def discard(self, key):
        return self.entries.pop(key, None) is not None


def landmark_positions(ids, slots=32):
    """Give each part of a long prefix two durable positions near a rare query token."""
    from collections import Counter

    if len(ids) <= 256:
        return []
    query = {t for t in ids[-96:] if 255 < t < 199998}
    freq = Counter(t for t in ids if t in query)
    end = len(ids) - 128  # The normal ring already retains the tail.
    bands = min(slots // 2, end // 2)
    positions = []
    for i in range(bands):
        lo, hi = end * i // bands, end * (i + 1) // bands
        found = min((j for j in range(lo, hi) if ids[j] in freq),
                    key=lambda j: freq[ids[j]], default=(lo + hi) // 2)
        # A causal state shortly after an identifier can include its assigned value.
        start = min(found + 3, hi - 2)
        positions.extend((start, start + 1))
    return positions
