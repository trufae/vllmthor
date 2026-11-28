"""Request-local source matches from prompt text and already committed visible output."""

from collections import Counter, deque


class SuffixDraft:
    def __init__(self, prompt, anchor, text_marker):
        self.anchor = anchor
        self.marker = text_marker
        self.in_text = text_marker is None
        self.output = []
        self.sources = (prompt, self.output)
        self.ends = {}
        self.last_source = None
        self.run = 0
        start = max(0, len(prompt) - 32768)
        for i in range(start, len(prompt)):
            if prompt[i] >= 199998:
                start = i + 1
            elif i - start >= anchor:
                self.add(0, i)

    def add(self, source, end):
        key = tuple(self.sources[source][end - self.anchor:end])
        hits = self.ends.get(key)
        if hits is None:
            hits = self.ends[key] = deque(maxlen=12)
        hits.append((source, end))

    def observe(self, block):
        for token in block:
            if token >= 199998:
                self.in_text = self.marker is None or token == self.marker
                self.run = 0
                self.output.append(-1)
            elif self.in_text:
                if self.run >= self.anchor:
                    self.add(1, len(self.output))
                self.output.append(token)
                self.run += 1

    def offer(self, suffix, size):
        if size < self.anchor:
            return []
        key = tuple(suffix[-self.anchor:])
        matches = []
        for source, end in self.ends.get(key, ()):
            ids = self.sources[source]
            if len(ids) - end < self.anchor:
                continue
            length = self.anchor
            while length < min(end, len(suffix), 192):
                token = ids[end - length - 1]
                if token < 0 or token >= 199998 or token != suffix[-length - 1]:
                    break
                length += 1
            continuation = tuple(ids[end:end + 8])
            matches.append((length, continuation, source, end))
        if not matches:
            return []
        longest = max(row[0] for row in matches)
        nearest = [row for row in matches if row[0] == longest]
        frequency = Counter(row[1] for row in nearest)
        _, _, source, end = max(nearest, key=lambda row: (frequency[row[1]], row[2], row[3]))
        self.last_source = source
        proposal = self.sources[source][end:end + size]
        stop = next((i for i, token in enumerate(proposal) if token < 0 or token >= 199998), len(proposal))
        return proposal[:stop]


def pays_to_check(stats, size):
    checks = stats["copy_attempts"]
    if not checks or not stats["steady_native_tokens"] or not stats["copy_proposed"]:
        return True
    # Use only this request's prior verified outcomes. Both costs include dispatch.
    fraction = stats["copy_matched"] / stats["copy_proposed"]
    native_per_token = stats["steady_native_s"] / stats["steady_native_tokens"]
    avoided = size * fraction * native_per_token
    lookup_cost = stats["lookup_s"] / max(1, stats["lookups"])
    return avoided > lookup_cost + stats["check_s"] / checks + stats.get("last_restart_s", 0)
