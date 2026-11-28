"""Verbatim source spans and ranking for Light's context budget."""

from collections import Counter
from dataclasses import dataclass
import math
import re


STOP = set("a an the in for by is at how be it of to on and are do me its with or as use what which this that "
           "only give return json keys source sources following please".split())
WORDS = re.compile(r"[^\W_]+(?:[._/-][^\W_]+)*", re.UNICODE)
RULE = re.compile(r"\b(must|never|without|exclude|instead|replaces|constraint|no longer|avoid|required)\b", re.I)


def terms(text):
    counts = Counter()
    for original in WORDS.findall(text):
        split = re.sub(r"([a-z])([A-Z])", r"\1 \2", original)
        for word in {original.lower(), *re.findall(r"[^\W_]+", split.lower())} - STOP:
            if len(word) > 1 or word.isdigit():
                counts[word] += 1
    return counts


@dataclass
class Span:
    order: int
    name: str
    text: str
    start: int
    end: int
    words: Counter
    label: str


def passages(order, name, text):
    # Character offsets keep source evidence traceable even for a single minified line.
    start = 0
    while start < len(text):
        end = min(start + 896, len(text))
        if end < len(text):
            split = text.rfind("\n", start + 384, end)
            if split >= 0:
                end = split + 1
        body = text[start:end]
        yield Span(order, name, body, start, end, terms(body),
                   f"[{name} chars {start}..{end}]")
        start = end


def ranked(spans, question):
    query = terms(question)
    freq = Counter(w for s in spans for w in s.words)
    total = len(spans)
    file_terms = {name: terms(name) for name in {s.name for s in spans}}
    def score(s):
        value = 0.0
        for w in query.keys() & (s.words.keys() | file_terms[s.name].keys()):
            idf = math.log1p((total - freq[w] + 0.5) / (freq[w] + 0.5))
            n = s.words[w]
            value += min(query[w], 3) * idf * (n / (n + 1.4) + 1.5 * (w in file_terms[s.name]))
        return value
    scores = [score(s) for s in spans]
    # Resolve concrete cross-file references from the best first-hop matches.
    order = sorted(range(total), key=lambda i: scores[i], reverse=True)
    links = set()
    for i in order[:4]:
        if scores[i] > 0:
            links.update(w for w in spans[i].words if any(c in w for c in "._/") and 1 < freq[w] <= 12)
    for i, s in enumerate(spans):
        scores[i] += 1.8 * len(links & (s.words.keys() | file_terms[s.name].keys()))
        if scores[i] and RULE.search(s.text):
            scores[i] *= 1.12
    threshold = max(0.75, 0.10 * max(scores, default=0))
    relevant = (i for i in range(total) if scores[i] >= threshold)
    return sorted(relevant, key=lambda i: (scores[i], spans[i].order, spans[i].start), reverse=True)


IDENTIFIER = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b")


def symbol_spans(order, name, source, question):
    """Retain a declaration with its following body lines, even across lexical passage cuts."""
    identifiers = set(IDENTIFIER.findall(question))
    if not identifiers:
        return
    seen = set()
    for match in IDENTIFIER.finditer(source):
        if match.group() not in identifiers:
            continue
        start = source.rfind("\n", 0, match.start()) + 1
        if start in seen:
            continue
        seen.add(start)
        end = source.find("\n", match.end())
        if end < 0:
            end = len(source)
        line = source[start:end]
        # A declaration without a body and a call site fit on one line.
        if "{" in line or line.lstrip().startswith(("def ", "async def ", "class ")):
            stop = min(len(source), start + 768)
            lines = source[start:stop].splitlines(keepends=True)[:12]
            end = start
            for body_line in lines:
                end += len(body_line)
                if body_line.startswith("}"):
                    break
        body = source[start:end]
        yield Span(order, name, body, start, end, terms(body),
                   f"[{name} chars {start}..{end} symbol]")


def ranked_symbols(spans, question):
    """Prefer verbatim definitions of named symbols. Keep lexical candidates for indirect questions."""
    lexical = ranked(spans, question)
    names = set(IDENTIFIER.findall(question))
    specific = []
    for i, span in enumerate(spans):
        if not span.label.endswith(" symbol]"):
            continue
        line = span.text.splitlines()[0]
        definition = line.startswith(("#define ", "def ", "class ", "async def ")) or (
            not line[0].isspace() and ("(" in line or "=" in line))
        specific.append((definition, len(set(IDENTIFIER.findall(line)) & names),
                         "{" in line, -span.order, -span.start, i))
    exact = [item[-1] for item in sorted(specific, reverse=True)]
    return list(dict.fromkeys([*exact, *lexical]))
