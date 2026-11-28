"""Budgeted, verbatim context selection for source files and conversation history."""

from collections import Counter
from dataclasses import dataclass
import math
import re

from pydantic import BaseModel, ConfigDict, Field
from vllm.renderers.inkling import _resolve_inkling2_reasoning_effort, render_inkling2_messages


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1, max_length=256)
    text: str
    pin: bool = False


class FocusBudgetError(ValueError):
    def __init__(self, message, *, budget, required):
        super().__init__(message)
        self.budget = budget
        self.required = required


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


def prepare(req, engine, *, header_tokens=2, routing_tokens=0, parallel_tool_calls=False):
    effort = _resolve_inkling2_reasoning_effort(req.reasoning_effort or "none")
    render = lambda messages: render_inkling2_messages(
        messages, engine.renderer, tools=req.tools, tool_choice=req.tool_choice,
        parallel_tool_calls=parallel_tool_calls, reasoning_effort=effort)
    messages = [m.copy() for m in req.messages]
    last_user = next((i for i in reversed(range(len(messages))) if messages[i]["role"] == "user"), None)
    if last_user is None and (req.sources or req.constraints):
        raise ValueError("Sources and constraints require a user message")
    extra = ""
    if req.constraints:
        extra = "\n\nUser constraints:\n" + "\n".join("- " + c for c in req.constraints)
        messages[last_user]["content"] = (messages[last_user].get("content") or "") + extra
    sources = "".join(f"\n### Source {s.name}\n{s.text}" for s in req.sources)
    full = messages.copy()
    if sources:
        full.insert(last_user, dict(role="user", content=sources))
    ids = render(full)
    original = len(ids)
    # Routing and answering are separate forwards over the same input.
    capacity = engine.limit - max(routing_tokens, header_tokens + req.max_tokens)
    budget = capacity
    if req.context_mode != "native":
        if req.focus_tokens is not None:
            budget = min(capacity, req.focus_tokens)
        elif req.context_mode == "focused":
            budget = min(capacity, 3072)

    def exceeds_budget(kind, needed):
        if needed > capacity:
            return ValueError(f"{kind} needs {needed} input tokens including {len(req.tools)} declared tools. "
                              f"The {engine.limit}-token context allows {max(0, capacity)} input tokens with "
                              f"max_tokens={req.max_tokens}, up to {header_tokens} reply framing tokens, "
                              f"and {routing_tokens} tokens for the separate routing step. "
                              "Reduce the input or requested output, or launch Light with a larger --context.")
        return FocusBudgetError(
            f"{kind} needs {needed} input tokens including {len(req.tools)} declared tools. "
            f"The focus budget is {budget} tokens. The model allows {capacity} input tokens "
            "for this request. Increase focus_tokens or use auto mode without a focus cap.",
            budget=budget, required=needed)

    if original <= budget:
        mode = "focused" if req.context_mode == "focused" else "native"
        return ids, dict(mode=mode, original_tokens=original, retained_tokens=len(ids), selected=[])
    if req.context_mode == "native" or capacity <= 0:
        raise exceeds_budget("Rendered prompt", original)
    # Keep all message roles and tool-call envelopes in their native order. Optional plain
    # messages may be omitted. All offsets in the response point into the caller's input.
    units = []
    query = (messages[last_user].get("content") or "") if last_user is not None else ""
    for i, m in enumerate(messages):
        if i == last_user:
            for s in req.sources:
                units.append((dict(role="user", content=s.text), s.name, s.pin, True))
        body = m.get("content") or ""
        latest_result = i == len(messages) - 1 and m["role"] == "tool"
        protect = (m["role"] in ("system", "developer") or i == last_user or latest_result
                   or bool(m.get("tool_calls"))
                   or (m["role"] == "user" and len(body) <= 640 and bool(RULE.search(body))))
        # A paste may contain a whole repository followed by the actual request. Keep
        # both ends, offer the body as verbatim evidence, and keep explicit constraints.
        if (i == last_user or latest_result) and len(engine.renderer.encode_text(body)) > budget // 2:
            body = body.removesuffix(extra) if i == last_user and extra else body
            cut1 = min(640, len(body) // 4)
            cut2 = max(cut1, len(body) - 1800)
            prefix, suffix = body[:cut1], body[cut2:]
            if i == last_user:
                query = prefix + "\n" + suffix + extra
            if m["role"] == "user":
                units.append((dict(role="user", content=body), f"message-{i}-paste", False, False))
            else:
                # Reconstruct one tool result with both boundary excerpts plus ranked spans.
                protect = False
            if i == last_user:
                m = dict(m, content=prefix + "\n[…]\n" + suffix + extra)
        units.append((m, f"message-{i}", protect, False))
    base = []
    spans = []
    pinned = []
    for i, (m, name, protect, doc) in enumerate(units):
        body = m.get("content") or ""
        if protect:
            base.append(dict(m, content=f"\n### Source {name}\n{body}") if doc else m)
            if body:
                pinned.append(name)
        else:
            if m["role"] == "tool":
                bounds = body[:640] + "\n[…]\n" + body[-1800:] if i == len(units) - 1 else ""
                base.append(dict(m, content=bounds))
            else:
                base.append(None)
            spans.extend(passages(i, name, body))
    def assemble(selected):
        chunks = {}
        for idx in sorted(selected, key=lambda n: (spans[n].order, spans[n].start)):
            s = spans[idx]
            chunks.setdefault(s.order, []).append(s.label + "\n" + s.text)
        packed = []
        for i, m in enumerate(base):
            if i in chunks:
                parts = chunks[i].copy()
                if m and m.get("content"):
                    parts.append(m["content"])
                packed.append(dict(units[i][0], content="\n\n".join(parts)))
            elif m is not None:
                packed.append(m)
        return render(packed)
    initial = assemble([])
    if len(initial) > budget:
        raise exceeds_budget("Pinned text, latest task and tool framing", len(initial))
    question = query
    if messages[-1]["role"] == "tool":
        question += "\n" + (messages[-1].get("content") or "")[-1500:]
    available = budget - len(initial)
    selected = []
    for idx in ranked(spans, question):
        s = spans[idx]
        if available < 24:
            break
        cost = len(engine.renderer.encode_text(s.label + "\n" + s.text)) + 5
        if cost <= available:
            selected.append(idx)
            available -= cost
    ids = assemble(selected)
    while len(ids) > budget and selected:
        selected.pop()
        ids = assemble(selected)
    return ids, dict(mode="focused", original_tokens=original, retained_tokens=len(ids), pinned=pinned,
                     selected=[dict(source=spans[i].name, start=spans[i].start, end=spans[i].end) for i in selected])
