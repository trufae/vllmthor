"""Budgeted, verbatim context selection for source files and conversation history."""

from collections import Counter

from evidence import RULE, Span, passages, ranked, symbol_spans, ranked_symbols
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
        elif req.context_mode in ("focused", "symbols"):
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
        mode = req.context_mode if req.context_mode in ("focused", "symbols") else "native"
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
    function_calls = set()
    whole_functions = []
    for i, (m, name, protect, doc) in enumerate(units):
        body = m.get("content") or ""
        if req.prefer_function_results and m["role"] == "assistant":
            for call in m.get("tool_calls") or []:
                if call.get("id") and call.get("function", {}).get("name") == "files_get_function":
                    function_calls.add(call["id"])
        if req.prefer_function_results and m["role"] == "user" and not doc:
            function_calls.clear()
            whole_functions.clear()
        if protect:
            base.append(dict(m, content=f"\n### Source {name}\n{body}") if doc else m)
            if body:
                pinned.append(name)
        else:
            if m["role"] == "tool":
                bounds = body[:640] + "\n[…]\n" + body[-1800:] if i == len(units) - 1 else ""
                base.append(dict(m, content=bounds))
                if not bounds and m.get("tool_call_id") in function_calls and body.startswith("Function "):
                    whole_functions.append(Span(i, name, body, 0, len(body), Counter(),
                                                f"[{name} chars 0..{len(body)} complete function]"))
            else:
                base.append(None)
            spans.extend(passages(i, name, body))
            if req.context_mode == "symbols":
                spans.extend(symbol_spans(i, name, body, query))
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
    ranking = ranked_symbols(spans, question) if req.context_mode == "symbols" else ranked(spans, question)
    if whole_functions:
        # Prefer recent reads; if a full result exceeds the remaining budget its normal excerpts still compete.
        start = len(spans)
        spans.extend(reversed(whole_functions))
        ranking = [*range(start, len(spans)), *ranking]
    for idx in ranking:
        s = spans[idx]
        if (req.context_mode == "symbols" or whole_functions) and any(
                spans[j].order == s.order and spans[j].start < s.end and s.start < spans[j].end for j in selected):
            continue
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
    return ids, dict(mode="symbols" if req.context_mode == "symbols" else "focused", original_tokens=original, retained_tokens=len(ids), pinned=pinned,
                     selected=[dict(source=spans[i].name, start=spans[i].start, end=spans[i].end) for i in selected])
