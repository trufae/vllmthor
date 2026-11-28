"""Exercise focus budgeting and retained message boundaries on the actual Inkling tokenizer."""

import _light_path

from pathlib import Path
import json
from types import SimpleNamespace

from transformers import AutoTokenizer
from vllm.renderers.inkling import _HfBackedTmlTokenizer

from chat import ChatRequest, definitions, native_reply, prepare_reply
from context import prepare


def main():
    hub = Path("/root/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini")
    tokenizer = AutoTokenizer.from_pretrained(hub / "snapshots" / (hub / "refs/main").read_text().strip())
    engine = SimpleNamespace(renderer=_HfBackedTmlTokenizer(tokenizer, split_special_tokens=True), limit=266240)
    tools = [{"type": "function", "function": {"name": name, "parameters": {"type": "object",
              "properties": {"n": {"type": "integer"}}, "required": ["n"]}}} for name in ("a", "b")]
    body = "".join('<|message_model|><|content_invoke_tool_json|>' +
                   json.dumps({"name": name, "args": {"n": value}}) + '<|end_message|>'
                   for name, value in (("a", 1), ("b", 2)))
    tokens = tokenizer.encode(body, add_special_tokens=False)
    fake = SimpleNamespace(target=SimpleNamespace(tokenizer=tokenizer, finish_reason="stop",
                           run=lambda *a, **kw: (tokens, None)))
    req = ChatRequest(messages=[{"role": "user", "content": "Run both"}], tools=tools, parallel_tool_calls=True)
    message, finish, _, _ = next(native_reply(fake, req, [], definitions(tools), {}))
    assert finish == "tool_calls" and [c["function"]["name"] for c in message["tool_calls"]] == ["a", "b"]
    assert [json.loads(c["function"]["arguments"]) for c in message["tool_calls"]] == [{"n": 1}, {"n": 2}]
    first = tokens.index(engine.renderer.encode_special("<|end_message|>")) + 1
    for streamed in (False, True):
        serial = req.model_copy(update={"stream": streamed, "parallel_tool_calls": False})
        closed = []
        def frames(*args):
            try:
                yield tokens[:first - 1]
                yield tokens[first - 1:]
                raise AssertionError("Serial decoding continued past the first complete call")
            finally:
                closed.append(True)
        fake.target.stream = frames
        events = list(native_reply(fake, serial, [], definitions(tools), {}))
        message, finish, count, _ = events[-1]
        assert closed and finish == "tool_calls" and count == first
        assert [c["function"]["name"] for c in message["tool_calls"]] == ["a"]
    fake.target.finish_reason = "length"
    for tail, expected_names in (
            (body, ["a", "b"]),
            (body.removesuffix("<|end_message|>"), ["a", "b"]),
            (body[:body.rindex("2}") + 1], []),
            (body + "<|message_model|>", []),
            ('<|message_model|><|content_invoke_tool_json|>{"name":"a","args":{"n":', [])):
        ids = tokenizer.encode(tail, add_special_tokens=False)
        fake.target.run = lambda *a, **kw: (ids, None)
        msg, finish, count, _ = next(native_reply(fake, req, [], definitions(tools), {}))
        assert finish == ("tool_calls" if expected_names else "length") and count == len(ids)
        assert [c["function"]["name"] for c in msg.get("tool_calls", [])] == expected_names
    visible = "<|message_model|><|content_text|>Checking.<|end_message|>"
    header = "<|message_model|>a"
    for tail, expected_text in (
            (header, ""), (header + '<|content_invoke_tool_json|>{"name":"a","args":', ""),
            (visible + header, "Checking."), ("<|message_model|><|content_text|>a", "a")):
        ids = tokenizer.encode(tail, add_special_tokens=False)
        fake.target.run = lambda *args, **kwargs: (ids, None)
        fake.target.stream = lambda *args: ([token] for token in ids)
        for streamed in (False, True):
            events = list(native_reply(fake, req.model_copy(update={"stream": streamed}), [], definitions(tools), {}))
            message, finish, count, _ = events[-1]
            assert finish == "length" and count == len(ids) and not message.get("tool_calls")
            assert (message["content"] or "") == expected_text
            assert expected_text.startswith("".join(events[:-1]))
    filler = "A different task about pottery. " * 900
    messages = [{"role": "system", "content": "Use the current contract."},
                {"role": "user", "content": "Which value does the juniper_limit identifier have?"}]
    req = ChatRequest(messages=messages, sources=[{"name": "noise.txt", "text": filler},
                      {"name": "final.py", "text": "juniper_limit = 64"},
                      {"name": "pinned.txt", "text": "Only approved rows count.", "pin": True}],
                      constraints=["Round up the final group."], context_mode="focused", focus_tokens=512)
    ids, meta = prepare(req, engine)
    decoded = tokenizer.decode(ids)
    assert meta["original_tokens"] > 4096 and len(ids) == meta["retained_tokens"] <= 512
    assert {"pinned.txt", "message-0", "message-1"} <= set(meta["pinned"])
    for required in ("juniper_limit = 64", "Only approved rows count.", "Round up the final group.",
                     "Use the current contract.", "Which value"):
        assert required in decoded, required
    assert any(s["source"] == "final.py" and s["start"] == 0 for s in meta["selected"])
    native, full = prepare(req.model_copy(update={"context_mode": "native"}), engine)
    assert len(native) == full["original_tokens"] == full["retained_tokens"] > len(ids)
    paste = "Begin task: find juniper_limit.\n" + filler + "\njuniper_limit = 72\n" + filler + "\nEnd task: report juniper_limit."
    paste_req = ChatRequest(messages=[{"role": "user", "content": paste}], constraints=["Use the latest value."],
                            context_mode="focused", focus_tokens=1400)
    ids, _ = prepare(paste_req, engine)
    decoded = tokenizer.decode(ids)
    for text in ("Begin task", "End task", "juniper_limit = 72", "Use the latest value."):
        assert text in decoded, text
    try:
        prepare(ChatRequest(messages=messages, sources=[{"name": "large", "text": filler, "pin": True}],
                            context_mode="focused", focus_tokens=256), engine)
    except ValueError as error:
        assert "Pinned text" in str(error)
    else:
        raise AssertionError("Oversized pinned text must be reported")
    # A default agent request can spend its context on schemas and system instructions.
    tools = [{"type": "function", "function": {"name": name, "description": filler,
              "parameters": {"type": "object", "properties": {}}}} for name in ("lookup_a", "lookup_b")]
    agent = ChatRequest(messages=messages, tools=tools, max_tokens=8192)
    _, headers, suffix, candidates, ids, info = prepare_reply(engine, agent)
    assert info["mode"] == "native" and info["retained_tokens"] == info["original_tokens"] == len(ids) > 4096
    assert headers is None and not suffix and not candidates
    # Exercise the real 256K boundary at preparation time without running a 256K GPU prefill.
    engine.limit = 262144
    long_system = " reference" * (engine.limit - len(ids) - 1024)
    long_messages = [dict(role="system", content=long_system), messages[-1]]
    long_req = agent.model_copy(update={"messages": long_messages, "max_tokens": 128})
    long_info = prepare_reply(engine, long_req)[-1]
    assert long_info["mode"] == "native" and 260000 < long_info["retained_tokens"] < engine.limit
    assert long_info["retained_tokens"] == long_info["original_tokens"]
    reply_room = engine.limit - len(ids)
    exact = agent.model_copy(update={"context_mode": "native", "max_tokens": reply_room})
    assert prepare_reply(engine, exact)[-1]["retained_tokens"] == len(ids)
    try:
        prepare_reply(engine, exact.model_copy(update={"max_tokens": reply_room + 1}))
    except ValueError as error:
        assert "262144-token context" in str(error) and "focus budget" not in str(error)
    else:
        raise AssertionError("Output crossing the context boundary must be rejected")
    # With one output token, the tool-selection question can be the longer forward.
    required = agent.model_copy(update={"tool_choice": "required"})
    _, headers, suffix, candidates, ids, _ = prepare_reply(engine, required)
    reply_frame = max(map(len, headers.values()))
    routing_size = len(suffix) + max(map(len, candidates.values()))
    assert routing_size > reply_frame + 1
    engine.limit = len(ids) + routing_size
    tiny = required.model_copy(update={"context_mode": "native", "max_tokens": 1})
    assert prepare_reply(engine, tiny)[-1]["mode"] == "native"
    engine.limit -= 1
    try:
        prepare_reply(engine, tiny)
    except ValueError as error:
        assert f"{routing_size} tokens for the separate routing step" in str(error)
    else:
        raise AssertionError("Routing crossing the context boundary must be rejected")
    print("Focus selection, pinning, large agent tool schemas and exact reply and routing boundaries passed.")


if __name__ == "__main__":
    main()
