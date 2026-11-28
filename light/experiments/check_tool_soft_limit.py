"""Replay actual repair tokens through Light's native parser at tool-budget boundaries."""

import _light_path

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from transformers import AutoTokenizer

from chat import ChatRequest, STREAM_HEARTBEAT, apply_tool_budget, definitions, native_reply, stream_reply, token_digest


def simulate(tokenizer, trace, limit, hard, streamed, one_block, heartbeat=None):
    tool = {"type": "function", "function": {"name": "files_patch", "parameters": {"type": "object"}}}
    req = apply_tool_budget(ChatRequest(messages=[{"role": "user", "content": "Fix the exporter."}],
                                        tools=[tool], sampler="native", parallel_tool_calls=False,
                                        stream=streamed, max_tokens=hard, tool_soft_limit=limit, stream_heartbeat_ms=heartbeat))
    target = SimpleNamespace(tokenizer=tokenizer, finish_reason=None)
    ids = trace["output"]

    def replay(prompt, count, end, ignore_eos):
        assert count == hard
        start = 0
        for stop in ([len(ids)] if one_block else trace["block_ends"]):
            stop = min(stop, count)
            target.finish_reason = "length" if stop == count else "stop" if stop == len(ids) else None
            yield ids[start:stop]
            if stop == count:
                return
            start = stop

    target.stream = replay
    chunks = []
    for item in native_reply(SimpleNamespace(target=target), req, [], definitions(req.tools), {}):
        if isinstance(item, str) or item is STREAM_HEARTBEAT:
            chunks.append(item)
        else:
            message, finish, output, reasoning = item
    if streamed:
        async def events():
            for chunk in chunks:
                yield chunk
            yield {"choices": [{"message": message, "finish_reason": finish}]}

        async def collect():
            packets = []
            async for event in stream_reply(events(), {}, False):
                if event.startswith(":"):
                    assert heartbeat and event == ": keep-alive\n\n"
                    continue
                payload = event.removeprefix("data: ").strip()
                if payload != "[DONE]":
                    packets.append(json.loads(payload)["choices"][0])
            return packets

        packets = asyncio.run(collect())
        assert packets[-1]["finish_reason"] == finish
        assert "".join(p["delta"].get("content", "") for p in packets) == (message.get("content") or "")
        calls = [c["function"] for p in packets for c in p["delta"].get("tool_calls", [])]
        assert calls == [c["function"] for c in message.get("tool_calls", [])]
    row = dict(tokens=len(output), digest=token_digest(output), reasoning=reasoning, finish=finish,
               content=message.get("content"), tools=[c["function"] for c in message.get("tool_calls", [])])
    if heartbeat:
        row["heartbeats"] = sum(item is STREAM_HEARTBEAT for item in chunks)
    return row


def check(snapshot, results):
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    def trace(name):
        record = json.loads((results / f"repair-history-{name}.json").read_text())
        saved = record["trace"]
        assert record["condition_met"] and token_digest(saved["output"]) == saved["output_sha256"]
        return saved
    extended, reasoning = trace("4096-budget4096-shared"), trace("1024-shared")
    short_tool = trace("4096-repeat-cold")
    text_ids = tok.encode("<|message_model|><|content_text|>Done.<|end_message|>", add_special_tokens=False)
    text = dict(output=text_ids + [tok.eos_token_id], block_ends=[len(text_ids), len(text_ids) + 1])
    cases = [
        ("before_tool_marker", extended, 2007, 4096, 2007, "length"),
        ("on_tool_marker", extended, 2008, 4096, 2785, "tool_calls"),
        ("inside_tool", extended, 2048, 4096, 2785, "tool_calls"),
        ("unfinished_json", extended, 2020, 2048, 2048, "length"),
        ("json_without_end_marker", extended, 2048, 2784, 2784, "length"),
        ("tool_closes_at_soft_limit", extended, 2785, 4096, 2785, "tool_calls"),
        ("early_tool", short_tool, 2048, 4096, 1089, "tool_calls"),
        ("reasoning", reasoning, 2000, 4096, 2000, "length"),
        ("natural_stop_at_soft_limit", text, len(text["output"]), 40, len(text["output"]), "stop"),
    ]
    records = []
    for name, saved, soft, hard, expected, finish in cases:
        observations = [simulate(tok, saved, soft, hard, stream, whole)
                        for stream in (False, True) for whole in (False, True)]
        first = observations[0]
        assert all(row == first for row in observations), name
        assert (first["tokens"], first["finish"]) == (expected, finish), (name, first)
        assert first["digest"] == token_digest(saved["output"][:expected])
        assert [t["name"] for t in first["tools"]] == (["files_patch"] if finish == "tool_calls" else [])
        records.append(dict(case=name, soft=soft, hard=hard, tokens=expected, finish=finish,
                            tools=[t["name"] for t in first["tools"]], reasoning=first["reasoning"],
                            output_sha256=first["digest"]))
    base = ChatRequest(messages=[{"role": "user", "content": "OK"}], max_tokens=4096)
    assert apply_tool_budget(base) is base
    assert apply_tool_budget(base.model_copy(update={"tool_soft_limit": 2048})).max_tokens == 2048
    serial = base.model_copy(update=dict(tools=[{"type": "function", "function": {"name": "lookup"}}],
                                         parallel_tool_calls=False, tool_soft_limit=2048))
    assert apply_tool_budget(serial).max_tokens == 4096
    assert apply_tool_budget(serial.model_copy(update={"tool_choice": "none"})).max_tokens == 2048
    for changes in ({"tool_soft_limit": 4097}, {"parallel_tool_calls": True}, {"tool_choice": "required"},
                    {"sampler": "in_request"}):
        try:
            apply_tool_budget(serial.model_copy(update=changes))
        except ValueError:
            continue
        raise AssertionError(f"Accepted incompatible soft-limit settings: {changes}")
    return dict(revision=snapshot.name, layouts=["recorded blocks", "one block"], streaming=[False, True], cases=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    p.add_argument("--snapshot", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(check(args.snapshot, args.results), indent=2) + "\n")
