#!/usr/bin/env python3
"""Integration checks that exercise token limits, target refreshes, isolation and cache replay."""

import argparse
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from benchmark import post


def check_chat_stream(base):
    endpoint = base + "/v1/chat/completions"

    def stream(payload, usage=False):
        body = dict(payload, stream=True, reasoning_effort="low")
        if usage:
            body["stream_options"] = {"include_usage": True}
        req = urllib.request.Request(endpoint, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as response:
            assert response.headers.get_content_type() == "text/event-stream"
            lines = [line[6:].strip() for line in response if line.startswith(b"data: ")]
        assert lines.pop() == b"[DONE]"
        events = [json.loads(line) for line in lines]
        assert all(e["object"] == "chat.completion.chunk" and e["model"] == "inkling-light"
                   and (e["id"], e["created"]) == (events[0]["id"], events[0]["created"]) for e in events)
        totals = None
        if usage:
            last = events.pop()
            totals = last["usage"]
            assert not last["choices"] and totals["total_tokens"] == totals["prompt_tokens"] + totals["completion_tokens"]
        assert all(e.get("usage") is None and len(e["choices"]) == 1 for e in events)
        choices = [e["choices"][0] for e in events]
        assert choices[0]["delta"]["role"] == "assistant" and all(c["index"] == 0 for c in choices)
        assert all(c["finish_reason"] is None for c in choices[:-1])
        return [c["delta"] for c in choices], choices[-1]["finish_reason"], totals

    payload = dict(messages=[dict(role="user", content=[{"type": "text", "text": "What is 2+2? Answer with the digit."}])], max_tokens=24)
    plain = post(endpoint, dict(payload, reasoning_effort="low"))
    deltas, finish, totals = stream(payload, usage=True)
    assert "".join(d.get("content", "") for d in deltas) == plain["choices"][0]["message"]["content"]
    assert finish == plain["choices"][0]["finish_reason"]
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        assert totals[key] == plain["usage"][key]
    assert 0 <= totals["prompt_tokens_details"]["cached_tokens"] <= totals["prompt_tokens"]
    live = dict(messages=[dict(role="user", content="Count from one to thirty in words.")], check_tokens=0, max_tokens=16)
    deltas, finish, _ = stream(live)
    parts = [d["content"] for d in deltas if d.get("content")]
    plain = post(endpoint, dict(live, reasoning_effort="low"))
    assert len(parts) > 1 and "".join(parts) == plain["choices"][0]["message"]["content"]
    assert finish == plain["choices"][0]["finish_reason"]
    tool = {"type": "function", "function": {"name": "unit_lookup", "parameters": {
        "type": "object", "properties": {"unit": {"const": "grams"}}, "required": ["unit"], "additionalProperties": False}}}
    deltas, finish, usage = stream(dict(messages=[dict(role="user", content="Look up grams.")],
                                        tools=[tool], tool_choice="required"), usage=True)
    calls = [call for d in deltas for call in d.get("tool_calls", [])]
    assert finish == "tool_calls" and usage["completion_tokens"] > 0 and len(calls) == 1
    call, = calls
    assert call["index"] == 0 and call["id"] and call["type"] == "function"
    assert call["function"]["name"] == "unit_lookup" and json.loads(call["function"]["arguments"]) == {"unit": "grams"}
    native = dict(messages=[dict(role="user", content="Call unit_lookup with grams now.")],
                  tools=[tool], max_tokens=128)
    deltas, finish, totals = stream(native, usage=True)
    calls = [call for d in deltas for call in d.get("tool_calls", [])]
    assert finish == "tool_calls" and len(calls) == 1
    assert calls[0]["function"]["name"] == "unit_lookup"
    assert json.loads(calls[0]["function"]["arguments"]) == {"unit": "grams"}
    assert 0 <= totals["completion_tokens_details"]["reasoning_tokens"] <= totals["completion_tokens"]
    prepared_text = dict(messages=[dict(role="user", content="Count from one to thirty in English words.")],
                         max_tokens=64)
    deltas, _, _ = stream(prepared_text)
    parts = [d["content"] for d in deltas if d.get("content")]
    assert len(parts) > 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--light", default="http://127.0.0.1:8001")
    a = parser.parse_args()
    url = a.light + "/generate"
    test = dict(prompt="List the first eight prime numbers.", max_tokens=25, check_tokens=0, ignore_eos=True)

    def forget(name):
        req = urllib.request.Request(a.light + "/conversations/" + name, method="DELETE")
        with urllib.request.urlopen(req) as response:
            return json.load(response)["removed"]

    def rejects(endpoint, req, status):
        try:
            post(a.light + endpoint, req)
        except urllib.error.HTTPError as error:
            assert error.code == status, error.read()
            return
        raise AssertionError(f"Expected HTTP {status}")

    names = ["check-light-a", "check-light-b"]
    for name in names:
        forget(name)
    try:
        with ThreadPoolExecutor(2) as pool:
            first = list(pool.map(lambda name: post(url, dict(test, conversation=name)), names))
        assert all(not r["history_rows"] and not r["adapter_cache_hits"] for r in first)
        assert first[0]["token_ids"] == first[1]["token_ids"]
        replay = post(url, dict(test, conversation=names[0]))
        assert replay["adapter_cache_hits"] == 1 and replay["token_ids"] == first[0]["token_ids"]
        learned = post(url, dict(test, prompt="Now write their squares.", conversation=names[0]))
        assert learned["history_rows"] > 0 and not learned["adapter_cache_hits"]
        assert forget(names[0])
        fresh = post(url, dict(test, conversation=names[0]))
        assert not fresh["history_rows"] and fresh["token_ids"] == first[0]["token_ids"]
        for cap in (1, 7, 8, 9, 17):
            r = post(url, dict(test, unchecked=7, max_tokens=cap))
            assert len(r["token_ids"]) == cap and r["target_passes"] == (cap + 7) // 8
        long = post(url, dict(test, prompt=[15, 20, 17] * 181, max_tokens=9, repair_passes=1))
        assert long["completion_tokens"] == 9 and long["prompt_tokens"] == 543
        guarded = post(url, dict(test, max_tokens=20, check_tokens=20))
        strict = post(url, dict(test, max_tokens=20, unchecked=0))
        assert guarded["checked_prefix"] is not None and guarded["token_ids"] == strict["token_ids"]
        checked = post(url, dict(test, max_tokens=20, check_tokens=None))
        assert checked["token_ids"] == strict["token_ids"] and checked["draft_tokens"] == 0
        abbreviated = post(a.light + "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Count to twenty."}], "max_completion_tokens": 1})
        assert abbreviated["usage"]["completion_tokens"] == 1
        rejects("/generate", dict(prompt=[], max_tokens=1), 400)
        rejects("/generate", dict(prompt=[200058], max_tokens=1), 400)
        with urllib.request.urlopen(a.light + "/health") as response:
            limit = json.load(response)["context"]
        rejects("/generate", dict(prompt=[1], max_tokens=limit), 400)
        rejects("/v1/chat/completions", dict(messages=[dict(role="user", content="hi")], tool_choice="required"), 400)
        check_chat_stream(a.light)
        print("Concurrent isolation, adapter replay/refit/reset, seven-token boundaries, chunked prefill, "
              "greedy fallback, invalid requests and agent chat streaming passed.")
    finally:
        for name in names:
            forget(name)


if __name__ == "__main__":
    main()
