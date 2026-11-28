"""Condition a single serial Pocket Mai request on a known amount of cached input."""

import json
from pathlib import Path
import time


PLAN = Path("/tmp/light-cache-probe.json")
RECEIPT = Path("/tmp/light-cache-probe-result.json")


def primer(ids, length, shared):
    if length not in (512, 2048, 7680) or len(ids) <= length:
        raise ValueError("Cache probe needs a supported prefix length and a longer request")
    values = list(ids[:length + 1])
    # The final token differs in both arms, even if the cache has sub-block reuse.
    values[-1] = 1 if values[-1] == 0 else 0
    if not shared:
        values[0] = 1 if values[0] == 0 else 0
    return values


def install():
    import chat

    original = chat.reply_events

    def reply(engine, req, request_type, prepared, request_id, started):
        if not PLAN.exists():
            yield from original(engine, req, request_type, prepared, request_id, started)
            return
        plan = json.loads(PLAN.read_text())
        ids = prepared[4]
        if "prompt_sha256" in plan and chat.token_digest(ids) != plan["prompt_sha256"]:
            yield from original(engine, req, request_type, prepared, request_id, started)
            return
        PLAN.unlink()
        if type(plan.get("shared")) is not bool or prepared[1] is not None or req.sampler not in ("native", "in_request"):
            raise ValueError("Prime a serial native or in-request auto-tool request")
        seed = primer(ids, plan["length"], plan["shared"])
        before = time.perf_counter()
        if not engine.target.llm.reset_prefix_cache():
            raise RuntimeError("Idle engine refused to clear prefix cache")
        emitted = sum(len(block) for block in engine.target.stream(seed, count=1, end=None, ignore_eos=True))
        if emitted != 1:
            raise RuntimeError("Prefix priming did not produce exactly one token")
        receipt = dict(plan, completion_id=request_id, prompt_tokens=len(ids), prompt_sha256=chat.token_digest(ids),
                       primer_sha256=chat.token_digest(seed), setup_s=time.perf_counter() - before)
        for item in original(engine, req, request_type, prepared, request_id, started):
            if isinstance(item, dict):
                receipt["cached_tokens"] = item["usage"]["prompt_tokens_details"]["cached_tokens"]
                RECEIPT.write_text(json.dumps(receipt) + "\n")
            yield item

    chat.reply_events = reply
