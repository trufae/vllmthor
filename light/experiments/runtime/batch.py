"""Drive vLLM once per scheduling step and deliver each output to its request."""

import asyncio
from collections import Counter, deque
from contextlib import closing
from queue import SimpleQueue
from threading import Event
from time import perf_counter
from uuid import uuid4


class BatchScheduler:
    def __init__(self, engine, wait_ms=0):
        self.engine = engine
        self.wait_s = wait_ms / 1000
        self.active = {}
        self.step_widths = Counter()
        self.first_output = deque(maxlen=2048)
        self.first_output_count = 0
        self.peak_admitted = self.aborted = 0
        self.scheduled = False
        self.error = None

    def add(self, key, session, queue, prompt, params, timing=None, started=None):
        if session.closed.is_set() or self.error:
            queue.put(self.error or RuntimeError("Request closed"))
            return
        try:
            self.engine.add_request(key, prompt, params)
        except Exception as error:
            queue.put(error)
            return
        if timing is not None:
            timing["stream_add_s"] = perf_counter() - started
        self.active[key] = (session, queue, perf_counter())
        self.peak_admitted = max(self.peak_admitted, len(self.active))
        if not self.scheduled:
            self.scheduled = True
            session.loop.call_later(self.wait_s, self.step)

    def abort(self, key):
        if key in self.active:
            self.engine.abort_request([key])
            _, queue, _ = self.active.pop(key)
            queue.put(RuntimeError("Request closed"))
            self.aborted += 1

    def close(self, session):
        session.closed.set()
        for key, (owner, _, _) in list(self.active.items()):
            if owner is session:
                self.abort(key)

    def step(self):
        self.scheduled = False
        if not self.active:
            return
        try:
            outputs = self.engine.step()
            self.step_widths[len({out.request_id for out in outputs})] += 1
            for out in outputs:
                owner, queue, added = self.active[out.request_id]
                if added is not None and out.outputs and out.outputs[0].token_ids:
                    self.first_output_count += 1
                    self.first_output.append((self.first_output_count, round(perf_counter() - added, 6)))
                    self.active[out.request_id] = (owner, queue, None)
                queue.put(out)
                if out.finished:
                    del self.active[out.request_id]
        except Exception as error:
            self.error = error
            for _, queue, _ in self.active.values():
                queue.put(error)
            self.active.clear()
            return
        if self.active:
            self.scheduled = True
            asyncio.get_running_loop().call_soon(self.step)


class RequestTarget:
    """Per-HTTP-request finish reason, cache counters, cancellation and output queues."""

    def __init__(self, target, scheduler):
        self.tokenizer = target.tokenizer
        self.trace_chat_ids = getattr(target, "trace_chat_ids", False)
        self.trace_prompt_digests = getattr(target, "trace_prompt_digests", ())
        self.consensus = self.request_source = None
        self.finish_reason = None
        self.cached_tokens = 0
        self.scheduler = scheduler
        self.loop = asyncio.get_running_loop()
        self.closed = Event()

    def responses(self, prompt, params, timing=None, started=None):
        key = uuid4().hex
        results = SimpleQueue()
        self.loop.call_soon_threadsafe(self.scheduler.add, key, self, results, prompt, params, timing, started)
        try:
            while True:
                out = results.get()
                if isinstance(out, Exception):
                    raise out
                if self.closed.is_set():
                    raise RuntimeError("Request closed")
                yield out
                if out.finished:
                    return
        finally:
            self.loop.call_soon_threadsafe(self.scheduler.abort, key)

    def generate_one(self, prompt, params):
        # Routing and source scoring need only the final cumulative result.
        from vllm.sampling_params import RequestOutputKind
        params.output_kind = RequestOutputKind.FINAL_ONLY
        with closing(self.responses(prompt, params)) as responses:
            return next(responses)

    def stream(self, ids, count, end, ignore_eos, structured=None, timing=None):
        from target import native_params
        self.finish_reason, self.cached_tokens = None, 0
        started = perf_counter() if timing is not None else None
        params = native_params(count, end, ignore_eos, structured)
        with closing(self.responses({"prompt_token_ids": ids}, params, timing, started)) as outputs:
            for result in outputs:
                item = result.outputs[0]
                if result.num_cached_tokens is not None:
                    self.cached_tokens = result.num_cached_tokens
                if result.finished:
                    self.finish_reason = item.finish_reason
                if item.token_ids:
                    if timing is not None:
                        timing["stream_first_ids_s"] = perf_counter() - started
                        timing["stream_first_ids_count"] = len(item.token_ids)
                        timing = None
                    yield list(item.token_ids)

    def run(self, ids, count=1, capture=False, end=None, ignore_eos=False, landmarks=None):
        if capture or landmarks:
            raise ValueError("Batched requests require verified decoding")
        return [token for block in self.stream(ids, count, end, ignore_eos) for token in block], None

    def score_tokens(self, prefix, proposal):
        from target import Target
        return Target.score_tokens(self, prefix, proposal)


async def request_events(engine, iterator):
    # The normal Light reply parser consumes blocking token iterators. The engine
    # stays on its original event-loop thread while each parser waits independently.
    end = object()
    worker = None
    try:
        while True:
            worker = asyncio.create_task(asyncio.to_thread(next, iterator, end))
            item = await asyncio.shield(worker)
            if item is end:
                break
            yield item
    finally:
        engine.batch.close(engine.target)
        if worker is not None:
            await asyncio.gather(worker, return_exceptions=True)
        iterator.close()
