"""Direct assistant text and single function dispatch using the native Inkling framing."""

from itertools import product
from array import array
from contextlib import aclosing, closing
import hashlib
import asyncio
import json
import logging
import sys
import re
import time
import uuid
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from jsonschema import Draft202012Validator, SchemaError
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator
from tokenizers.decoders import DecodeStream
from vllm import SamplingParams
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.inkling import InklingParser
from context import FocusBudgetError, Source, prepare
from generation import GenerationOptions
from reply_grammar import check_schema, native_grammar, required_first, without_root_title
from vllm.sampling_params import StructuredOutputsParams

logger = logging.getLogger(__name__)
access_logger = logging.getLogger("uvicorn.error")
STREAM_HEARTBEAT = object()

class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    include_usage: bool = False


class ChatRequest(GenerationOptions):
    messages: list[dict] = Field(min_length=1)
    sources: list[Source] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    context_mode: Literal["auto", "focused", "native", "symbols"] = "auto"
    focus_tokens: int | None = Field(default=None, ge=128)
    prefer_function_results: bool = False
    model: Literal["inkling-light"] = "inkling-light"
    max_tokens: int = Field(default=8192, ge=1, validation_alias=AliasChoices("max_tokens", "max_completion_tokens"))
    tool_soft_limit: int | None = Field(default=None, ge=1)
    temperature: Literal[0] = 0
    stream: bool = False
    stream_heartbeat_ms: int | None = Field(default=None, ge=50, le=60000)
    stream_trial: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    stream_options: StreamOptions | None = None
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None
    tools: list[dict] = Field(default_factory=list)
    tool_choice: str | dict = "auto"
    parallel_tool_calls: bool = True
    constrain_auto_tools: bool = False
    proposal_trace_group: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    answer_schema: dict | None = None
    answer_required_order: bool = False
    ignore_grammar_title: bool = True
    trace_grammar_timing: bool = False
    retain_landmarks: bool = True
    conversation: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("messages")
    @classmethod
    def text_parts(cls, messages):
        normalized = []
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                if not all(isinstance(part, dict) and part.get("type") == "text"
                           and isinstance(part.get("text"), str) for part in content):
                    raise ValueError("Light supports text content parts")
                texts = [part["text"] for part in content]
                # Pocket Mai supplies EOF as a separate tool-result part after the file.
                # Preserve that boundary when flattening its two text parts for Inkling.
                separator = ""
                if (message.get("role") == "tool" and len(texts) == 2
                        and texts[0].startswith('<file name="') and texts[0].endswith("\n</file>")
                        and texts[1] == "[Complete file. End of file reached.]"):
                    separator = "\n"
                message = dict(message, content=separator.join(texts))
            normalized.append(message)
        return normalized


def definitions(tools):
    result = {}
    for tool in tools:
        f = tool.get("function")
        if tool.get("type") != "function" or not isinstance(f, dict):
            raise ValueError("Expected a function definition")
        name = f.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) or name in result:
            raise ValueError("Function names must be unique identifiers of 1 to 64 characters")
        schema = f.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise ValueError("Function parameters must have an object schema")
        check_schema(schema)
        result[name] = schema
    return result


def apply_tool_budget(req):
    if req.tool_soft_limit is None:
        return req
    if req.tool_soft_limit > req.max_tokens:
        raise ValueError("tool_soft_limit exceeds the requested maximum")
    if req.tool_choice == "none" or (not req.tools and req.tool_choice == "auto"):
        return req.model_copy(update={"max_tokens": req.tool_soft_limit})
    if req.sampler != "native" or req.parallel_tool_calls or req.tool_choice != "auto":
        raise ValueError("tool_soft_limit requires native automatic serial tools")
    return req


def allowed_names(choice, functions):
    if choice == "none" or (choice == "auto" and not functions):
        return [None]
    if isinstance(choice, dict):
        f = choice.get("function")
        if choice.get("type") == "function" and isinstance(f, dict) and f.get("name") in functions:
            return [f["name"]]
        raise ValueError("Named tool_choice must reference a declared function")
    if choice not in ("auto", "required") or not functions:
        raise ValueError("Expected auto, none, required or a declared function")
    return list(functions) + ([None] if choice == "auto" else [])


def reply_header(render, name):
    header = [render.encode_special("<|message_model|>")]
    if name is None:
        return header + [render.encode_special("<|content_text|>")]
    envelope = '{"name":' + json.dumps(name) + ',"args":'
    header.extend(render.encode_text(name))
    header.append(render.encode_special("<|content_invoke_tool_json|>"))
    header.extend(render.encode_text(envelope))
    return header


def routing_options(render, names):
    """Return the separate selection prompt suffix and possible token sequences."""
    if len(names) == 1:
        return [], {}
    # A direct routing question lets the target decide without its usual thinking block.
    instruction = ("Select the function needed for the user's current request. Return its name as a JSON "
                   "string. Return null if you can reply directly or the tool has already returned its result."
                   if None in names else "Select the most appropriate declared function. Return its name as a JSON string.")
    text = render.encode_special("<|content_text|>")
    routing = [render.encode_special("<|message_user|>"), text] + render.encode_text(instruction) + [
        render.encode_special("<|end_message|>"), render.encode_special("<|message_model|>"), text]
    candidates = {name: render.encode_text(json.dumps(name)) for name in names}
    return routing, candidates


def choose_path(engine, prefix, candidates):
    """Generate only discriminating tokens of a finite, prefix-free choice set."""
    if len(prefix) + max(map(len, candidates.values())) > engine.limit:
        raise ValueError("Constrained selection exceeds the context")
    path = []
    while len(candidates) > 1:
        allowed = sorted({seq[len(path)] for seq in candidates.values()})
        if len(allowed) == 1:
            token = allowed[0]
        else:
            params = SamplingParams(temperature=0, max_tokens=1, allowed_token_ids=allowed, detokenize=False)
            token = engine.target.generate_one({"prompt_token_ids": prefix + path}, params).outputs[0].token_ids[0]
        candidates = {name: seq for name, seq in candidates.items() if seq[len(path)] == token}
        path.append(token)
    return next(iter(candidates))


def finite_arguments(schema):
    """Enumerate small closed objects, declining an unbounded or optional field."""
    props = schema.get("properties", {})
    if schema.get("additionalProperties") is not False or set(props) != set(schema.get("required", [])):
        return None
    values = []
    size = 1
    for field in props.values():
        if not isinstance(field, dict):
            return None
        if "const" in field:
            choices = [field["const"]]
        elif "enum" in field:
            choices = field["enum"]
        elif field.get("type") == "boolean":
            choices = [True, False]
        else:
            return None
        size *= len(choices)
        if size > 64:
            return None
        values.append(choices)
    validator = Draft202012Validator(schema)
    objects = (dict(zip(props, row)) for row in product(*values))
    return [json.dumps(obj, separators=(",", ":"), ensure_ascii=False) for obj in objects if validator.is_valid(obj)]


def arguments(engine, ids, schema, budget):
    choices = finite_arguments(schema)
    if choices is not None:
        candidates = {s: engine.renderer.encode_text(s) for s in choices}
        if not candidates:
            raise ValueError("Function schema has no valid parameter combinations")
        selected = choose_path(engine, ids, candidates)
        count = len(candidates[selected])
        if count > budget:
            return None, 0, "finite", None
        return json.loads(selected), count, "finite", None
    params = SamplingParams(temperature=0, max_tokens=budget, structured_outputs=StructuredOutputsParams(json=schema))
    response = engine.target.generate_one({"prompt_token_ids": ids}, params)
    result = response.outputs[0]
    try:
        args = json.loads(result.text)
    except ValueError:
        args = None
    if not isinstance(args, dict) or not Draft202012Validator(schema).is_valid(args):
        if result.finish_reason == "length":
            return None, len(result.token_ids), "grammar", response.num_cached_tokens
        raise HTTPException(422, "Inkling did not finish a valid argument object within the generation budget")
    return args, len(result.token_ids), "grammar", response.num_cached_tokens



def prepare_reply(engine, req):
    if req.sampler == "fitted" and not getattr(engine.target, "fitted_span", None):
        raise ValueError("The fitted sampler requires --fitted-span")
    if req.proposal_trace_group:
        head = getattr(engine.target, "proposal_head", None)
        if (not head or not head.collector or req.sampler != "native" or req.tool_choice not in ("auto", "none")
                or req.conversation is not None or req.repair_passes or (req.unchecked and req.check_tokens is not None)):
            raise ValueError("Chat candidate tracing requires --proposal-head collect and a single checked native reply")
    if req.sampler == "in_request" and not getattr(engine.target, "request_source", None):
        raise ValueError("The in_request sampler requires --source-verify-width")
    if req.answer_schema is not None:
        check_schema(req.answer_schema)
    schemas = definitions(req.tools)
    names = allowed_names(req.tool_choice, schemas)
    for m in req.messages:
        if m.get("role") not in ("user", "system", "developer", "assistant", "tool"):
            raise ValueError("Unknown message role")
        if m.get("content") is not None and not isinstance(m["content"], str):
            raise ValueError("Light supports text content")
    if req.tools and req.tool_choice == "auto":
        ids, context = prepare(req, engine, header_tokens=0, parallel_tool_calls=req.parallel_tool_calls)
        return schemas, None, [], {}, ids, context
    headers = {name: reply_header(engine.renderer, name) for name in names}
    routing, candidates = routing_options(engine.renderer, names)
    routing_tokens = len(routing) + max(map(len, candidates.values()), default=0)
    ids, context = prepare(req, engine, header_tokens=max(map(len, headers.values())), routing_tokens=routing_tokens)
    return schemas, headers, routing, candidates, ids, context


def capped_tool_blocks(output, starts, tokenizer, vocab):
    """A permissive parser can close partial JSON. Check the original model tokens at a cutoff."""
    ends = {vocab["<|end_message|>"], vocab.get("<|content_model_end_sampling|>"), tokenizer.eos_token_id}
    for i, start in enumerate(starts):
        last = i + 1 == len(starts)
        boundary = len(output) if last else starts[i + 1]
        end = next((j for j in range(start + 1, boundary) if output[j] in ends), boundary)
        if not last and end == boundary:
            return False
        if last and any(token not in ends for token in output[end:]):
            return False
        try:
            wrapper = json.loads(tokenizer.decode(output[start + 1:end], skip_special_tokens=False))
        except ValueError:
            return False
        if not isinstance(wrapper, dict) or not isinstance(wrapper.get("name"), str) or not isinstance(wrapper.get("args"), dict):
            return False
    return True


def trim_unfinished_header(tokens, tokenizer, vocab):
    """A model role followed only by its optional author name has no message body."""
    role = vocab["<|message_model|>"]
    framing = {token for name, token in tokenizer.get_added_vocab().items() if name.startswith("<|")}
    for i in range(len(tokens) - 1, -1, -1):
        if tokens[i] == role:
            return tokens[:i]
        if tokens[i] in framing:
            break
    return tokens


def native_reply(engine, req, ids, schemas, sampler_stats, block_ends=None):
    tokenizer = engine.target.tokenizer
    request = ChatCompletionRequest(model=req.model, messages=req.messages, tools=req.tools,
                                    tool_choice="auto", parallel_tool_calls=req.parallel_tool_calls)
    parser = InklingParser(tokenizer, request.tools)
    serial = not req.parallel_tool_calls
    closed_serial = False
    soft_stopped = False
    timing = {"timing": sampler_stats} if req.trace_grammar_timing else {}
    if req.stream or req.sampler != "native" or serial or req.constrain_auto_tools or req.answer_schema is not None:
        output = []
        decoder = DecodeStream(skip_special_tokens=False) if req.stream else None
        if req.answer_schema is not None or (req.constrain_auto_tools and schemas):
            schema = without_root_title(req.answer_schema) if req.ignore_grammar_title else req.answer_schema
            grammar = native_grammar(engine.renderer, schemas if req.constrain_auto_tools else {}, schema,
                                     req.answer_required_order)
            if req.trace_grammar_timing:
                sampler_stats["stream_constraint_sha256"] = hashlib.sha256(grammar.encode()).hexdigest()
            blocks = engine.target.stream(ids, req.max_tokens, None, False,
                                          structured=StructuredOutputsParams(structural_tag=grammar), **timing)
            sampler_stats["grammar"] = "native_tags"
            if req.answer_required_order and req.answer_schema is not None:
                sampler_stats["answer_required_order"] = True
        elif req.sampler in ("auto", "adaptive"):
            from adaptive import copy_blocks
            marker = engine.renderer.encode_special("<|content_text|>")
            blocks = copy_blocks(engine.target, ids, req.max_tokens, None, False, sampler_stats, marker,
                                 anchor=32 if req.sampler == "auto" else 16, max_span=req.copy_max_tokens,
                                 policy=req.copy_policy)
        elif req.sampler == "fitted":
            from adaptive import checked_fitted_blocks
            blocks = checked_fitted_blocks(engine, ids, req.max_tokens, None, False, sampler_stats)
        elif req.sampler == "in_request":
            from experiments.runtime.request_source import verified_stream
            tool_marker = parser.vocab["<|content_invoke_tool_json|>"] if serial else None
            read_seed = None
            if serial and engine.target.request_source.tool_reads:
                from functools import partial
                from experiments.runtime.tool_read_source import encoded_ranges
                read_seed = partial(encoded_ranges, req.messages, engine.renderer.encode_text, tool_marker,
                                    include_files=engine.target.request_source.tool_files)
            blocks = verified_stream(engine.target, ids, req.max_tokens, None, False, sampler_stats,
                                     engine.renderer.encode_special("<|content_text|>"), tool_marker, read_seed)
        else:
            blocks = engine.target.stream(ids, req.max_tokens, None, False, **timing)
        tool_start = parser.vocab["<|content_invoke_tool_json|>"]
        tool_ends = {parser.vocab["<|end_message|>"], parser.vocab.get("<|content_model_end_sampling|>"),
                     tokenizer.eos_token_id}
        in_tool = False
        interval = req.stream_heartbeat_ms / 1000 if req.stream and req.stream_heartbeat_ms else 0
        last_send = time.monotonic() if interval else 0
        with closing(blocks):
            for block in blocks:
                if serial:
                    soft = req.tool_soft_limit
                    if soft is not None and not in_tool and len(output) < soft <= len(output) + len(block):
                        room = soft - len(output)
                        if tool_start not in block[:room] and (room < len(block) or engine.target.finish_reason != "stop"):
                            block = block[:room]
                            soft_stopped = True
                    for i, token in enumerate(block):
                        if token == tool_start:
                            in_tool = True
                        elif in_tool and token in tool_ends:
                            block = block[:i + 1]
                            closed_serial = True
                            break
                output.extend(block)
                if block_ends is not None:
                    block_ends.append(len(output))
                if decoder is not None:
                    delta = parser.parse_delta(decoder.step(tokenizer.backend_tokenizer, block) or "", block,
                                               request, ids, finished=False)
                    if delta and delta.content:
                        yield delta.content
                        if interval:
                            last_send = time.monotonic()
                    elif interval and time.monotonic() - last_send >= interval:
                        sampler_stats["stream_keepalives"] = sampler_stats.get("stream_keepalives", 0) + 1
                        yield STREAM_HEARTBEAT
                        last_send = time.monotonic()
                if closed_serial or soft_stopped:
                    break
        # The parser flushes unfinished author names as text. At a cutoff the
        # final parse below supplies any remaining visible text to stream_reply.
        if decoder is not None and not soft_stopped and (closed_serial or engine.target.finish_reason != "length"):
            delta = parser.parse_delta("", [], request, ids, finished=True)
            if delta and delta.content:
                yield delta.content
    else:
        output, _ = engine.target.run(ids, count=req.max_tokens, capture=False)
    target_finish = "length" if soft_stopped else engine.target.finish_reason
    parse_ids = output
    starts = []
    if closed_serial or target_finish == "length":
        marker = parser.vocab["<|content_invoke_tool_json|>"]
        starts = [i for i, token in enumerate(output) if token == marker]
        if starts and ((req.tool_soft_limit is not None and not closed_serial)
                       or not capped_tool_blocks(output, starts, tokenizer, parser.vocab)):
            if closed_serial:
                raise HTTPException(422, "Inkling produced an invalid tool-call envelope")
            # Suppress the whole batch, including any complete sibling call.
            parse_ids = output[:starts[0]]
        if not closed_serial:
            parse_ids = trim_unfinished_header(parse_ids, tokenizer, parser.vocab)
    _, content, calls = parser.parse(tokenizer.decode(parse_ids, skip_special_tokens=False), request,
                                     enable_auto_tools=True, model_output_token_ids=parse_ids)
    if closed_serial and len(calls or []) != 1:
        raise HTTPException(422, "Inkling produced an invalid tool-call envelope")
    if target_finish == "length" and len(calls or []) != len(starts):
        calls = []
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = []
        for call in calls:
            if call.name not in schemas:
                raise HTTPException(422, "Generated a tool name outside the declared tools")
            try:
                args = json.loads(call.arguments)
            except ValueError:
                args = None
            if not isinstance(args, dict) or not Draft202012Validator(schemas[call.name]).is_valid(args):
                raise HTTPException(422, "Generated tool arguments did not satisfy the declared schema")
            message["tool_calls"].append({"id": call.id or "call_" + uuid.uuid4().hex, "type": "function",
                                          "function": {"name": call.name, "arguments": call.arguments}})
    finish = "tool_calls" if calls else target_finish
    yield message, finish, output, parser.count_reasoning_tokens(output)


def token_digest(ids):
    words = array("I", ids)
    if words.itemsize != 4:
        raise RuntimeError("Chat token digests require 32-bit unsigned integers")
    if sys.byteorder != "little":
        words.byteswap()
    return hashlib.sha256(words).hexdigest()


def reply_events(engine, req, request_type, prepared, request_id, started):
    schemas, headers, routing, candidates, ids, context = prepared
    routing_start = time.perf_counter()
    if headers is not None and req.tools and engine.target.consensus:
        engine.target.consensus.prepare(ids)
    name = choose_path(engine, ids + routing, candidates) if candidates else next(iter(headers or {}), None)
    answer_start = time.perf_counter()
    reasoning_tokens = None
    output_ids = None
    sampler_stats = {}
    if headers:
        ids.extend(headers[name])
    traced_prompts = getattr(engine.target, "trace_prompt_digests", ())
    trace_tokens = bool(traced_prompts) and token_digest(ids) in traced_prompts
    block_ends = [] if trace_tokens and headers is None else None
    if headers is None:
        for item in native_reply(engine, req, ids, schemas, sampler_stats, block_ends):
            if isinstance(item, str) or item is STREAM_HEARTBEAT:
                yield item
            else:
                message, finish, output_ids, reasoning_tokens = item
        count = len(output_ids)
        method = "native_tool" if message.get("tool_calls") else "native_text"
        cached = sampler_stats.get("cached", engine.target.cached_tokens)
    elif name is None and req.answer_schema is not None:
        end = engine.renderer.encode_special("<|end_message|>")
        schema = without_root_title(req.answer_schema) if req.ignore_grammar_title else req.answer_schema
        if req.answer_required_order:
            schema = required_first(schema)
        if req.trace_grammar_timing:
            payload = json.dumps(schema, separators=(",", ":")).encode()
            sampler_stats["stream_constraint_sha256"] = hashlib.sha256(payload).hexdigest()
        opts = StructuredOutputsParams(json=schema)
        if req.answer_required_order:
            sampler_stats["answer_required_order"] = True
        decoder = DecodeStream(skip_special_tokens=True)
        tokens = []
        timing = {"timing": sampler_stats} if req.trace_grammar_timing else {}
        with closing(engine.target.stream(ids, req.max_tokens, end, False, structured=opts, **timing)) as stream:
            for block in stream:
                tokens.extend(block)
                if req.stream:
                    text = decoder.step(engine.target.tokenizer.backend_tokenizer, block)
                    if text:
                        yield text
        message = {"role": "assistant", "content": engine.target.tokenizer.decode(tokens, skip_special_tokens=True)}
        count, finish, cached = len(tokens), engine.target.finish_reason, engine.target.cached_tokens
        output_ids = tokens
        method = "schema_text"
    elif name is None:
        end = engine.renderer.encode_special("<|end_message|>")
        request = request_type(prompt=ids, max_tokens=req.max_tokens, unchecked=req.unchecked, sampler=req.sampler,
                               copy_max_tokens=req.copy_max_tokens, copy_policy=req.copy_policy,
                               seed_tokens=req.seed_tokens, conversation=req.conversation,
                               retain_landmarks=req.retain_landmarks,
                               check_tokens=req.check_tokens,
                               repair_passes=req.repair_passes, repair_gap=req.repair_gap)
        decoder = DecodeStream(skip_special_tokens=True) if req.stream else None
        for result in engine.generate_events(request, end=end, stream=req.stream):
            if isinstance(result, list):
                text = decoder.step(engine.target.tokenizer.backend_tokenizer, result)
                if text:
                    yield text
            else:
                break
        message = {"role": "assistant", "content": engine.target.tokenizer.decode(result["token_ids"], skip_special_tokens=True)}
        sampler_stats = result.get("adaptive", {})
        method = "text"
        if sampler_stats:
            method = "gated_local_text" if "attempts" in sampler_stats else "source_checked_text"
            if "fitted_span" in sampler_stats:
                method = "fitted_checked_text"
        finish = result["finish_reason"]
        count = result["completion_tokens"]
        output_ids = result["token_ids"]
        cached = result["cached_prompt_tokens"]
    else:
        args, count, method, cached = arguments(engine, ids, schemas[name], req.max_tokens)
        message = {"role": "assistant", "content": None}
        finish = "length"
        if args is not None:
            message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex, "type": "function",
                                     "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]
            finish = "tool_calls"
    if req.proposal_trace_group and (output_ids is None or list(output_ids) != engine.target.proposal_head.committed[:count]):
        raise RuntimeError("Candidate trace differs from the token IDs returned by the model")
    usage = {"prompt_tokens": len(ids), "completion_tokens": count, "total_tokens": len(ids) + count}
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    now = time.perf_counter()
    if engine.target.consensus:
        matches, changes = engine.target.consensus.stats.tolist()
        sampler_stats.update(consensus_matches=matches, consensus_changed=changes)
    access_logger.info("Light %s method=%s prompt_tokens=%d completion_tokens=%d cached_tokens=%s "
                       "finish_reason=%s max_tokens=%d reasoning_tokens=%s "
                       "route_s=%.4f answer_s=%.4f handler_s=%.4f output_tok_per_handler_s=%.2f%s",
                       request_id, method, len(ids), count, cached, finish, req.max_tokens, reasoning_tokens, answer_start - routing_start,
                       now - answer_start, now - started, count / (now - started),
                       f" tool_soft_limit={req.tool_soft_limit}" if req.tool_soft_limit is not None else "")
    if sampler_stats:
        access_logger.info("Light sampler %s %s", request_id, sampler_stats)
    if getattr(engine.target, "trace_chat_ids", False):
        trace_fields = ""
        if (getattr(engine.target, "trace_vocab_coverage", False) and req.sampler == "native"
                and not req.repair_passes and req.conversation is None and output_ids is not None):
            allowed = set(engine.target.vocab.previous)
            if len(allowed) != engine.target.draft_vocab:
                raise RuntimeError("Incomplete fixed draft shortlist during coverage trace")
            trace_fields = f" outside_fixed_vocab={sum(token not in allowed for token in output_ids)}"
        controller = getattr(engine.target, "depth_controller", None)
        if controller and headers is None and req.sampler == "native":
            path = controller.request_path()
            if path:
                trace_fields += f" depth_steps={path['steps']} depth_path_sha256={path['sha256']}"
                vocab = engine.target.tokenizer.get_added_vocab()
                markers = {v: "framing" for k, v in vocab.items() if k.startswith("<|")}
                for tag, phase in (("<|content_invoke_tool_json|>", "tool"), ("<|content_text|>", "text"),
                                   ("<|content_thinking|>", "reasoning")):
                    markers[vocab[tag]] = phase
                channels = controller.channel_counts(output_ids, markers)
                trace_fields += " depth_channels=" + json.dumps(channels, separators=(",", ":"))
        prompt_digest = token_digest(ids)
        access_logger.info("Light token_ids %s prompt_sha256=%s output_sha256=%s%s", request_id,
                           prompt_digest, token_digest(output_ids) if output_ids is not None else "unavailable", trace_fields)
        if trace_tokens and output_ids is not None:
            access_logger.info("Light benchmark_ids %s %s", request_id,
                               json.dumps({"prompt": ids, "output": output_ids, "block_ends": block_ends},
                                          separators=(",", ":")))
    yield {"light_context": context, "light_method": method, "light_sampler": sampler_stats,
           "choices": [{"index": 0, "message": message, "finish_reason": finish}],
           "usage": usage}


def sse(data):
    return "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"


def recorded_reply(engine, req, request_type, prepared, request_id, started):
    events = reply_events(engine, req, request_type, prepared, request_id, started)
    if not req.proposal_trace_group:
        yield from events
        return
    import gzip
    from pathlib import Path
    head = engine.target.proposal_head
    with head.record(), closing(events):
        for result in events:
            if isinstance(result, dict):
                count = result["usage"]["completion_tokens"]
                tokens = head.committed[:count]
                if len(tokens) != count:
                    raise RuntimeError("Candidate trace is shorter than the committed chat output")
                rows = [r for r in head.rows if r["position"] < count]
                for row in rows:
                    pos = row["position"]
                    if pos <= 0 or tokens[pos] != row["gold"] or tokens[pos-1] != row["previous"]:
                        raise RuntimeError("Teacher trace lost its causal prefix")
                dest = Path("/tmp/light-proposal-traces") / req.proposal_trace_group
                dest.mkdir(parents=True, exist_ok=True)
                with gzip.open(dest / (request_id + ".json.gz"), "wt", encoding="utf-8") as file:
                    json.dump(dict(request_id=request_id, prompt_ids=prepared[4], tokens=tokens, rows=rows,
                                   unaligned=head.unaligned, worker_readbacks=head.readback_blocks,
                                   width_only_offers=head.width_only_blocks, first_readback=head.first_readback,
                                   first_mismatch=head.first_mismatch),
                              file, separators=(",", ":"))
            yield result


async def stream_reply(events, header, include_usage, trial=None, prompt_digest=None):
    def chunk(delta, finish=None):
        choice = dict(index=0, delta=delta, finish_reason=finish)
        data = dict(header, object="chat.completion.chunk", choices=[choice])
        if include_usage:
            data["usage"] = None
        return sse(data)

    yield chunk({"role": "assistant", "content": ""})
    if trial:
        access_logger.info("Light stream_open %s trial=%s prompt_sha256=%s", header["id"], trial, prompt_digest)
    completed = False
    sent = 0
    comments = 0
    try:
        async with aclosing(events):
            async for result in events:
                if result is STREAM_HEARTBEAT:
                    comments += 1
                    yield ": keep-alive\n\n"
                    await asyncio.sleep(0)
                elif isinstance(result, str):
                    sent += len(result)
                    yield chunk({"content": result})
                    await asyncio.sleep(0)
                else:
                    break
        choice = result["choices"][0]
        message = choice["message"]
        tail = (message.get("content") or "")[sent:]
        if tail:
            yield chunk({"content": tail})
        if message.get("tool_calls"):
            yield chunk({"tool_calls": [dict(index=i, **call) for i, call in enumerate(message["tool_calls"])]})
        yield chunk({}, choice["finish_reason"])
        if include_usage:
            yield sse(dict(header, object="chat.completion.chunk", choices=[], usage=result["usage"]))
        completed = True
    except (HTTPException, SchemaError, ValueError, TypeError, KeyError) as error:
        detail = error.detail if isinstance(error, HTTPException) else str(error)
        yield sse({"error": {"message": detail, "type": "invalid_request_error"}})
    except Exception:
        logger.exception("Light chat stream failed during inference")
        yield sse({"error": {"message": "Light inference failed", "type": "server_error"}})
    finally:
        if trial:
            access_logger.info("Light stream_close %s trial=%s completed=%s comments=%d", header["id"], trial, completed, comments)
    yield "data: [DONE]\n\n"


def install(app, engine, request_type, chat_type):
    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "inkling-light", "object": "model", "owned_by": "local",
                                            "max_model_len": engine.limit}]}

    @app.post("/v1/chat/completions")
    async def chat(req: chat_type):
        try:
            started = time.perf_counter()
            req = apply_tool_budget(req)
            session = engine.session(req)
            prepared = prepare_reply(session, req)
            header = dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=req.model)
            if req.sources and req.context_mode in ("focused", "symbols"):
                access_logger.info("Light evidence %s %s", header["id"], json.dumps({
                    "source": req.sources[0].name, "selector": req.context_mode,
                    "prepare_s": round(time.perf_counter() - started, 5), **prepared[-1]}))
            events = session.events(recorded_reply(session, req, request_type, prepared, header["id"], started))
            if req.stream:
                include_usage = req.stream_options is not None and req.stream_options.include_usage
                receipt = token_digest(prepared[4]) if req.stream_trial else None
                return StreamingResponse(stream_reply(events, header, include_usage, req.stream_trial, receipt), media_type="text/event-stream",
                                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
            async with aclosing(events):
                return dict(header, object="chat.completion", **await anext(events))
        except FocusBudgetError as error:
            return JSONResponse(status_code=400, content={"error": {
                "code": "focus_budget_exceeded", "type": "invalid_request_error",
                "param": "focus_tokens", "message": str(error),
                "focus_tokens": error.budget, "required_tokens": error.required,
            }})
        except (SchemaError, ValueError, TypeError, KeyError) as error:
            raise HTTPException(400, str(error)) from error
