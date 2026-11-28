"""Direct assistant text and single function dispatch using the native Inkling framing."""

from itertools import product
from contextlib import closing
import asyncio
import json
import logging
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
from vllm.sampling_params import StructuredOutputsParams

logger = logging.getLogger(__name__)
access_logger = logging.getLogger("uvicorn.error")

class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    include_usage: bool = False


class ChatRequest(GenerationOptions):
    messages: list[dict] = Field(min_length=1)
    sources: list[Source] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    context_mode: Literal["auto", "focused", "native"] = "auto"
    focus_tokens: int | None = Field(default=None, ge=128)
    model: Literal["inkling-light"] = "inkling-light"
    max_tokens: int = Field(default=8192, ge=1, validation_alias=AliasChoices("max_tokens", "max_completion_tokens"))
    temperature: Literal[0] = 0
    stream: bool = False
    stream_options: StreamOptions | None = None
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None
    tools: list[dict] = Field(default_factory=list)
    tool_choice: str | dict = "auto"
    parallel_tool_calls: bool = True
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
                message = dict(message, content="".join(part["text"] for part in content))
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
        pending = [schema]
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                for key in ("$ref", "$dynamicRef"):
                    if key in value and not str(value[key]).startswith("#"):
                        raise ValueError("Function schema references must resolve in the request")
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)
        Draft202012Validator.check_schema(schema)
        result[name] = schema
    return result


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
            token = engine.target.llm.generate({"prompt_token_ids": prefix + path}, params,
                                               use_tqdm=False)[0].outputs[0].token_ids[0]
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
    response = engine.target.llm.generate({"prompt_token_ids": ids}, params, use_tqdm=False)[0]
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


def native_reply(engine, req, ids, schemas, sampler_stats):
    tokenizer = engine.target.tokenizer
    request = ChatCompletionRequest(model=req.model, messages=req.messages, tools=req.tools,
                                    tool_choice="auto", parallel_tool_calls=req.parallel_tool_calls)
    parser = InklingParser(tokenizer, request.tools)
    serial = not req.parallel_tool_calls
    closed_serial = False
    if req.stream or req.sampler != "native" or serial:
        output = []
        decoder = DecodeStream(skip_special_tokens=False) if req.stream else None
        if req.sampler != "native":
            from adaptive import copy_blocks
            marker = engine.renderer.encode_special("<|content_text|>")
            blocks = copy_blocks(engine.target, ids, req.max_tokens, None, False, sampler_stats, marker,
                                 anchor=32 if req.sampler == "auto" else 16, max_span=req.copy_max_tokens)
        else:
            blocks = engine.target.stream(ids, req.max_tokens, None, False)
        tool_start = parser.vocab["<|content_invoke_tool_json|>"]
        tool_ends = {parser.vocab["<|end_message|>"], parser.vocab.get("<|content_model_end_sampling|>"),
                     tokenizer.eos_token_id}
        in_tool = False
        with closing(blocks):
            for block in blocks:
                if serial:
                    for i, token in enumerate(block):
                        if token == tool_start:
                            in_tool = True
                        elif in_tool and token in tool_ends:
                            block = block[:i + 1]
                            closed_serial = True
                            break
                output.extend(block)
                if decoder is not None:
                    delta = parser.parse_delta(decoder.step(tokenizer.backend_tokenizer, block) or "", block,
                                               request, ids, finished=False)
                    if delta and delta.content:
                        yield delta.content
                if closed_serial:
                    break
        # The parser flushes unfinished author names as text. At a cutoff the
        # final parse below supplies any remaining visible text to stream_reply.
        if decoder is not None and (closed_serial or engine.target.finish_reason != "length"):
            delta = parser.parse_delta("", [], request, ids, finished=True)
            if delta and delta.content:
                yield delta.content
    else:
        output, _ = engine.target.run(ids, count=req.max_tokens, capture=False)
    parse_ids = output
    starts = []
    if closed_serial or engine.target.finish_reason == "length":
        marker = parser.vocab["<|content_invoke_tool_json|>"]
        starts = [i for i, token in enumerate(output) if token == marker]
        if starts and not capped_tool_blocks(output, starts, tokenizer, parser.vocab):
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
    if engine.target.finish_reason == "length" and len(calls or []) != len(starts):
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
    finish = "tool_calls" if calls else engine.target.finish_reason
    yield message, finish, len(output), parser.count_reasoning_tokens(output)


def reply_events(engine, req, request_type, prepared, request_id, started):
    schemas, headers, routing, candidates, ids, context = prepared
    routing_start = time.perf_counter()
    if headers is not None and req.tools and engine.target.consensus:
        engine.target.consensus.prepare(ids)
    name = choose_path(engine, ids + routing, candidates) if candidates else next(iter(headers or {}), None)
    answer_start = time.perf_counter()
    reasoning_tokens = None
    sampler_stats = {}
    if headers:
        ids.extend(headers[name])
    if headers is None:
        for item in native_reply(engine, req, ids, schemas, sampler_stats):
            if isinstance(item, str):
                yield item
            else:
                message, finish, count, reasoning_tokens = item
        method = "native_tool" if message.get("tool_calls") else "native_text"
        cached = sampler_stats.get("cached", engine.target.cached_tokens)
    elif name is None:
        end = engine.renderer.encode_special("<|end_message|>")
        request = request_type(prompt=ids, max_tokens=req.max_tokens, unchecked=req.unchecked, sampler=req.sampler,
                               copy_max_tokens=req.copy_max_tokens, seed_tokens=req.seed_tokens, conversation=req.conversation,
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
        finish = result["finish_reason"]
        count = result["completion_tokens"]
        cached = result["cached_prompt_tokens"]
    else:
        args, count, method, cached = arguments(engine, ids, schemas[name], req.max_tokens)
        message = {"role": "assistant", "content": None}
        finish = "length"
        if args is not None:
            message["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex, "type": "function",
                                     "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]
            finish = "tool_calls"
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
                       "route_s=%.4f answer_s=%.4f handler_s=%.4f output_tok_per_handler_s=%.2f",
                       request_id, method, len(ids), count, cached, finish, req.max_tokens, reasoning_tokens, answer_start - routing_start,
                       now - answer_start, now - started, count / (now - started))
    if sampler_stats:
        access_logger.info("Light sampler %s %s", request_id, sampler_stats)
    yield {"light_context": context, "light_method": method, "light_sampler": sampler_stats,
           "choices": [{"index": 0, "message": message, "finish_reason": finish}],
           "usage": usage}


def sse(data):
    return "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"


async def stream_reply(engine, events, header, include_usage):
    def chunk(delta, finish=None):
        choice = dict(index=0, delta=delta, finish_reason=finish)
        data = dict(header, object="chat.completion.chunk", choices=[choice])
        if include_usage:
            data["usage"] = None
        return sse(data)

    yield chunk({"role": "assistant", "content": ""})
    sent = 0
    try:
        # Keep the shared draft buffers exclusive across network yields.
        async with engine.lock:
            for result in events:
                if isinstance(result, str):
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
    except (HTTPException, SchemaError, ValueError, TypeError, KeyError) as error:
        detail = error.detail if isinstance(error, HTTPException) else str(error)
        yield sse({"error": {"message": detail, "type": "invalid_request_error"}})
    except Exception:
        logger.exception("Light chat stream failed during inference")
        yield sse({"error": {"message": "Light inference failed", "type": "server_error"}})
    finally:
        events.close()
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
            prepared = prepare_reply(engine, req)
            header = dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=req.model)
            events = reply_events(engine, req, request_type, prepared, header["id"], started)
            if req.stream:
                include_usage = req.stream_options is not None and req.stream_options.include_usage
                return StreamingResponse(stream_reply(engine, events, header, include_usage), media_type="text/event-stream",
                                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
            async with engine.lock:
                return dict(header, object="chat.completion", **next(events))
        except FocusBudgetError as error:
            return JSONResponse(status_code=400, content={"error": {
                "code": "focus_budget_exceeded", "type": "invalid_request_error",
                "param": "focus_tokens", "message": str(error),
                "focus_tokens": error.budget, "required_tokens": error.required,
            }})
        except (SchemaError, ValueError, TypeError, KeyError) as error:
            raise HTTPException(400, str(error)) from error
