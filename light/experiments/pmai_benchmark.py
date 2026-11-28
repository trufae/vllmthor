#!/usr/bin/env python3
"""Run the Swift Pocket Mai README task against one already-running chat server."""

import argparse
import ast
from contextlib import nullcontext
import hashlib
import json
import re
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import urlopen

PROMPT = "sumarize the readme"
README = Path(__file__).resolve().parents[2] / "README.md"
READ_TOOLS = ["files_list", "files_grep", "files_read"]
EDIT_PROMPT = ("Read workers.toml. Change the default retry_limit from 4 to 7. Return the entire updated TOML "
               "file in one code block. Preserve every other line and value. Leave the file on disk unchanged.")


def benchmark_health(url, model, timeout):
    base = url.rstrip("/")
    with urlopen(base.removesuffix("/v1") + "/health", timeout=timeout) as response:
        payload = response.read().strip()
    if payload:
        return json.loads(payload)
    # vLLM's healthy response is empty. Record the exact served model for the matched deployment control.
    with urlopen(base + "/models", timeout=timeout) as response:
        models = json.load(response)["data"]
    for item in models:
        if item["id"] == model:
            return dict(served_model=model, model_record=item)
    raise ValueError(f"Healthy endpoint does not serve requested model {model!r}")


def agent_config(url, model, tool_names, max_tokens, *, tool_proxy="off", **fields):
    agent = dict(id="main", provider="local", model=model, instructions="Help with this repository.",
                 toolNames=tool_names, toolGroupNames=[], useToolProxy=tool_proxy != "off", subagentNames=[],
                 stream=True, options=dict(includeStreamUsage=True, reasoningEffort="low",
                                           additional={"max_tokens": max_tokens, "temperature": 0, **fields}))
    if tool_proxy == "exposed":
        agent["proxyExposedTools"] = tool_names
    elif tool_proxy not in ("off", "catalog"):
        raise ValueError(f"Unknown Pocket Mai tool proxy mode: {tool_proxy}")
    return dict(defaultAgent="main", providers=[dict(id="local", kind="openAICompatible", baseURL=url)],
                agents=[agent], toolSources=[dict(id="standard", kind="standard-tools")],
                memory={"enabled": False}, use={"plan": False, "agentsmd": "off"})


def edit_source(sections):
    nodes = [f"[relay.node_{i:02}]\nport = {8103 + i * 7}\nworkers = {i % 5 + 1}" for i in range(sections)]
    return "retry_limit = 4\n\n" + "\n\n".join(nodes) + "\n"


def compare_log(container, stats):
    request_id = stats["completionID"]
    lines = subprocess.check_output(["docker", "logs", "--tail", "300", container],
                                    stderr=subprocess.STDOUT, text=True).splitlines()
    line = next(line for line in reversed(lines) if f"Light {request_id} method=" in line)
    fields = dict(pair.split("=", 1) for pair in line.split(" method=", 1)[1].split()[1:])
    for server_key, swift_key in (("prompt_tokens", "inputTokens"), ("completion_tokens", "outputTokens"),
                                  ("cached_tokens", "cachedTokens")):
        if int(fields[server_key]) != stats[swift_key]:
            raise ValueError(f"{request_id}: {server_key}={fields[server_key]}, Swift reported {stats[swift_key]}")
    sampler = next((line.split(f"Light sampler {request_id} ", 1)[1] for line in reversed(lines)
                    if f"Light sampler {request_id} " in line), None)
    return dict(completion_id=request_id, handler_s=float(fields["handler_s"]),
                handler_tok_per_s=float(fields["output_tok_per_handler_s"]),
                prompt_tokens=int(fields["prompt_tokens"]), completion_tokens=int(fields["completion_tokens"]),
                cached_tokens=int(fields["cached_tokens"]), sampler=ast.literal_eval(sampler) if sampler else {})


def single_fenced_block(reply, languages):
    markers = list(re.finditer(r"(?m)^[ \t]{0,3}`{3,}[^\n]*$", reply))
    if len(markers) != 2:
        return None
    start, end = markers
    opening = re.fullmatch(r"(`{3,})([\w+-]*)", start[0].strip())
    if not opening or opening[2] not in languages or end[0].strip() != opening[1]:
        return None
    return reply[start.end() + 1:end.start()]


def middle_edit_expected(source, index):
    section = f"[relay.node_{index:02}]"
    old = f"{section}\nport = {8103 + index * 7}\nworkers = {index % 5 + 1}"
    if source.count(old) != 1:
        raise ValueError("Expected exactly one editable middle section")
    return source.replace(old, old.rsplit(" ", 1)[0] + " 9", 1)


def benchmark(args, workspace, config, index, source, prompt, expected):
    with tempfile.TemporaryDirectory(prefix="light-pmai-") as directory:
        folder = Path(directory)
        config_file = folder / "config.json"
        config_file.write_text(json.dumps(config))
        state = folder / "chats"
        home = folder / "home"
        command = [args.pmai, "--home", str(home), "--config", str(config_file), "--state", str(state),
                   "-C", str(workspace), "-a", "main", "--max-turns", "6", "--max-tool-calls", "4",
                   "--tool-approval", "yolo", "--no-markdown"]
        if args.single_agent:
            command += ["--tool-agent", "-"]
        started = time.perf_counter()
        try:
            result = subprocess.run(command + [prompt],
                                    capture_output=True, text=True, stdin=subprocess.DEVNULL,
                                    timeout=args.timeout)
        except subprocess.TimeoutExpired:
            result = subprocess.CompletedProcess(command, 124, stdout="", stderr=f"Timed out after {args.timeout}s")
        seconds = time.perf_counter() - started
        answer = result.stdout.strip()
        chats = [json.loads(path.read_text()) for path in state.glob("*.json")]
        messages = [m for chat in chats for m in chat.get("messages", [])]
        read = any("Local LLMs on Jetson AGX Thor" in json.dumps(m["content"])
                   for m in messages if m["role"] == "tool")
        called = [part["toolCall"]["_0"]["name"] for m in messages for part in m.get("content", [])
                  if "toolCall" in part]
        words = answer.lower()
        facts = {"hardware": "thor" in words and "jetson" in words,
                 "serving": "vllm" in words or "llama.cpp" in words,
                 "model_or_launcher": any(term in words for term in ("qwen", "run.sh", "run-", "inkling", "nemotron"))}
        if expected is not None:
            read = any("relay.node_00" in json.dumps(m["content"]) for m in messages if m["role"] == "tool")
            lines = answer.splitlines()
            if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
                lines = lines[1:-1]
            facts = {"exact_edit": "\n".join(lines) == expected.rstrip("\n"),
                     "source_unchanged": (workspace / "workers.toml").read_bytes() == source}
        ledger = home / "stats.json"
        records = json.loads(ledger.read_text()) if ledger.exists() else []
        stats = next((s for s in records if s.get("modelID") == args.model), {})
        output = stats.get("outputTokens", 0)
        return dict(run=index, wall_s=round(seconds, 4), calls=called, saw_source=read,
                    **({"saw_readme": read} if args.task == "readme" else {}), facts=facts,
                    passed=result.returncode == 0 and read and all(facts.values()), answer=answer,
                    returncode=result.returncode, error=result.stderr[-500:] if result.returncode else "",
                    model_requests=stats.get("callCount"), input_tokens=stats.get("inputTokens"),
                    completion_tokens=output, all_output_tok_per_wall_s=round(output / seconds, 2),
                    last_request=stats.get("lastRequest"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pmai", default="pmai")
    parser.add_argument("--url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default="inkling-light")
    parser.add_argument("--workspace", type=Path, help="Existing fixture directory containing this repository's README")
    parser.add_argument("--task", choices=("readme", "edit-config", "edit-middle"), default="readme")
    parser.add_argument("--edit-sections", type=int, default=23, help="Number of relay sections in the TOML fixture")
    parser.add_argument("--single-read", action="store_true", help="In an edit prompt, explicitly request a 32 KiB file read")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Output budget per model turn")
    parser.add_argument("--single-agent", action="store_true", help="Inherit the main agent for tool decisions")
    parallel = parser.add_mutually_exclusive_group()
    parallel.add_argument("--serial-tools", action="store_true", help="Ask both servers for at most one tool call per turn")
    parallel.add_argument("--parallel-tools", action="store_true", help="Explicitly allow multiple tool calls per turn")
    parser.add_argument("--sampler", choices=("native", "adaptive", "auto", "in_request"), help="Explicit Light sampler for a comparison")
    parser.add_argument("--copy-max-tokens", type=int, help="Override Light's verified source proposal length")
    parser.add_argument("--copy-policy", choices=("last", "suffix", "cost"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--log-container", help="Verify the last Swift request against this Light container's log")
    args = parser.parse_args()
    if min(args.repeats, args.timeout, args.edit_sections, args.max_tokens) < 1:
        parser.error("repeats, timeout, edit sections and output budget must be positive")
    # The fixture exposes only read operations. Both engines get exactly the same agent,
    # tool schemas, output limit and message. The model chooses whether and what to call.
    fields = {}
    if args.serial_tools:
        fields["parallel_tool_calls"] = False
    if args.parallel_tools:
        fields["parallel_tool_calls"] = True
    if args.sampler:
        fields["sampler"] = args.sampler
    if args.copy_max_tokens is not None:
        fields["copy_max_tokens"] = args.copy_max_tokens
    if args.copy_policy:
        fields["copy_policy"] = args.copy_policy
    config = agent_config(args.url, args.model, READ_TOOLS, args.max_tokens, **fields)
    editing = args.task != "readme"
    source = edit_source(args.edit_sections).encode() if editing else README.read_bytes()
    name = "workers.toml" if editing else "README.md"
    prompt, expected = PROMPT, None
    if args.task == "edit-config":
        prompt = EDIT_PROMPT
        expected = source.decode().replace("retry_limit = 4", "retry_limit = 7", 1)
    elif args.task == "edit-middle":
        i = args.edit_sections // 2
        section = f"[relay.node_{i:02}]"
        prompt = (f"Read workers.toml. Set workers to 9 in {section}. Return the entire updated TOML "
                  "file in one code block. Preserve every other line and value. Leave the file on disk unchanged.")
        expected = middle_edit_expected(source.decode(), i)
    if args.single_read:
        if not editing:
            parser.error("--single-read applies to edit tasks")
        prompt += " Use a single files_read call with max_bytes set to 32768 to read the file."
    result = dict(prompt=prompt, model=args.model, url=args.url,
                  single_agent=args.single_agent, serial_tools=args.serial_tools,
                  parallel_tools=args.parallel_tools, sampler=args.sampler, copy_max_tokens=args.copy_max_tokens,
                  copy_policy=args.copy_policy,
                  fixture_sha256=hashlib.sha256(source).hexdigest(), max_tokens=args.max_tokens,
                  client=subprocess.check_output([args.pmai, "--version"], text=True).strip(), runs=[])
    if editing:
        result["edit_sections"] = args.edit_sections
    else:
        result["readme_sha256"] = result["fixture_sha256"]
    with (nullcontext(args.workspace) if args.workspace else tempfile.TemporaryDirectory(prefix="light-readme-")) as directory:
        workspace = Path(directory).resolve()
        result["working_directory"] = str(workspace)
        if args.workspace:
            if (workspace / name).read_bytes() != source:
                parser.error(f"The fixture {name} differs from the reference")
        else:
            (workspace / name).write_bytes(source)
        for index in range(1, args.repeats + 1):
            row = benchmark(args, workspace, config, index, source, prompt, expected)
            if args.log_container and row["last_request"]:
                row["matched_server_log"] = compare_log(args.log_container, row["last_request"])
            result["runs"].append(row)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(f'{index}: pass={row["passed"]} read={row["saw_source"]} calls={row["calls"]} '
                  f'{row["wall_s"]:.2f}s, {row["all_output_tok_per_wall_s"]:.1f} provider output tok/s', flush=True)


if __name__ == "__main__":
    main()
