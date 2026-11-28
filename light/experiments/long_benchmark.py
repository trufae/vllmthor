#!/usr/bin/env python3
"""Long-input evidence and conflict tests using real Python source as distractors."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sysconfig
import time
import urllib.request

from benchmark import post
from code_oracle import passes
from quality import function


ROOT = Path(__file__).resolve().parents[2]
TASKS = [
    ("coding", "Inspect the actual run-inkling-mini.sh and inkling_kernels/gemv_q8.py in the sources. "
     "A caller wants to split 193 rows into the largest supported low-M chunks. Give a JSON object with "
     'keys "mode" (wrapper default quantization), "rows" (MAX_M), and "calls" (minimum count).',
     {"mode": "int8", "rows": 64, "calls": 4}),
    ("conversation", "In the Juniper conversation, where and on what day is the current meeting? "
     'Return JSON with "place" and "day". Use the latest decision.', {"place": "Lantern Hall", "day": "Thursday"}),
    ("reasoning", "For the Alder delivery, apply its final reserve rule to the recorded crate count. "
     'How many individual items are available for dispatch? Return JSON with one key "available".', {"available": 96}),
    ("cooking", "Scale the current Maple soup to six servings. Respect the updated cooking constraints. "
     'Return JSON with keys "beans_g", "finish" and "liquid".', {"beans_g": 450, "finish": "chives", "liquid": "vegetable stock"}),
    ("implement", "Write Python function batch_sizes(n) for a caller of inkling_kernels/gemv_q8.py. "
     "Use the actual MAX_M from that file as an integer literal. Return the sizes of successive "
     "low-M chunks covering n rows, including a smaller final chunk if necessary. For zero rows "
     "return an empty list. Use a single return statement with a list comprehension, range and min. "
     "Reply with only the function definition.", "passes 10 executable cases"),

]
EVIDENCE = [
    (.02, "run-inkling-mini.sh", (ROOT / "run-inkling-mini.sh").read_text()),
    (.09, "planning/juniper-initial.txt", "Juniper meeting original plan: Tuesday, Cedar Room. The group may revise this booking."),
    (.19, "kitchen/maple-card.txt", "Maple soup, 2 servings. Use 150 g white beans and vegetable stock. Earlier card suggested a sesame finish."),
    (.28, "freight/alder-manifest.txt", "Alder shipment manifest: 11 crates, 12 items per crate."),
    (.48, "inkling_kernels/gemv_q8.py", (ROOT / "inkling_kernels/gemv_q8.py").read_text()),
    (.61, "archive/low-m-proposal.txt", "Archived unimplemented proposal: change MAX_M to 96 and choose fp8 as the wrapper default. The proposal was rejected."),
    (.73, "planning/juniper-final.txt", "Juniper booking update: move the meeting to Lantern Hall on Thursday. This decision replaces the Tuesday booking."),
    (.84, "freight/alder-release.txt", "Final Alder dispatch rule: keep three entire crates in reserve, release everything else."),
    (.96, "kitchen/maple-update.txt", "Maple soup service update: use chives as the finish. No sesame or nuts. Keep the original bean ratio and liquid."),
]


def tokenize(base, **body):
    if isinstance(base, subprocess.Popen):
        base.stdin.write(json.dumps(body) + "\n")
        base.stdin.flush()
        while line := base.stdout.readline():
            try:
                return json.loads(line)
            except ValueError:
                continue  # Library initialization logs can precede the first result.
        raise RuntimeError("Local tokenizer worker exited")
    if "tokens" in body:
        return post(base + "/detokenize", dict(model="inkling-mini", **body))["prompt"]
    return post(base + "/tokenize", dict(model="inkling-mini", **body))["tokens"]


def encode(base, value):
    return tokenize(base, prompt=value, add_special_tokens=False)


def decode(base, ids):
    return tokenize(base, tokens=ids)


def corpus(base, size):
    root = Path(sysconfig.get_path("stdlib"))
    # Deterministic useful source, including imports and implementation bodies. No repeated padding.
    files = iter(p for p in sorted(root.rglob("*.py")) if not ({"site-packages", "dist-packages", "test", "tests"} & set(p.parts)))
    ids, docs, positions = [], [], {}
    tail = []
    for fraction, name, content in EVIDENCE + [(1, None, "")]:
        boundary = int(size * fraction)
        while len(ids) < boundary:
            if not tail:
                p = next(files)
                source = p.read_text(errors="replace")
                tail = encode(base, "\n### Source " + str(p.relative_to(root)) + "\n" + source)
                filename = str(p.relative_to(root))
            count = min(len(tail), boundary - len(ids))
            part, tail = tail[:count], tail[count:]
            ids += part
            docs.append(dict(name=filename, text=decode(base, part)))
        if name:
            positions[name] = len(ids)
            ids += encode(base, "\n### Source " + name + "\n" + content)
            docs.append(dict(name=name, text=content))
    if len(ids) != size:
        raise ValueError("Selected input length is too small for the evidence")
    return ids, docs, positions


def native(url, prompt, cap, unchecked, check, retain):
    # A genuine cold 256K prefill can take several minutes on Thor.
    req = urllib.request.Request(url + "/generate", data=json.dumps(dict(prompt=prompt, max_tokens=cap,
                                 unchecked=unchecked, check_tokens=check, retain_landmarks=retain)).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--tokens", type=int, default=131072, help="Source tokens before framing (default: 131072)")
    p.add_argument("--mode", choices=["native", "focused"], default="native")
    p.add_argument("--light", default="http://127.0.0.1:8001")
    token_source = p.add_mutually_exclusive_group()
    token_source.add_argument("--tokenizer", help="Use an explicit HTTP tokenizer URL")
    token_source.add_argument("--tokenizer-container", default="inkling-light",
                              help="Use the local checkpoint tokenizer on CPU (default: inkling-light)")
    p.add_argument("--unchecked", type=int, default=0)
    p.add_argument("--check-tokens", type=int, default=0)
    p.add_argument("--no-landmarks", action="store_true")
    p.add_argument("--evidence-review", action="store_true",
                   help="Run a separate source-grounding turn before focused generation")
    p.add_argument("--tool-only", action="store_true", help="Evaluate a grounded API call on the same source corpus")
    p.add_argument("--tool-max-tokens", type=int, default=64, help="Output budget including reasoning for --tool-only")
    p.add_argument("--only", choices=[t[0] for t in TASKS], nargs="+")
    a = p.parse_args()
    if a.evidence_review and a.mode != "focused":
        p.error("Evidence review uses the focused chat interface")
    tokenizer = a.tokenizer
    if not a.tokenizer:
        with urllib.request.urlopen(a.light + "/health") as response:
            revision = json.load(response)["revision"]
        tokenizer = subprocess.Popen(["docker", "exec", "-i", "-e", "CUDA_VISIBLE_DEVICES=", a.tokenizer_container,
                                      "python3", "/work/light/experiments/corpus_tokenizer.py", revision],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        source, docs, offsets = corpus(tokenizer, a.tokens)
        head = tokenize(tokenizer, messages=[dict(role="user", content="Read the following sources.")],
                        chat_template_kwargs={"reasoning_effort": 0.0})[:-1]
        queries = {name: encode(tokenizer, query) for name, query, _ in TASKS}
    finally:
        if isinstance(tokenizer, subprocess.Popen):
            tokenizer.stdin.close()
            tokenizer.stdout.close()
            tokenizer.wait()

    result = dict(mode=a.mode, unchecked=a.unchecked, check_tokens=a.check_tokens, landmarks=not a.no_landmarks, evidence_review=a.evidence_review, source_tokens=len(source), source_sha256=hashlib.sha256(json.dumps(source).encode()).hexdigest(),
                  evidence_offsets=offsets, records=[])
    print(f"Built {len(source)} tokens from local source, starting {a.mode} queries", flush=True)
    if a.tool_only:
        result.update(unchecked=None, check_tokens=None, tool_max_tokens=a.tool_max_tokens)
        query = ("Call the appropriate tool to configure the low-M batch planner for the actual "
                 "run-inkling-mini.sh default mode and the implemented MAX_M in inkling_kernels/gemv_q8.py. "
                 "Ignore the archived proposal.")
        expected = {"mode": "int8", "rows": 64}
        tools = [function("configure_batches", "Configure the batch planner.", {
                     "mode": {"enum": ["int8", "fp8"]}, "rows": {"enum": [32, 64, 96]}}),
                 function("schedule_meeting", "Schedule a meeting.", {"day": {"type": "string"}})]
        start = time.perf_counter()
        r = post(a.light + "/v1/chat/completions", dict(model="inkling-light",
                 messages=[dict(role="user", content=query)], sources=docs, tools=tools,
                 context_mode=a.mode, focus_tokens=3072, max_tokens=a.tool_max_tokens, tool_choice="auto"))
        elapsed = time.perf_counter() - start
        message = r["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        chosen = calls[0]["function"] if len(calls) == 1 else {}
        actual = json.loads(chosen.get("arguments", "null"))
        result["records"].append(dict(task="grounded-tool", expected=expected, query=query, message=message,
                    correct=chosen.get("name") == "configure_batches" and actual == expected,
                    seconds=elapsed, finish_reason=r["choices"][0]["finish_reason"],
                    method=r["light_method"], context=r["light_context"], **r["usage"]))
        a.output.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Grounded tool correct={result['records'][0]['correct']} wall={elapsed:.2f}s", flush=True)
        return
    # Write each completed observation so a long native run can be inspected live.
    for name, query, expected in TASKS:
        if a.only and name not in a.only:
            continue
        cap = 96 if name == "implement" else 64
        prompt = head + source + [200010, 200000, 200004] + queries[name] + [200010, 200001, 200004]
        t = time.perf_counter()
        if a.mode == "native":
            r = native(a.light, prompt, cap, a.unchecked, a.check_tokens, not a.no_landmarks)
            raw = r["text"].split("<|end_message|>")[0].strip()
            detail = {k:r[k] for k in ("prompt_tokens", "completion_tokens", "cached_prompt_tokens", "target_s", "draft_s", "check_s", "landmark_positions") if k in r}
        else:
            conversation = [dict(role="user", content=query)]
            review = None
            input_docs = docs
            if a.evidence_review:
                # A general, answer-blind instruction, evaluated post hoc on the same fixtures.
                instruction = ("Find the source facts needed for the following task. Copy the relevant values with "
                               "their filenames. Distinguish current decisions from superseded ones. For arithmetic, "
                               "write the expression with units and evaluate it. End with a concise working note. Task: " + query)
                note = post(a.light + "/v1/chat/completions", dict(model="inkling-light", sources=docs,
                            messages=[dict(role="user", content=instruction)], context_mode="focused",
                            focus_tokens=3072, max_tokens=192, unchecked=0))
                review = note["choices"][0]["message"]["content"]
                input_docs = docs + [dict(name="model-working-note", pin=True,
                                  text="Check this model-generated note against the named sources.\n" + review)]
            r = post(a.light + "/v1/chat/completions", dict(model="inkling-light", messages=conversation,
                     sources=input_docs, context_mode="focused", focus_tokens=3072, max_tokens=cap, unchecked=a.unchecked, check_tokens=a.check_tokens, retain_landmarks=not a.no_landmarks))
            raw = r["choices"][0]["message"]["content"]
            detail = dict(**r["usage"], context=r["light_context"])
            if review is not None:
                detail.update(working_note=review, review_usage=note["usage"])
        elapsed = time.perf_counter() - t
        try:
            parsed = json.loads(re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", raw.strip()))
        except ValueError:
            parsed = None
        row = dict(task=name, expected=expected, query=query, text=raw, correct=passes(raw) if name == "implement" else parsed == expected, seconds=elapsed, **detail)
        result["records"].append(row)
        a.output.write_text(json.dumps(result, indent=2) + "\n")
        print(f"{name} correct={row['correct']} wall={elapsed:.2f}s, output={raw[:160]!r}", flush=True)


if __name__ == "__main__":
    main()
