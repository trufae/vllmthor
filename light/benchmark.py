#!/usr/bin/env python3
"""Measure one resident engine at a time using identical saved Inkling prompt IDs."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import time
import urllib.request

PROMPTS = runpy.run_path(str(Path(__file__).resolve().parents[1] / "bench-inkling.py"))["PROMPTS"]


def post(url, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def tokens(base, prompt, direct):
    ids = post(base + "/tokenize", {"model": "inkling-mini", "messages": [{"role": "user", "content": prompt}],
                                   "chat_template_kwargs": {"reasoning_effort": 0.0 if direct else 0.9}})["tokens"]
    # Official Inkling assistant and visible text framing; applied identically to both arms.
    return ids + ([200001, 200004] if direct else [])


def request(base, light, arm, ids, n, unchecked, gap):
    start = time.perf_counter()
    if arm == "optimized":
        response = post(base + "/v1/completions", dict(model="inkling-mini", prompt=ids, temperature=0,
                        max_tokens=n, ignore_eos=True, skip_special_tokens=False, return_token_ids=True))
        choice = response["choices"][0]
        output, text = choice["token_ids"], choice["text"]
        assert choice["prompt_token_ids"] == ids and response["usage"]["completion_tokens"] == n
        detail = {}
    else:
        response = post(light + "/generate", dict(prompt=ids, max_tokens=n, ignore_eos=True,
                        unchecked=unchecked, check_tokens=None if arm == "checked" else 0,
                        repair_passes=int(arm == "repair"), repair_gap=gap))
        output, text = response["token_ids"], response["text"]
        assert response["prompt_tokens"] == len(ids) and response["completion_tokens"] == n
        detail = {k: response[k] for k in ("target_s", "prepare_s", "draft_s", "repair_s", "repair_changes",
                                            "target_tokens", "draft_tokens", "target_passes")}
    elapsed = time.perf_counter() - start
    if len(output) != n:
        raise RuntimeError("Server returned a different completion length")
    grams = list(zip(output, output[1:], output[2:], output[3:]))
    return dict(seconds=elapsed, tokens=len(output), tps=len(output) / elapsed, **detail,
                unique_4gram_fraction=len(set(grams)) / len(grams), special_ids=sum(i >= 199998 for i in output),
                digest=hashlib.sha256(json.dumps(output).encode()).hexdigest(), sample=text[:700]), output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", default="http://127.0.0.1:8000")
    parser.add_argument("--light", default="http://127.0.0.1:8001")
    parser.add_argument("--engine", choices=("optimized", "light"), required=True)
    parser.add_argument("--prompt-file", type=Path, help="Read previously rendered token IDs for the Light run")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--native-chat", action="store_true")
    parser.add_argument("--checked-only", action="store_true", help="Time only fully verified Light generation")
    parser.add_argument("--unchecked", type=int, default=511)
    parser.add_argument("--repair-gap", type=float, default=2.0)
    a = parser.parse_args()
    if a.tokens < 4 or a.repeats < 1:
        parser.error("Need at least four output tokens and one repeat")
    result = {"engine": a.engine, "tokens": a.tokens, "repeats": a.repeats, "unchecked": a.unchecked,
              "repair_gap": a.repair_gap, "native_chat": a.native_chat, "prompts": {}, "records": []}

    def get_health():
        with urllib.request.urlopen(a.light + "/health") as response:
            return json.load(response)

    if a.engine == "light":
        result["light"] = get_health()
        source = a.prompt_file or (Path(__file__).parent / "results" /
                                   ("native-chat.json" if a.native_chat else "throughput.json"))
        saved = json.loads(source.read_text())
        native = saved.get("native_chat", saved.get("settings", {}).get("native_chat"))
        if native != a.native_chat:
            parser.error("Saved prompt framing differs from --native-chat")
    arms = ["optimized"] if a.engine == "optimized" else ["checked"] if a.checked_only else ["light", "repair"]
    measured_counters = a.checked_only and "draft_counters" in result.get("light", {})
    for name, prompt in PROMPTS:
        if a.engine == "optimized":
            ids = tokens(a.baseline, prompt, not a.native_chat)
        else:
            entry = saved["prompts"][name]
            if entry["text"] != prompt:
                raise ValueError(f"Saved prompt text changed for {name}")
            ids = entry["ids"]
        result["prompts"][name] = {"text": prompt, "ids": ids}
        for arm in arms:
            request(a.baseline, a.light, arm, ids, a.tokens, a.unchecked, a.repair_gap)
        if measured_counters:
            before = get_health()["draft_counters"]
        for rep in range(a.repeats):
            first = rep % len(arms)
            for arm in arms[first:] + arms[:first]:
                r, output = request(a.baseline, a.light, arm, ids, a.tokens, a.unchecked, a.repair_gap)
                if rep:
                    del r["sample"]
                else:
                    r["token_ids"] = output
                result["records"].append(dict(prompt=name, repeat=rep + 1, arm=arm, **r))
                print(f"{name} {rep + 1} {arm} {r['tps']:.1f} tok/s", flush=True)
        if measured_counters:
            result["prompts"][name]["draft_counters_before"] = before
            result["prompts"][name]["draft_counters_after"] = get_health()["draft_counters"]
    result["token_weighted_tps"] = {}
    for arm in arms:
        rows = [r for r in result["records"] if r["arm"] == arm]
        result["token_weighted_tps"][arm] = sum(r["tokens"] for r in rows) / sum(r["seconds"] for r in rows)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["token_weighted_tps"])


if __name__ == "__main__":
    main()
