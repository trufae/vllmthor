#!/usr/bin/env python3
"""Measure one resident engine at a time using identical saved Inkling prompt IDs."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import time
from urllib.parse import urlparse
import urllib.request

PROMPTS = runpy.run_path(str(Path(__file__).resolve().parents[2] / "bench-inkling.py"))["PROMPTS"]


def thor_sensors(url):
    if urlparse(url).hostname not in ("localhost", "127.0.0.1", "::1"):
        return {}
    gpu_clock = Path("/sys/class/devfreq/gpu-gpc-0/cur_freq")
    if not gpu_clock.is_file():
        return {}
    sensors = {"gpu_gpc_hz": gpu_clock, "bwmgr_hz": Path("/sys/class/devfreq/bwmgr/cur_freq")}
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (zone / "type").read_text().strip() == "gpu-thermal":
                sensors["gpu_millicelsius"] = zone / "temp"
                break
        except OSError:
            continue
    return sensors


def read_sensors(sensors):
    readings = {}
    for name, path in sensors.items():
        try:
            readings[name] = int(path.read_text().strip())
        except (OSError, ValueError):
            continue
    return readings


def post(url, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def tokens(base, prompt, direct, model="inkling-mini"):
    ids = post(base + "/tokenize", {"model": model, "messages": [{"role": "user", "content": prompt}],
                                   "chat_template_kwargs": {"reasoning_effort": 0.0 if direct else 0.9}})["tokens"]
    # Official Inkling assistant and visible text framing; applied identically to both arms.
    return ids + ([200001, 200004] if direct else [])


def request(base, light, arm, ids, n, unchecked, gap, natural_stop=False, model="inkling-mini"):
    start = time.perf_counter()
    if arm == "optimized":
        response = post(base + "/v1/completions", dict(model=model, prompt=ids, temperature=0,
                        max_tokens=n, ignore_eos=not natural_stop, skip_special_tokens=False, return_token_ids=True))
        choice = response["choices"][0]
        output, text = choice["token_ids"], choice["text"]
        assert choice["prompt_token_ids"] == ids and response["usage"]["completion_tokens"] == len(output)
        detail = {}
    else:
        response = post(light + "/generate", dict(prompt=ids, max_tokens=n, ignore_eos=not natural_stop,
                        unchecked=unchecked, check_tokens=None if arm == "checked" else 0,
                        repair_passes=int(arm == "repair"), repair_gap=gap))
        output, text = response["token_ids"], response["text"]
        assert response["prompt_tokens"] == len(ids) and response["completion_tokens"] == len(output)
        detail = {k: response[k] for k in ("target_s", "prepare_s", "draft_s", "repair_s", "repair_changes",
                                            "target_tokens", "draft_tokens", "target_passes")}
        sampler = response.get("adaptive", {})
        if "fitted_span" in sampler:
            fields = ("fitted_span", "proposed", "matched", "accepted_by_position", "check_s",
                      "reused_anchors", "missing_feature_tails", "proposal_width_counts")
            detail["fitted"] = {k: sampler[k] for k in fields if k in sampler}
        if "depth_request_path" in response:
            detail["depth_request_path"] = response["depth_request_path"]
    if natural_stop:
        detail["finish_reason"] = choice["finish_reason"] if arm == "optimized" else response["finish_reason"]
    elapsed = time.perf_counter() - start
    if len(output) > n or (not natural_stop and len(output) != n):
        raise RuntimeError("Server returned a different completion length")
    grams = list(zip(output, output[1:], output[2:], output[3:]))
    return dict(seconds=elapsed, tokens=len(output), tps=len(output) / elapsed, **detail,
                unique_4gram_fraction=len(set(grams)) / len(grams) if grams else None, special_ids=sum(i >= 199998 for i in output),
                digest=hashlib.sha256(json.dumps(output).encode()).hexdigest(), sample=text[:700]), output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="inkling-mini", help="Served model alias for stock vLLM")
    parser.add_argument("--light", default="http://127.0.0.1:8001")
    parser.add_argument("--engine", choices=("optimized", "light"), required=True)
    parser.add_argument("--prompt-file", type=Path, help="Use the saved prompt IDs for either engine")
    parser.add_argument("--prompt-order", nargs="+", help="Replay all workloads in this order")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--native-chat", action="store_true")
    parser.add_argument("--checked-only", action="store_true", help="Time only fully verified Light generation")
    parser.add_argument("--unchecked", type=int, default=511)
    parser.add_argument("--repair-gap", type=float, default=2.0)
    parser.add_argument("--natural-stop", action="store_true", help="Allow native EOS before the output cap")
    a = parser.parse_args()
    if a.tokens < 4 or a.repeats < 1:
        parser.error("Need at least four output tokens and one repeat")
    prompts = dict(PROMPTS)
    order = a.prompt_order or list(prompts)
    if sorted(order) != sorted(prompts):
        parser.error("--prompt-order requires every workload exactly once: " + ", ".join(prompts))
    result = {"engine": a.engine, "tokens": a.tokens, "repeats": a.repeats, "unchecked": a.unchecked,
              "repair_gap": a.repair_gap, "native_chat": a.native_chat, "prompts": {}, "records": []}

    if a.natural_stop:
        result["natural_stop"] = True

    def get_health():
        with urllib.request.urlopen(a.light + "/health") as response:
            return json.load(response)

    if a.engine == "light":
        result["light"] = get_health()
    else:
        result["served_model"] = a.model
    saved = None
    if a.engine == "light" or a.prompt_file:
        source = a.prompt_file or (Path(__file__).parent / "results" /
                                   ("native-chat.json" if a.native_chat else "throughput.json"))
        saved = json.loads(source.read_text())
        native = saved.get("native_chat", saved.get("settings", {}).get("native_chat"))
        if native != a.native_chat:
            parser.error("Saved prompt framing differs from --native-chat")
    arms = ["optimized"] if a.engine == "optimized" else ["checked"] if a.checked_only else ["light", "repair"]
    measured_counters = a.checked_only and "draft_counters" in result.get("light", {})
    sensors = thor_sensors(a.light if a.engine == "light" else a.baseline)
    result["prompt_order"] = order
    for name in order:
        prompt = prompts[name]
        if saved is None:
            ids = tokens(a.baseline, prompt, not a.native_chat, a.model)
        else:
            entry = saved["prompts"][name]
            if entry["text"] != prompt:
                raise ValueError(f"Saved prompt text changed for {name}")
            ids = entry["ids"]
        result["prompts"][name] = {"text": prompt, "ids": ids}
        for arm in arms:
            request(a.baseline, a.light, arm, ids, a.tokens, a.unchecked, a.repair_gap, a.natural_stop, a.model)
        if measured_counters:
            before = get_health()["draft_counters"]
        saved_digests = set()
        for rep in range(a.repeats):
            first = rep % len(arms)
            for arm in arms[first:] + arms[:first]:
                start_readings = read_sensors(sensors)
                r, output = request(a.baseline, a.light, arm, ids, a.tokens, a.unchecked, a.repair_gap, a.natural_stop, a.model)
                if sensors:
                    r["host_sensors"] = {"before": start_readings, "after": read_sensors(sensors)}
                if rep:
                    del r["sample"]
                if not rep or r["digest"] not in saved_digests:
                    r["token_ids"] = output
                    saved_digests.add(r["digest"])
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
