#!/usr/bin/env python3
"""Natural-stop text and function-call evaluation. Each semantic check has an external answer."""

import argparse
import json
from pathlib import Path
import time

from benchmark import post, tokens


def function(name, description, properties):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(properties),
                           "additionalProperties": False}}}


WEATHER = function("get_weather", "Fetch the current weather for a city.", {"city": {"type": "string"}})
CLOCK = function("set_clock", "Set the clock display mode and whether seconds are visible.",
                 {"mode": {"type": "string", "enum": ["12h", "24h"]}, "seconds": {"type": "boolean"}})
TOOLS = [WEATHER, CLOCK]

TEXT = [
    ("arithmetic", "What is 17 times 9? Reply with only the number.", "153"),
    ("fact", "Which city is the capital of Kenya? Reply with the city name only.", "nairobi"),
    ("copy", "The shipment ID is ZM-9147-Q. Reply with just the shipment ID.", "zm-9147-q"),
    ("sorting", "Sort 18, 4, 11, 7 in increasing order. Reply with just a JSON array of numbers.", [4, 7, 11, 18]),
    ("lookup", "Mira picked plum. Sora picked pear. What did Sora pick? Reply with the fruit only.", "pear"),
    ("object", 'Return only a JSON object with key "count" and integer value six.', {"count": 6}),
]
CALLS = [
    ("auto-weather", "Find the current weather in Lisbon.", "auto", "get_weather", {"city": "Lisbon"}),
    ("choose-clock", "Set my clock to 24h format and show seconds.", "required", "set_clock", {"mode": "24h", "seconds": True}),
    ("named-weather", "Use the weather function for Kyoto.", {"type": "function", "function": {"name": "get_weather"}},
     "get_weather", {"city": "Kyoto"}),
    ("closed-values", "Use 12h mode and hide seconds.", {"type": "function", "function": {"name": "set_clock"}},
     "set_clock", {"mode": "12h", "seconds": False}),
    ("auto-text", "Which city is the capital of France? Reply with just the city name.", "auto", None, "paris"),
]


def matches(text, expected):
    if isinstance(expected, str):
        return text.strip().strip(".").strip().lower() == expected
    try:
        actual = json.loads(text)
        return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
    except ValueError:
        return False


def chat(url, messages, **kwargs):
    start = time.perf_counter()
    r = post(url + "/v1/chat/completions", dict(model="inkling-light", messages=messages, max_tokens=64, **kwargs))
    return dict(message=r["choices"][0]["message"], finish=r["choices"][0]["finish_reason"],
                seconds=time.perf_counter() - start, tokens=r["usage"]["completion_tokens"], method=r["light_method"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", default="http://127.0.0.1:8000")
    parser.add_argument("--light", default="http://127.0.0.1:8001")
    parser.add_argument("--engine", choices=("optimized", "light"), default="light")
    a = parser.parse_args()
    report = {"text": [], "tools": []}
    for name, prompt, expected in TEXT:
        messages = [{"role": "user", "content": prompt}]
        row = dict(name=name, expected=expected, prompt=prompt)
        if a.engine == "optimized":
            ids = tokens(a.baseline, prompt, True)
            start = time.perf_counter()
            base = post(a.baseline + "/v1/completions", dict(model="inkling-mini", prompt=ids, max_tokens=64,
                        temperature=0, skip_special_tokens=False, stop=["<|end_message|>"]))
            raw = base["choices"][0]["text"]
            row["optimized"] = dict(text=raw, correct=matches(raw, expected), seconds=time.perf_counter() - start)
            report["text"].append(row)
            continue
        for label, settings in [("light", {"check_tokens": 0}), ("repair", {"repair_passes": 1, "check_tokens": 0}),
                                ("checked", {"check_tokens": 64})]:
            r = chat(a.light, messages, **settings)
            row[label] = dict(**r, correct=matches(r["message"]["content"], expected))
        # Demonstrate a retry only after a task-specific check actually fails.
        if not row["light"]["correct"]:
            r = chat(a.light, messages, unchecked=0)
            row["retry"] = dict(**r, correct=matches(r["message"]["content"], expected))
        report["text"].append(row)
        print(name, {k: r["correct"] for k, r in row.items() if isinstance(r, dict) and "correct" in r}, flush=True)
    if a.engine == "optimized":
        a.output.write_text(json.dumps(report, indent=2) + "\n")
        return
    for name, prompt, choice, func, expected in CALLS:
        r = chat(a.light, [{"role": "user", "content": prompt}], tools=TOOLS, tool_choice=choice)
        calls = r["message"].get("tool_calls", [])
        picked, args = None, None
        if calls:
            picked = calls[0]["function"]["name"]
            args = json.loads(calls[0]["function"]["arguments"])
        selected = len(calls) == int(func is not None) and picked == func
        correct = args == expected if func else matches(r["message"].get("content") or "", expected)
        report["tools"].append(dict(name=name, prompt=prompt, expected=expected, choice=choice,
                                    expected_function=func, selected=selected, correct=correct and selected, **r))
        print(name, picked, args, correct and selected, flush=True)
    # A fixed tool result makes the second turn reproducible without executing a function.
    history = [{"role": "user", "content": "Tell me the temperature in Lisbon. Reply with the number only."},
               {"role": "assistant", "content": None, "tool_calls": [{"id": "call_test", "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"Lisbon"}'}}]},
               {"role": "tool", "tool_call_id": "call_test", "content": '{"temperature_c":23}'}]
    r = chat(a.light, history, tools=TOOLS, tool_choice="auto")
    report["tools"].append(dict(name="tool-result-to-text", history=history, expected="23",
                                selected=not r["message"].get("tool_calls"),
                                correct=matches(r["message"].get("content") or "", "23"), **r))
    a.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
