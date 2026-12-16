"""Check exact final answers in English, Spanish and Python with and without thinking."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

from bench_serve import post

CASES = [
    (
        "Extract only the backup ID inside brackets, no punctuation. Input: server [ZX-57-LB] was restored",
        "ZX-57-LB",
    ),
    (
        "Responde únicamente con el nombre de la ciudad y conserva las tildes. ¿Cuál es la capital de la provincia española de Málaga?",
        "Málaga",
    ),
    (
        "Answer with just the resulting decimal integer. What does Python len(set([1, 2, 1, 3, 5])) evaluate to?",
        "4",
    ),
    (
        "Responde solo con el resultado en cifras. ¿Cuánto es 17 multiplicado por 23 más 6?",
        "397",
    ),
    ('Return just the Python slice result without quotes: "profiling"[2:6]', "ofil"),
    (
        'Responde únicamente con el valor del campo "título" en este JSON: {"título": "El niño y el árbol", "autor": "Luis"}',
        "El niño y el árbol",
    ),
    ("Output the ISO date string only. Which day follows 2024-02-28?", "2024-02-29"),
    (
        'Output only the value of the Python expression "abc" * 3 as plain text with no quotes or formatting.',
        "abcabcabc",
    ),
    (
        'In Python, what does "document"[1:6:2] return? Reply with only the characters inside the result, without quotation marks.',
        "oue",
    ),
    (
        "What is sum(i*i for i in range(6) if i % 2) in Python? Answer with the number alone.",
        "35",
    ),
    (
        'Give just the Python result as a decimal integer: len({"X": 1, "x": 2, "X": 3})',
        "2",
    ),
    (
        'Devuelve solo el valor de esta expresión de Python sin comillas: "Madrid"[::-2]',
        "dra",
    ),
    (
        "What integer does Python print? Reply with digits only.\na = [2, 4]\nb = a[:]\na.append(6)\nprint(sum(b))",
        "6",
    ),
    (
        "Devuelve solo la hora de llegada en formato HH:MM. Un tren sale a las 23:48 y tarda 39 minutos.",
        "00:27",
    ),
    (
        'What does this print in Python? Give the printed string only.\nprint("-".join(sorted(set("comma"))))',
        "a-c-m-o",
    ),
    (
        "Devuelve solo el número de elementos distintos de esta lista de Python: [3, 5, 3, 3, 1, 5, 7, 1, 9]",
        "5",
    ),
]


def run(args, mode, prompt, expected):
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 1536,
    }
    if mode == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif mode == "low":
        body["chat_template_kwargs"] = {"reasoning_effort": "low"}
    start = time.monotonic()
    with post(args.url.rstrip("/"), "v1/chat/completions", body) as response:
        result = json.load(response)
    elapsed = time.monotonic() - start
    choice = result["choices"][0]
    # Score the final answer only. Discard any reasoning field.
    answer = (choice["message"].get("content") or "").strip()
    return {
        "mode": mode,
        "exact": answer == expected,
        "answer": answer[:120],
        "finish": choice["finish_reason"],
        "tokens": result["usage"]["completion_tokens"],
        "seconds": round(elapsed, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("off", "default", "low"),
        default=["off", "default", "low"],
    )
    parser.add_argument("--out", type=Path, help="Save per-question results as JSON")
    parser.add_argument("--cases", type=Path, help="Exuo JSON cases as [group, prompt, expected] triples")
    args = parser.parse_args()
    cases = CASES
    if args.cases:
        cases = [(prompt, expected) for _, prompt, expected in json.loads(args.cases.read_text())]
        if not cases:
            parser.error("--cases is empty")
    rows = []
    for mode in args.modes:
        batch = []
        for index, (prompt, expected) in enumerate(cases):
            row = run(args, mode, prompt, expected)
            row["case"] = index
            rows.append(row)
            batch.append(row)
            if not row["exact"]:
                print(
                    f"{mode} case {index} expected {expected!r}, got {row['answer']!r}",
                    flush=True,
                )
            if args.out:
                args.out.write_text(
                    json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
                )
        correct = sum(row["exact"] for row in batch)
        clipped = sum(row["finish"] == "length" for row in batch)
        latency = median(row["seconds"] for row in batch)
        print(
            f"{mode:<8} {correct}/{len(batch)} exact, {clipped} truncated, median {latency:.2f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
