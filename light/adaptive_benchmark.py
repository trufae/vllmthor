"""Compare native verification, source-span verification and agreement-gated local text."""

import argparse
import json
from pathlib import Path
import time

from benchmark import post
from code_oracle import passes


def cases():
    source = (Path(__file__).resolve().parents[1] / "inkling_kernels/gemv_q8.py").read_text()
    start = source.index("def _config(")
    snippet = source[start:source.index("\n\ndef gemv_q8(", start)].strip()
    long_snippet = source[source.index("def gemv_q8(", start):].strip()
    config = ("DEFAULT_TIMEOUT_MS = 80\n\nWORKERS = {\n" +
              "".join(f'    "queue_{index:02}": ({(index * 7) % 13 + 1}, {(index * 31) % 89 + 10}),\n'
                      for index in range(32)) + "}")
    return [
        ("copy_code", f"Copy this entire Python function verbatim. Return only the function.\n\n{snippet}",
         256, lambda answer: answer.strip() == snippet),
        ("copy_long", f"Return this function verbatim, including all comments and blank lines.\n\n{long_snippet}",
         1024, lambda answer: answer.strip() == long_snippet),
        ("edit_config", "Update DEFAULT_TIMEOUT_MS to 120 in my Python config below. Preserve every other line, "
         "blank line and value. Return the complete updated file in one Python code block.\n\n" + config,
         1024, lambda answer: answer.strip() == config.replace("DEFAULT_TIMEOUT_MS = 80", "DEFAULT_TIMEOUT_MS = 120")),
        ("implement", "The backend supports at most 64 rows per call. Implement batch_sizes(n) in Python. "
         "Return the successive chunk sizes, including a short final chunk or an empty list for zero. "
         "Use one return statement with a list comprehension, range and min. Reply with only the definition.",
         256, passes),
        ("constraint", "The old soup card used 200 g of beans for two. The current card uses 150 g for two. "
         "Use only the current card and scale to six servings. Reply with only the number of grams.",
         64, lambda answer: answer.strip() == "450"),
        ("revision", "The original release meeting was Tuesday in Cedar. The final booking moved to "
         "Thursday in Juniper. Return only the current room name.", 64, lambda answer: answer.strip() == "Juniper"),
    ]


def plain(answer):
    lines = answer.strip().splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1])
    return answer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:8001")
    p.add_argument("--modes", nargs="+", choices=("native", "copy_checked", "auto", "local_gated"))
    p.add_argument("--only", nargs="+", choices=[case[0] for case in cases()])
    args = p.parse_args()
    modes = [("native", {"sampler": "native"}), ("copy_checked", {"sampler": "adaptive"}), ("auto", {"sampler": "auto"}),
             ("local_gated", {"sampler": "adaptive", "check_tokens": 0})]
    if args.modes:
        modes = [mode for mode in modes if mode[0] in args.modes]
    rows = []
    for rep in (1, 2):
        for case, prompt, cap, correct in cases():
            if args.only and case not in args.only:
                continue
            for mode, fields in (modes if rep == 1 else reversed(modes)):
                payload = dict(messages=[{"role": "user", "content": prompt}], max_tokens=cap, **fields)
                tick = time.perf_counter()
                reply = post(args.url + "/v1/chat/completions", payload)
                wall = time.perf_counter() - tick
                answer = reply["choices"][0]["message"]["content"] or ""
                tokens = reply["usage"]["completion_tokens"]
                row = dict(run=rep, task=case, mode=mode, passed=correct(plain(answer)), wall_s=round(wall, 4),
                           tok_s=round(tokens / wall, 2), tokens=tokens, stats=reply["light_sampler"], answer=answer)
                rows.append(row)
                args.output.write_text(json.dumps(rows, indent=2) + "\n")
                print(f"{rep} {case} {mode} pass={row['passed']} {row['tok_s']} tok/s {row['stats']}", flush=True)


if __name__ == "__main__":
    main()
