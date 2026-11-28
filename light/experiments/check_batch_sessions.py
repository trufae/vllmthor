"""Exercise distinct chat replies, a disconnected stream and fresh requests on the live batch server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier
import time
from urllib.request import Request, urlopen

from pmai_batch_benchmark import health


def chat(url, prompt, **settings):
    data = dict(model="inkling-light", messages=[dict(role="user", content=prompt)],
                sampler="native", reasoning_effort="minimal", max_tokens=64)
    data.update(settings)
    req = Request(url + "/v1/chat/completions", data=json.dumps(data).encode(),
                  headers={"Content-Type": "application/json"})
    return urlopen(req, timeout=120)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    args = parser.parse_args()
    before = health(args.url)
    markers = ["amber319", "birch584", "cedar762", "dune943"]
    gate = Barrier(len(markers))
    def echo(marker):
        gate.wait(timeout=30)
        with chat(args.url, "Reply with exactly this one identifier, without Markdown: " + marker) as response:
            value = json.load(response)
        text = (value["choices"][0]["message"]["content"] or "").strip()
        return dict(expected=marker, answer=text, id=value["id"], exact=text==marker,
                    foreign=[m for m in markers if m!=marker and m in text])

    def disconnect():
        with chat(args.url, "List the integers from 1 to 800 separated by commas. Begin immediately.",
                  stream=True, max_tokens=1024) as response:
            for line in response:
                if line.startswith(b"data: {"):
                    data = json.loads(line[6:])
                    choices = data.get("choices", [])
                    if choices and choices[0]["delta"].get("content"):
                        return dict(id=data["id"], first_text=choices[0]["delta"]["content"])
        return {}

    with ThreadPoolExecutor(max_workers=5) as pool:
        cancelled = pool.submit(disconnect)
        first = list(pool.map(echo, markers))
        closed = cancelled.result()
        second = list(pool.map(echo, list(reversed(markers))))
    after = health(args.url)
    for _ in range(20):
        if "batch" not in before or after["batch"]["aborted"] > before["batch"]["aborted"]:
            break
        time.sleep(.1)
        after = health(args.url)
    answers = first + second
    result = dict(answers=answers, exact=sum(row["exact"] for row in answers),
                  foreign=sum(bool(row["foreign"]) for row in answers), distinct_ids=len({row["id"] for row in answers}),
                  disconnected=closed, health_before=before, health_after=after)
    if "batch" in before:
        result["backend_aborts"] = after["batch"]["aborted"] - before["batch"]["aborted"]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k:result[k] for k in ("exact","foreign","distinct_ids","disconnected")})


if __name__ == "__main__":
    main()
