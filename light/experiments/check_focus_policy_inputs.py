"""Render paired post-read Pocket Mai requests and exercise Light's actual focus-error route on CPU."""

import _light_path

import argparse
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from transformers import AutoTokenizer
from vllm.renderers.inkling import _HfBackedTmlTokenizer

from chat import ChatRequest, install, prepare_reply, token_digest
from context import FocusBudgetError
from service import Request


def check(records, revision):
    model = Path("/root/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots") / revision
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    engine = SimpleNamespace(renderer=_HfBackedTmlTokenizer(tokenizer, split_special_tokens=True), limit=262144)
    engine.session = lambda req: engine
    app = FastAPI()
    install(app, engine, Request, ChatRequest)
    rows = []
    with TestClient(app) as client:
        for record in records:
            original = record["payload"]
            for budget in (original["focus_tokens"], 1024):
                body = {**original, "focus_tokens": budget}
                req = ChatRequest.model_validate(body)
                row = dict(build=record["build"], case=record["case"], budget=budget,
                           menu=[t["function"]["name"] for t in body["tools"]])
                try:
                    prepared = prepare_reply(engine, req)
                    row.update(fits=True, input_tokens=len(prepared[4]), prompt_sha256=token_digest(prepared[4]))
                except FocusBudgetError as failure:
                    response = client.post("/v1/chat/completions", json=body)
                    error = response.json()["error"]
                    if (response.status_code != 400 or error["code"] != "focus_budget_exceeded"
                            or error["focus_tokens"] != budget or error["required_tokens"] != failure.required):
                        raise ValueError("HTTP error differs from the concrete renderer limit")
                    row.update(fits=False, http=response.status_code, response=response.json())
                rows.append(row)
    return dict(revision=revision, capacity=engine.limit, trials=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", default="c9d028302cd0f035fdf8e7e91f089a4ce94d2195")
    args = parser.parse_args()
    with gzip.open(args.inputs, "rt") as f:
        report = check(json.load(f), args.revision)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
