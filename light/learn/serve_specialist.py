#!/usr/bin/env python3
"""Serve a trained checkpoint on loopback for a CPU or single-device pilot."""

import argparse
import json
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from uuid import uuid4

from router import Handler, MAX_BODY, specialist_input
from train import artifact
from workflow import load


class Specialist:
    def __init__(self, candidate, device, threads):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        manifest = load(candidate / "manifest.json")
        checkpoint = candidate / "model"
        if manifest["format"] != "light-learn-training-v1" or artifact(checkpoint) != manifest["artifact"]:
            raise ValueError("Checkpoint does not match the training manifest")
        if threads:
            torch.set_num_threads(threads)
        self.name = manifest["artifact"]
        self.torch = torch
        self.device = device
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=dtype).to(device).eval()
        self.lock = Lock()

    def generate(self, payload):
        if not specialist_input(payload):
            raise ValueError("The specialist only serves single-choice greedy text requests")
        unsupported = ("stop", "presence_penalty", "frequency_penalty", "top_p", "reasoning_effort")
        if any(payload.get(name) not in (None, 0, "", []) for name in unsupported):
            raise ValueError("This specialist does not implement the requested generation options")
        count = payload.get("max_completion_tokens") or payload.get("max_tokens") or 128
        if type(count) is not int or not 1 <= count <= 2048:
            raise ValueError("Expected a token budget from 1 to 2048")
        ids = self.tokenizer.apply_chat_template(payload["messages"], tokenize=True, add_generation_prompt=True,
                                                 return_tensors="pt").to(self.device)
        context = getattr(self.model.config, "max_position_embeddings", None)
        if context and ids.shape[-1] + count > context:
            raise ValueError("Request exceeds the specialist context length")
        with self.lock, self.torch.inference_mode():
            result = self.model.generate(ids, attention_mask=self.torch.ones_like(ids), do_sample=False,
                                         max_new_tokens=count, pad_token_id=self.tokenizer.eos_token_id)
        generated = result[0, ids.shape[-1]:].tolist()
        eos = self.model.generation_config.eos_token_id
        stop_ids = eos if isinstance(eos, list) else [eos]
        finished = len(generated) < count or bool(generated and generated[-1] in stop_ids)
        answer = self.tokenizer.decode(generated, skip_special_tokens=True)
        return dict(id=f"chatcmpl-{uuid4().hex}", model=self.name, created=int(time.time()), object="chat.completion",
                    choices=[dict(index=0, message=dict(role="assistant", content=answer),
                                  finish_reason="stop" if finished else "length")],
                    usage=dict(prompt_tokens=ids.shape[-1], completion_tokens=len(generated),
                               total_tokens=ids.shape[-1] + len(generated)))


class SpecialistHandler(Handler):
    def do_GET(self):
        if self.path == "/v1/models":
            self.send_json(200, dict(object="list", data=[dict(id=self.server.specialist.name, object="model")]))
        else:
            self.error_json(404, "Unknown endpoint")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.error_json(404, "Unknown endpoint")
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_BODY:
                return self.error_json(413, "Expected a request body up to 16 MiB")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            model = self.server.specialist
            if body.get("model") != model.name:
                return self.error_json(404, "Unknown model")
            result = model.generate(body)
        except (TypeError, ValueError) as error:
            return self.error_json(400, str(error))
        except RuntimeError:
            return self.error_json(503, "Specialist inference failed")
        try:
            if body.get("stream"):
                self.synthetic_stream(result, body)
            else:
                self.send_json(200, result)
        except OSError:
            pass


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("--port", type=int, default=8003)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    try:
        model = Specialist(args.candidate, args.device, args.threads)
        with ThreadingHTTPServer(("127.0.0.1", args.port), SpecialistHandler) as server:
            server.specialist = model
            print(f"Specialist {model.name} listening at http://127.0.0.1:{server.server_port}/v1", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
