"""CPU-only tokenizer worker for preparing fixtures with the serving checkpoint."""

import json
from pathlib import Path
import sys

from transformers import AutoTokenizer
from vllm.renderers.inkling import _HfBackedTmlTokenizer, render_inkling2_messages


def main():
    hub = Path("/root/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini")
    revision = sys.argv[1]
    tokenizer = AutoTokenizer.from_pretrained(hub / "snapshots" / revision, local_files_only=True)
    renderer = _HfBackedTmlTokenizer(tokenizer, split_special_tokens=True)
    for line in sys.stdin:
        body = json.loads(line)
        if "messages" in body:
            answer = render_inkling2_messages(body["messages"], renderer, reasoning_effort=0.0)
        elif "prompt" in body:
            answer = tokenizer.encode(body["prompt"], add_special_tokens=False)
        else:
            answer = tokenizer.decode(body["tokens"])
        print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    main()
