"""Measure language-associated expert selections on an original Exuo route server."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import routes
from routes import collect, histogram, matches
from expert_graph import encode_sample, render

HERE = Path(__file__).resolve().parent
SAMPLES = Path(routes.__file__).resolve().parent
SCRIPTS_BY_DOC = {
    "zh.txt": "han",
    "el.txt": "greek",
    "ru.txt": "cyrillic",
    "ja.txt": "japanese",
}
LABELS = [
    "Chinese",
    "Greek",
    "Russian",
    "English",
    "Spanish",
    "Math",
    "Japanese",
    "Python benchmark",
    "Python tokenizer",
    "Shell",
]


def capture(source, port, graph=None):
    tokenizer = Tokenizer.from_file(str(source / "tokenizer-compat/tokenizer.json"))
    config = json.loads((source / "config.json").read_text())["text_config"]
    dims = tuple(
        config[k] for k in ("num_hidden_layers", "num_experts", "num_experts_per_tok")
    )
    docs = [
        SAMPLES / "examples/routes" / name
        for name in ("zh.txt", "el.txt", "ru.txt", "en.txt", "es.txt", "math.txt")
    ]
    docs += [
        HERE / "ja.txt",
        SAMPLES / "bench_gguf.py",
        SAMPLES / "vocabulary.py",
        SAMPLES / "serve-qwen4.sh",
    ]
    counts = np.zeros((2, *dims[:2]), dtype=np.int64)
    audit = []
    samples = []
    for label, path in zip(LABELS, docs, strict=True):
        raw = path.read_bytes()
        ids = tokenizer.encode(raw.decode(), add_special_tokens=False).ids
        routes = collect(port, "qwen4", ids)
        all_hits = histogram(routes, *dims)
        script = SCRIPTS_BY_DOC.get(path.name)
        # Keep punctuation, ASCII and undecodable fragments on the retained side.
        matching = {
            i for i in set(ids) if script and matches(tokenizer, i, script, None)
        }
        if graph:
            samples.append(
                encode_sample(
                    label, raw.decode(), script, tokenizer, lambda _: routes, dims
                )
            )
        mask = np.array([i in matching for i in ids])
        if script and not mask.any():
            raise ValueError(f"No matching tokens in {path.name}")
        removed = histogram(routes[mask], *dims) if mask.any() else 0
        counts[0] += removed
        counts[1] += all_hits - removed
        audit.append(
            dict(
                file=path.name,
                sha256=hashlib.sha256(raw).hexdigest(),
                positions=len(ids),
                matching=int(mask.sum()),
            )
        )
        print(path.name, len(ids), int(mask.sum()), flush=True)
    if graph:
        render(
            dict(
                model="qwen4",
                revision=source.name,
                layers=dims[0],
                experts=dims[1],
                k=dims[2],
                samples=samples,
            ),
            graph,
        )
    return dict(
        revision=source.name,
        samples=audit,
        excluded=counts[0].tolist(),
        retained=counts[1].tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=39881)
    parser.add_argument(
        "--graph",
        type=Path,
        help="Optional offline Exuo graph containing all sampled token pieces",
    )
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(capture(args.source, args.port, args.graph), separators=(",", ":"))
        + "\n"
    )
