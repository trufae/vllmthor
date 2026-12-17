"""Measure language-associated expert selections on an original Exuo route server."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import routes
from routes import collect, histogram, matches
from expert_graph import encode_sample, observations, render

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


def capture(
    source, port, graph=None, removed_ids=None, extra_samples=None, from_graph=None
):
    tokenizer = Tokenizer.from_file(str(source / "tokenizer-compat/tokenizer.json"))
    excluded = None
    if removed_ids is not None:
        items = json.loads(removed_ids.read_bytes())
        if (
            not isinstance(items, list)
            or not items
            or not all(
                type(i) is int and 0 <= i < tokenizer.get_vocab_size() for i in items
            )
        ):
            raise ValueError("expected a non-empty list of original token IDs")
        excluded = set(items)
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
    documents = list(zip(LABELS, docs, strict=True))
    if extra_samples:
        if excluded is None:
            raise ValueError("--extra-samples requires --removed-ids")
        for label, filename, _ in json.loads(extra_samples.read_bytes()):
            documents.append((label, extra_samples.parent / filename))
    replay = None
    if from_graph:
        data = observations(from_graph)
        if (
            data.get("revision") != source.name
            or (data["layers"], data["experts"], data["k"]) != dims
            or len(data["samples"]) != len(documents)
        ):
            raise ValueError("graph does not match model and documents")
        replay = iter(data["samples"])
    counts = np.zeros((2, *dims[:2]), dtype=np.int64)
    audit = []
    samples = []
    for label, path in documents:
        raw = path.read_bytes()
        ids = tokenizer.encode(raw.decode(), add_special_tokens=False).ids
        if replay is None:
            routes = collect(port, "qwen4", ids)
        else:
            row = next(replay)
            if row["name"] != label or row["tokens"] != ids:
                raise ValueError(f"need all original positions for {label}")
            routes = np.frombuffer(
                base64.b64decode(row["routes"], validate=True), dtype=np.uint8
            ).reshape(len(ids), dims[0], dims[2])
        all_hits = histogram(routes, *dims)
        # With an ID list, include even mixed and incomplete pieces. Keep all
        # positions in the optional graph so the split can be audited offline.
        script = SCRIPTS_BY_DOC.get(path.name) if excluded is None else None
        matching = (
            excluded
            if excluded is not None
            else {i for i in set(ids) if script and matches(tokenizer, i, script, None)}
        )
        if graph:
            samples.append(
                encode_sample(
                    label,
                    raw.decode(),
                    script,
                    tokenizer,
                    lambda _, sample_routes=routes: sample_routes,
                    dims,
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
    result = dict(
        revision=source.name,
        samples=audit,
        excluded=counts[0].tolist(),
        retained=counts[1].tolist(),
    )
    if excluded is not None:
        result["removed_ids_sha256"] = hashlib.sha256(
            json.dumps(sorted(excluded), separators=(",", ":")).encode()
        ).hexdigest()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=39881)
    parser.add_argument(
        "--removed-ids",
        type=Path,
        help="split all documents by excluded source IDs instead of script",
    )
    parser.add_argument(
        "--extra-samples",
        type=Path,
        help="append graph manifest documents when using --removed-ids",
    )
    parser.add_argument(
        "--from-graph", type=Path, help="reuse a full capture without calling a server"
    )
    parser.add_argument(
        "--graph",
        type=Path,
        help="Offline graph. Use --removed-ids to retain all token positions for replay.",
    )
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            capture(
                args.source,
                args.port,
                args.graph,
                args.removed_ids,
                args.extra_samples,
                args.from_graph,
            ),
            separators=(",", ":"),
        )
        + "\n"
    )
