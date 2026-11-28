#!/usr/bin/env python3
"""Fit a text specialist with LoRA and export a standalone Transformers checkpoint."""

import argparse
import hashlib
import os
import random
import tempfile
from pathlib import Path

from router import DEFAULT_STATE, specialist_input
from store import Store, digest
from workflow import load, write


def render(tokenizer, messages, answer):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    whole = tokenizer.apply_chat_template([*messages, answer], tokenize=False, add_generation_prompt=False)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    ids = tokenizer.encode(whole, add_special_tokens=False)
    if ids[:len(prompt_ids)] != prompt_ids or len(ids) <= len(prompt_ids):
        raise ValueError("The model's chat template does not preserve the assistant generation prefix")
    return ids, [-100] * len(prompt_ids) + ids[len(prompt_ids):]


def artifact(path):
    files = []
    for file in sorted(path.iterdir()):
        if file.is_file():
            with file.open("rb") as stream:
                files.append([file.name, hashlib.file_digest(stream, "sha256").hexdigest()])
    return digest(files)


def train(args, snapshot, output):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if snapshot["format"] != "light-learn-examples-v1":
        raise ValueError("Expected the reviewed dataset exported by router.sh")
    if output.exists():
        raise ValueError("Choose a new output directory for this candidate")
    if not Path(args.base).is_dir() and not args.revision:
        raise ValueError("Supply a pinned --revision for a model ID, or a local checkpoint directory")

    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.base, revision=args.revision)
    if not tokenizer.chat_template:
        raise ValueError("The base checkpoint needs a chat template")
    samples, skipped = [], []
    for example in snapshot["examples"]:
        request, answer = example["request"], example["answer"]
        if (not specialist_input(request) or answer.get("tool_calls")
                or not isinstance(answer.get("content"), str) or not answer["content"].strip()):
            skipped.append(dict(id=example["id"], reason="outside the textual pilot"))
            continue
        ids, labels = render(tokenizer, request["messages"], answer)
        if len(ids) > args.max_length:
            skipped.append(dict(id=example["id"], reason="over the training token limit"))
            continue
        samples.append((example, ids, labels))
    if len(samples) < args.min_examples:
        if args.command == "next":
            print(f"{len(samples)} eligible examples. Waiting for {args.min_examples}.")
            return
        raise ValueError(f"Need at least {args.min_examples} eligible reviewed text examples")

    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    base = AutoModelForCausalLM.from_pretrained(args.base, revision=args.revision, torch_dtype=dtype).to(args.device)
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=args.rank,
                                          lora_alpha=2 * args.rank, target_modules="all-linear"))
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    rng = random.Random(args.seed)
    losses = []
    for epoch in range(args.epochs):
        order = list(range(len(samples)))
        rng.shuffle(order)
        loss_sum = 0.0
        for index in order:
            _, tokens, target = samples[index]
            ids = torch.tensor([tokens], device=args.device)
            labels = torch.tensor([target], device=args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=ids, labels=labels, use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach().item()
        losses.append(loss_sum / len(order))
        print(f"Epoch {epoch + 1}/{args.epochs} loss {losses[-1]:.5f}", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".training-", dir=output.parent) as scratch:
        root = Path(scratch) / "candidate"
        checkpoint = root / "model"
        model.merge_and_unload(safe_merge=True).save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        used = [example for example, _, _ in samples]
        manifest = dict(format="light-learn-training-v1", domain=snapshot["domain"], artifact=artifact(checkpoint),
                        dataset_sha256=digest(snapshot), base=args.base, revision=args.revision,
                        groups=sorted({example["group"] for example in used}),
                        prompts=sorted({digest(example["request"]["messages"]) for example in used}),
                        examples=[example["id"] for example in used], skipped=skipped, epoch_loss=losses,
                        settings=dict(rank=args.rank, epochs=args.epochs, learning_rate=args.learning_rate,
                                      max_length=args.max_length, seed=args.seed, device=args.device))
        write(root / "manifest.json", manifest)
        if output.exists():
            raise ValueError("Candidate output directory already exists")
        root.rename(output)
    print(f"Candidate {manifest['artifact']} saved to {output}")


def options(command, min_examples):
    command.add_argument("--base", required=True)
    command.add_argument("--revision")
    command.add_argument("--device", default="cpu")
    command.add_argument("--threads", type=int, default=0)
    command.add_argument("--rank", type=int, default=8)
    command.add_argument("--epochs", type=int, default=2)
    command.add_argument("--learning-rate", type=float, default=0.0002)
    command.add_argument("--max-length", type=int, default=1024)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--min-examples", type=int, default=min_examples)


def next_candidate(args):
    snapshot = dict(format="light-learn-examples-v1", domain=args.domain,
                    examples=Store(args.state.expanduser()).examples(args.domain))
    if len(snapshot["examples"]) < args.min_examples:
        print(f"{len(snapshot['examples'])} confirmed examples. Waiting for {args.min_examples}.")
        return
    settings = {key: value for key, value in vars(args).items() if key not in ("root", "state", "command")}
    output = args.root / digest([snapshot, settings])
    if output.is_dir():
        print(f"Candidate already exists at {output}")
        return
    train(args, snapshot, output)


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit", help="Train on an exported set of approved examples")
    fit.add_argument("dataset", type=Path)
    fit.add_argument("output", type=Path)
    options(fit, min_examples=2)
    next_run = sub.add_parser("next", help="Train only when the store has enough examples and changed since the last fit")
    next_run.add_argument("domain")
    next_run.add_argument("root", type=Path)
    next_run.add_argument("--state", type=Path, default=os.environ.get("LEARN_STATE", DEFAULT_STATE))
    options(next_run, min_examples=25)
    args = cli.parse_args()
    if (min(args.rank, args.epochs, args.max_length) < 1 or args.min_examples < 2
            or args.learning_rate <= 0 or args.threads < 0):
        cli.error("Expected positive training limits, at least two examples and a nonnegative thread count")
    try:
        if args.command == "fit":
            train(args, load(args.dataset), args.output)
        else:
            next_candidate(args)
    except (ImportError, OSError, ValueError, KeyError) as error:
        cli.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
