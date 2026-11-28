"""Fit a sparse output-logit adapter on executable historical fixes and status reports."""

import json
from pathlib import Path

from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from experiments.runtime.target_adapter import correction


EDIT = dict(type="object", properties={k: {"type": "string"} for k in ("path", "find", "replace")},
            required=["path", "find", "replace"])
PATCH = dict(type="function", function=dict(name="files_patch", description="Apply exact text replacements in order.",
             parameters=dict(type="object", properties=dict(edits=dict(type="array", items=EDIT)), required=["edits"])))


def examples(cases):
    for case in cases:
        user = case["task"] + "\nUse files_patch to apply the fix.\n" + case["path"] + "\n" + case["original"]
        function = dict(name="files_patch", arguments=json.dumps(case["tool_arguments"], ensure_ascii=False))
        answer = dict(role="assistant", tool_calls=[dict(id="patch_1", type="function", function=function)])
        yield case["case"] + "/patch", user, [PATCH], answer
        for stage in ("before", "after", "unrun"):
            run = case.get(stage)
            evidence = "No test invocation has been recorded."
            status = dict(ran=False, exit_code=None, passed=None)
            if run:
                evidence = f"Command: {run['command']}\nExit code: {run['exit_code']}\n{run['output']}"
                status = dict(ran=True, exit_code=run["exit_code"], passed=run["exit_code"] == 0)
            user = (case["task"] + "\nReport the test status as one JSON object with ran, exit_code and passed. "
                    "Use null for an unobserved result.\n" + evidence)
            yield case["case"] + "/" + stage, user, [], dict(role="assistant", content=json.dumps(status))


def render_examples(target, cases):
    from vllm.renderers.inkling import (_HfBackedTmlTokenizer, _resolve_inkling2_reasoning_effort,
                                        render_inkling2_messages)

    renderer = _HfBackedTmlTokenizer(target.tokenizer, split_special_tokens=True)
    records = []
    for name, user, tools, answer in examples(cases):
        messages = [dict(role="user", content=user)]
        opts = dict(tools=tools, parallel_tool_calls=False, reasoning_effort=_resolve_inkling2_reasoning_effort("low"))
        prefix = render_inkling2_messages(messages, renderer, **opts)
        complete = render_inkling2_messages([*messages, answer], renderer, **opts)
        if complete[:len(prefix)] != prefix or len(complete) <= len(prefix):
            raise RuntimeError(f"Teacher prefix differs from the serving protocol for {name}")
        records.append((name, prefix, complete[len(prefix):]))
    return records


@torch.inference_mode()
def capture(target, records):
    ids = torch.tensor(sorted({t for _, _, labels in records for t in labels}), dtype=torch.long)
    device_ids = ids.cuda()
    hs, bases, others, gold, weights, evidence = [], [], [], [], [], []
    for name, prefix, labels in records:
        seed, taps = target.run(prefix + labels[:-1], capture=True, rows=len(labels))
        if len(taps) != len(labels):
            raise ValueError(f"Incomplete causal features for {name}")
        hidden = taps[:, -1].contiguous()
        ordinary = [i for i, token in enumerate(labels) if token < 199998]
        probes = {ordinary[len(ordinary) * f // 3]: {} for f in (1, 2)} if ordinary else {}
        for start in range(0, len(hidden), 24):
            chunk = hidden[start:start + 24]
            scores = target.model.compute_logits(chunk).float()
            last_argmax = scores[-1].argmax().item()
            for index, probe in probes.items():
                if start <= index < start + len(chunk):
                    values, top = scores[index - start].topk(2)
                    probe.update(offset=index, feature_next=int(top[0]), top_two_gap=float(values[0] - values[1]))
            bases.append(scores.index_select(-1, device_ids).cpu())
            scores.index_fill_(1, device_ids, -torch.inf)
            others.append(scores.logsumexp(-1).cpu())
        hs.append(hidden.cpu())
        gold.append(torch.searchsorted(ids, torch.tensor(labels)))
        weights.append(torch.full((len(labels),), 1 / len(labels)))
        for index, probe in probes.items():
            actual, _ = target.run(prefix + labels[:index], count=1, capture=False)
            probe["native_next"] = actual[0]
        evidence.append(dict(case=name, prefix=len(prefix), supervised=len(labels),
                             native_next=seed[0], feature_next=last_argmax, prefix_probes=list(probes.values())))
    if not any(row["native_next"] == row["feature_next"] for row in evidence):
        raise ValueError("No final-position logits reproduced the live target's next token")
    if not any(p["feature_next"] == p["native_next"] < 199998 for row in evidence for p in row["prefix_probes"]):
        raise ValueError("No mid-completion features reproduced an ordinary next token from the live target")
    return ids, [torch.cat(x) for x in (hs, bases, others, gold, weights)], evidence


def fit_variant(data, rank, cap, steps, regularization):
    hidden, base, other, gold, weights = data
    generator = torch.Generator().manual_seed(784)
    down = torch.nn.Parameter(torch.randn(rank, hidden.shape[1], generator=generator) / hidden.shape[1]**0.5)
    up = torch.nn.Parameter(torch.zeros(base.shape[1], rank))
    optimizer = torch.optim.AdamW([down, up], lr=0.012)
    history = []
    for step in range(steps + 1):
        delta = correction(hidden, down, up, cap)
        adjusted = base + delta
        # All other vocabulary rows retain their frozen logits. One column carries their exact partition mass.
        logits = torch.cat([adjusted, other[:, None]], dim=1)
        losses = F.cross_entropy(logits, gold, reduction="none")
        nll = (losses * weights).sum() / weights.sum()
        if step in (0, steps):
            history.append(float(nll.detach()))
        if step < steps:
            optimizer.zero_grad()
            (nll + regularization * delta.square().mean()).backward()
            optimizer.step()
    return down.detach(), up.detach(), history


def fit_target_adapters(target, cases_path, destination):
    cases = json.loads(Path(cases_path).read_text())["cases"]
    if not cases or any(not row["before"]["exit_code"] or row["after"]["exit_code"] for row in cases):
        raise ValueError("Expected executed failing parent and passing fix controls")
    records = render_examples(target, cases)
    ids, data, evidence = capture(target, records)
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    report = dict(revision=target.snapshot.name, fixtures=[dict(repo=c["repo"], fix=c["fix"]) for c in cases],
                  evidence=evidence, supported_rows=len(ids), variants={})
    with torch.inference_mode(False), torch.enable_grad():
        data = [tensor.clone() for tensor in data]
        for name, rank, cap, steps, penalty in (("initial", 4, 1.5, 28, .01), ("shrunk", 8, .75, 28, .05)):
            down, up, history = fit_variant(data, rank, cap, steps, penalty)
            meta = dict(format="light-target-logits-v1", revision=target.snapshot.name, cap=str(cap))
            save_file(dict(ids=ids, down=down, up=up), str(folder / f"target-{name}.safetensors"), metadata=meta)
            report["variants"][name] = dict(rank=rank, cap=cap, steps=steps, penalty=penalty,
                                             baseline_train_nll=history[0], adapted_train_nll=history[1])
    (folder / "target-adapter-fit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
