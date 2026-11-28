"""Fit a small DSpark candidate reranker and select its strength on a separate repository."""

import argparse
import gzip
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F


def tensors(cases):
    rows = []
    for case in cases:
        if not case["complete"]:
            raise ValueError(f"Incomplete teacher trace for {case['path']}")
        for trace in case["traces"]:
            for row in trace["rows"]:
                pos = row["position"]
                if (pos < 1 or trace["tokens"][pos] != row["gold"] or trace["tokens"][pos-1] != row["previous"]
                        or row["stock"] not in row["candidates"] or len(row["candidates"]) != 8):
                    raise ValueError("Inconsistent teacher labels")
                rows.append(row)
    if not rows:
        raise ValueError("Empty split")
    return {key:torch.tensor([r[key] for r in rows]) for key in ("previous","depth","candidates","scores","gold","stock")}


class Reranker(nn.Module):
    def __init__(self, buckets, rank):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(buckets))
        self.context = nn.Parameter(torch.randn(buckets,rank) * .025)
        self.token = nn.Parameter(torch.randn(buckets,rank) * .025)
        self.depth = nn.Parameter(torch.zeros(7,rank))

    def forward(self, data):
        n = len(self.bias)
        idx = data["candidates"] % n
        context = self.context[data["previous"] % n] + self.depth[data["depth"]]
        return self.bias[idx] + (self.token[idx] * context[:,None]).sum(-1)


@torch.no_grad()
def evaluate(model, data, strength):
    ids, stock, gold = data["candidates"], data["stock"], data["gold"]
    scores = data["scores"].float() + strength * model(data)
    winner = ids.gather(1, scores.argmax(1,keepdim=True))[:,0]
    stock_score = torch.where(ids == stock[:,None],scores,-torch.inf).amax(1)
    winner = torch.where(stock_score == scores.amax(1),stock,winner)
    return dict(total=len(gold), reachable=(ids==gold[:,None]).any(1).sum().item(),
                correct=(winner==gold).sum().item(), stock_correct=(stock==gold).sum().item(),
                changed=(winner!=stock).sum().item(),
                improved=((winner==gold)&(stock!=gold)).sum().item(), harmed=((winner!=gold)&(stock==gold)).sum().item(),
                correct_by_depth=[((data["depth"]==i)&(winner==gold)).sum().item() for i in range(7)])


@torch.no_grad()
def probe_rows(model, tune, strength):
    """Keep one ordinary and one changed decision per depth where available."""
    correction = model(tune)
    scores = tune["scores"].float() + strength * correction
    stock = tune["stock"][:, None]
    changed = torch.where(tune["candidates"] == stock, scores, -torch.inf).amax(1) < scores.amax(1)
    rows = []
    for depth in range(7):
        for differs in (False, True):
            matches = torch.where((tune["depth"] == depth) & (changed == differs))[0]
            if len(matches):
                i = matches[0].item()
                rows.append({**{k: tune[k][i].tolist() for k in ("depth", "previous", "stock", "candidates", "scores")},
                             "correction": correction[i].tolist()})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--buckets", type=int, choices=(256,512,1024), default=512)
    p.add_argument("--rank", type=int, choices=(4,8,16), default=8)
    args=p.parse_args()
    started=time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(1338)
    with gzip.open(args.corpus,"rt") as f:
        corpus=json.load(f)
    groups={s:[c for c in corpus["cases"] if c["split"]==s] for s in ("train","tune")}
    repos={s:sorted({c["repo"] for c in cs}) for s,cs in groups.items()}
    if set(repos["train"]) & set(repos["tune"]):
        raise ValueError("Repository split overlaps")
    data,tune=(tensors(groups[s]) for s in ("train","tune"))
    model=Reranker(args.buckets,args.rank)
    reachable=(data["candidates"]==data["gold"][:,None]).any(1)
    train={k:v[reachable] for k,v in data.items()}
    labels=(train["candidates"]==train["gold"][:,None]).long().argmax(1)
    opt=torch.optim.AdamW(model.parameters(),lr=.025,weight_decay=.10)
    grid=[]
    selected=None
    for epoch in range(1,13):
        for batch in torch.randperm(len(labels)).split(256):
            mini={k:v[batch] for k,v in train.items()}
            loss=F.cross_entropy(mini["scores"]+model(mini),labels[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch in (2,6,12):
            for strength in (.25,.5,1.0):
                score=evaluate(model,tune,strength)
                grid.append(dict(epoch=epoch,strength=strength,**score))
                key=(score["correct"],-score["changed"],-epoch,-strength)
                if selected is None or key>selected[0]:
                    selected=(key,{k:v.detach().clone() for k,v in model.state_dict().items()},epoch,strength)
    _,weights,epoch,strength=selected
    model.load_state_dict(weights)
    report=dict(repositories=repos,revisions=corpus["revisions"],cases={s:len(c) for s,c in groups.items()},
                buckets=args.buckets,rank=args.rank,grid=grid,epoch=epoch,strength=strength,
                train=evaluate(model,data,strength),tune=evaluate(model,tune,strength))
    report["tuning_cases"] = [dict(index=c["index"], path=c["path"], **evaluate(model, tensors([c]), strength))
                              for c in groups["tune"]]
    args.weights.write_text(json.dumps(dict(format="inkling-code-reranker-v1",training_repos=repos["train"],
        revision=corpus["health"]["revision"], probe=probe_rows(model,tune,strength),
        weights={k:v.tolist() for k,v in weights.items()}),separators=(",",":"))+"\n")
    report["fit_and_weight_write_s"] = round(time.perf_counter() - started, 4)
    report["weights_bytes"] = args.weights.stat().st_size
    args.report.write_text(json.dumps(report,indent=2)+"\n")
    print("Tuning-repository agreement",report["tune"],flush=True)


if __name__=="__main__":
    main()
