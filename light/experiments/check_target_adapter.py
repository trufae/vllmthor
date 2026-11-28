"""Check native training-example tokenization, bounded corrections and exact full-vocabulary loss on CPU."""

import _light_path

import argparse
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from safetensors.torch import save_file
from transformers import AutoTokenizer
import torch
import torch.nn.functional as F

from experiments.runtime.fit_target_adapter import fit_variant, render_examples
from experiments.runtime.target_adapter import correction, install_target_adapter, load_adapter


def check(snapshot, cases):
    from vllm.models.inkling2.nvidia.model import Inkling2ForConditionalGeneration

    signature = inspect.signature(Inkling2ForConditionalGeneration.__init__)
    with install_target_adapter("unused", snapshot.name):
        installed = inspect.signature(Inkling2ForConditionalGeneration.__init__)
        if installed != signature or not {"vllm_config", "prefix"} <= installed.parameters.keys():
            raise ValueError("vLLM cannot discover the model constructor configuration")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    rows = render_examples(SimpleNamespace(tokenizer=tokenizer), cases)
    torch.manual_seed(27)
    hidden, full = torch.randn(20, 12), torch.randn(20, 20)
    ids = torch.tensor([0, 1, 5, 11, 18])
    labels = torch.randint(0, len(ids), (len(hidden),))
    other = full.clone().index_fill_(1, ids, -torch.inf).logsumexp(-1)
    data = [hidden, full[:, ids], other, labels, torch.ones(len(hidden))]
    down, up, losses = fit_variant(data, 4, 1.5, 28, .01)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "weights.safetensors"
        save_file(dict(ids=ids, down=down, up=up), str(path),
                  metadata=dict(format="light-target-logits-v1", revision=snapshot.name, cap="1.5"))
        indices, down, up, info = load_adapter(path, snapshot.name, 12, 20, "cpu")
    delta = correction(hidden, down, up, info["cap"])
    adjusted = full.clone().index_add_(-1, indices, delta)
    error = abs(F.cross_entropy(adjusted, ids[labels]).item() - losses[-1])
    if error >= 2e-6 or losses[-1] >= losses[0] or delta.abs().max().item() > info["cap"]:
        raise RuntimeError("Target adapter full-vocabulary reference check failed")
    return dict(test="CPU renderer and synthetic likelihood equivalence", revision=snapshot.name,
                rendered={name: dict(prefix=len(prefix), supervised=len(gold)) for name, prefix, gold in rows},
                maximum_absolute_shift=delta.abs().max().item(), full_vocabulary_cross_entropy_error=error,
                synthetic_initial_loss=losses[0], synthetic_final_loss=losses[-1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cases", type=Path, default=Path(__file__).parent / "results/target-adapter-controls.json")
    p.add_argument("--hub", type=Path,
                   default=Path("/root/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini"))
    args = p.parse_args()
    snapshot = args.hub / "snapshots" / (args.hub / "refs/main").read_text().strip()
    result = check(snapshot, json.loads(args.cases.read_text())["cases"])
    args.output.write_text(json.dumps(result, indent=2) + "\n")
