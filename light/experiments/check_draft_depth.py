"""Compare shorter Markov prefixes to native seven-step sampling on synthetic draft tensors."""

import _light_path

import argparse
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.models.inkling2.nvidia.dspark import Inkling2MarkovHead
from vllm.models.inkling2.nvidia.ops.gemv_q8 import gemv_q8
from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator

from check_selection import stock, time_graphs
from experiments.runtime.draft_depth import sample_prefix


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(61)
    device, dtype = "cuda", torch.bfloat16
    width, rank, vocab = 2304, 256, 32768

    def normal(*shape):
        return torch.randn(shape, device=device, dtype=dtype)

    def q8(columns):
        return (torch.randint(-127, 128, (vocab, columns), device=device, dtype=torch.int8),
                torch.full((vocab,), 0.0002, device=device, dtype=torch.float32))

    fold = q8(rank)
    head = SimpleNamespace(markov_rank=rank, fold_q8=fold, fold_weight=fold[0], fold_bias=normal(vocab),
                           rnn_bias=normal(3 * rank).float(),
                           rnn_proj=SimpleNamespace(weight=normal(3 * rank, 2 * rank + 2 * width) * 0.01),
                           markov_w1=torch.nn.Embedding.from_pretrained(normal(vocab, rank)))
    head.context = partial(Inkling2MarkovHead.context, head)
    output_weight = q8(width)
    ids = torch.randperm(vocab, device=device)
    model = SimpleNamespace(config=SimpleNamespace(markov_rank=rank), model=SimpleNamespace(markov_head=head),
                            markov_step=partial(Inkling2MarkovHead.step, head),
                            compute_base_logits=lambda x: gemv_q8(x, *output_weight),
                            markov_argmax=lambda a, b: stock(a, b, ids))
    rows = torch.arange(16, device=device).view(2, 8)
    indices = rows[:, 1:].flatten()
    hidden = normal(16, width)
    spec = SimpleNamespace(model=model, sample_indices=indices, num_speculative_steps=7,
                           sample_idx_mapping=torch.zeros_like(indices), sample_pos=indices,
                           input_buffers=SimpleNamespace(input_ids=torch.randint(vocab, (16,), device=device)),
                           _anchor_idx=rows[:, 0], f_rnn=normal(2, width), draft_logits=None)
    checked = {4: 0, 6: 0}
    for batch in (2, 1):
        buffers = {}
        graphs = {}
        for depth in (7, 4, 6):
            spec.draft_tokens = buffers[depth] = torch.full((batch, 7), -1, device=device)
            run = (partial(Inkling2DSparkSpeculator._sample_sequential, spec, batch, hidden) if depth == 7
                   else partial(sample_prefix, spec, depth, batch, hidden))
            run()
            graph = graphs[depth] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
        for _ in range(32):
            hidden.normal_()
            spec.f_rnn.normal_()
            spec.input_buffers.input_ids.random_(vocab)
            for graph in graphs.values():
                graph.replay()
            for depth in checked:
                torch.testing.assert_close(buffers[depth][:, :depth], buffers[7][:, :depth])
                assert torch.all(buffers[depth][:, depth:] == -1)
                checked[depth] += depth * batch
    spec.draft_tokens = buffers[7]
    operations = {"7": partial(Inkling2DSparkSpeculator._sample_sequential, spec, 1, hidden)}
    for depth in checked:
        operations[str(depth)] = partial(sample_prefix, spec, depth, 1, hidden)
    times = time_graphs(operations, copies=4, samples=21)
    args.output.write_text(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                                           prefix_ids_checked=checked, markov_head=times), indent=2) + "\n")


if __name__ == "__main__":
    main()
