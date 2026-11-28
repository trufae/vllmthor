"""Check routing order, padding and reuse on distinct inputs captured by one CUDA graph."""

import _light_path

import torch
from kernels.routes import align
from vllm.models.inkling2.nvidia.ops.thor_alignment import moe_align_block_size


@torch.inference_mode()
def main():
    torch.manual_seed(41)
    cases = 0
    for count, block, experts in [(1, 64, 128), (8, 64, 128), (64, 16, 128), (63, 7, 13),
                                  (8, 2, 1), (64, 1, 7), (65, 32, 256),
                                  (72, 64, 128), (80, 64, 128), (81, 64, 128)]:
        limit = 80 if count >= 72 else 64
        ids = torch.zeros(count, dtype=torch.int32, device="cuda")
        align(ids, block, experts, True, max_routes=limit)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = align(ids, block, experts, True, max_routes=limit)
        for pattern in range(5):
            if pattern < 3:
                ids.random_(-2, experts + 3)
            else:
                ids.fill_(-1 if pattern == 3 else 0)
            graph.replay()
            reference = moe_align_block_size(ids, block, experts, True)
            for actual, want in zip(result, reference):
                torch.testing.assert_close(actual, want, atol=0, rtol=0)
            cases += 1
    print(f"All expert IDs, row offsets, padding and totals matched in {cases} graph replays.")


if __name__ == "__main__":
    main()
