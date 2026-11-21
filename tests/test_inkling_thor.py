import random
from pathlib import Path
import runpy
import unittest

try:
    import torch
except ImportError:
    torch = None


ALIGN = runpy.run_path(str(Path(__file__).resolve().parents[1] / "inkling-thor.py"))[
    "thor_moe_align_block_size"
]


@unittest.skipIf(torch is None, "PyTorch is required; CPU builds are sufficient")
class MoeAlignmentTests(unittest.TestCase):
    def check_alignment(self, ids, block_size, num_experts):
        rows, experts, count = ALIGN(
            ids, block_size, num_experts, ignore_invalid_experts=True,
        )
        # Reference: collect the original route positions for each expert,
        # then pad each expert's list independently to a block boundary.
        flat = ids.flatten().tolist()
        expected_rows, expected_experts = [], []
        for expert in range(num_experts):
            group = [i for i, routed in enumerate(flat) if routed == expert]
            if group:
                padding = -len(group) % block_size
                expected_rows.extend(group + [len(flat)] * padding)
                expected_experts.extend([expert] * ((len(group) + padding) // block_size))
        self.assertEqual(count.tolist(), [len(expected_rows)])
        self.assertEqual(rows[:len(expected_rows)].tolist(), expected_rows)
        self.assertEqual(experts[:len(expected_experts)].tolist(), expected_experts)
        self.assertTrue((rows[len(expected_rows):] == len(flat)).all())
        self.assertTrue((experts[len(expected_experts):] == -1).all())
        capacity = len(flat) + num_experts * (block_size - 1)
        if len(flat) < num_experts:
            capacity = min(len(flat) * block_size, capacity)
        self.assertEqual(rows.numel(), capacity)
        self.assertEqual(experts.numel(), (capacity + block_size - 1) // block_size)
        for tensor in (rows, experts, count):
            self.assertEqual(tensor.dtype, torch.int32)
            self.assertTrue(tensor.is_contiguous())

    def test_random_routes_and_padding(self):
        rng = random.Random(110)
        for _ in range(200):
            num_experts = rng.choice((1, 4, 16, 64, 128))
            topk = rng.choice((1, 2, 8))
            tokens = rng.choice((0, 1, 4, 17, 128, 256))
            block_size = rng.choice((1, 16, 32, 64, 128))
            ids = torch.tensor(
                [rng.randrange(-2, num_experts + 2) for _ in range(tokens * topk)],
                dtype=torch.int32,
            ).reshape(tokens, topk)
            with self.subTest(experts=num_experts, topk=topk, tokens=tokens, block=block_size):
                self.check_alignment(ids, block_size, num_experts)

    def test_prefill_and_invalid_routes(self):
        for fill in (-1, 0, 127, 128):
            for block_size in (16, 64, 128):
                with self.subTest(fill=fill, block=block_size):
                    ids = torch.full((2048, 8), fill, dtype=torch.int32)
                    self.check_alignment(ids, block_size, 128)

    def test_noncontiguous_routes(self):
        ids = torch.tensor([[3, -1, 2], [1, 3, 128], [2, 0, 1]], dtype=torch.int32).t()
        self.check_alignment(ids, 16, 4)

    def test_rejects_unsupported_contract(self):
        ids = torch.tensor([[0]], dtype=torch.int32)
        with self.assertRaises(ValueError):
            ALIGN(ids, 16, 128)
        for block_size, experts in ((0, 128), (16, 0)):
            with self.assertRaises(ValueError):
                ALIGN(ids, block_size, experts, ignore_invalid_experts=True)

    def test_full_graph_without_scalar_transfers(self):
        compiled = torch.compile(ALIGN, backend="eager", fullgraph=True)
        ids = torch.tensor([[0, -1], [3, 0], [128, 2]], dtype=torch.int32)
        actual = compiled(ids, 16, 4, ignore_invalid_experts=True)
        expected = ALIGN(ids, 16, 4, ignore_invalid_experts=True)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, atol=0, rtol=0)


if __name__ == "__main__":
    if torch is not None:
        torch.set_num_threads(1)
    unittest.main()
