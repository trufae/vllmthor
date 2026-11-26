"""Run inside the Inkling image: python3 -m unittest discover -s tests -v."""

import random
from pathlib import Path
import runpy
import unittest

try:
    import torch
except ImportError:
    torch = None

CUDA = torch is not None and torch.cuda.is_available()
ROOT = Path(__file__).resolve().parents[1]
REFERENCE = runpy.run_path(str(ROOT / "inkling-thor.py"))["thor_moe_align_block_size"]


@unittest.skipIf(torch is None, "PyTorch is required")
class DraftQuantizationTests(unittest.TestCase):
    def test_separate_copies_zero_rows_and_stable_addresses(self):
        from inkling_kernels.gemv_q8 import quantize_rows

        weight = torch.tensor([[0, 0, 0], [-1, 0, 1], [-0.5, 0, 0.5]], dtype=torch.bfloat16)
        original = weight.clone()
        q, scales = quantize_rows(weight, "int8")
        self.assertEqual(q.tolist(), [[0, 0, 0], [-127, 0, 127], [-127, 0, 127]])
        self.assertTrue(torch.isfinite(scales).all())
        pointers = (q.data_ptr(), scales.data_ptr())
        weight.mul_(0.5)
        q2, scales2 = quantize_rows(weight, "int8", (q, scales))
        self.assertEqual(pointers, (q2.data_ptr(), scales2.data_ptr()))
        torch.testing.assert_close(weight, original * 0.5, atol=0, rtol=0)
        torch.testing.assert_close(q2.float() * scales2[:, None], weight.float(), atol=1e-6, rtol=0)


@unittest.skipUnless(CUDA, "Run in the CUDA-enabled Inkling container")
class AlignmentCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from inkling_kernels.alignment import moe_align_block_size
        cls.align = staticmethod(moe_align_block_size)

    def compare(self, ids, block, experts):
        expected = REFERENCE(ids, block, experts, True)
        actual = self.align(ids, block, experts, True)
        for got, want in zip(actual, expected):
            self.assertEqual(got.dtype, torch.int32)
            self.assertTrue(got.is_contiguous())
            torch.testing.assert_close(got, want, atol=0, rtol=0)

    def test_routes_padding_and_chunk_boundaries(self):
        rng = random.Random(110)
        for _ in range(60):
            experts = rng.choice((1, 4, 17, 64, 128))
            block = rng.choice((1, 16, 32, 64, 128))
            count = rng.choice((0, 1, 8, 64, 255, 256, 257, 1024, 16384))
            ids = torch.tensor([rng.randrange(-2, experts + 2) for _ in range(count)],
                               device="cuda", dtype=torch.int32)
            with self.subTest(count=count, block=block, experts=experts):
                self.compare(ids, block, experts)

    def test_prefill_skew_invalid_and_noncontiguous(self):
        for value in (-2, -1, 0, 127, 128, 129):
            for count in (64, 257, 16384):
                self.compare(torch.full((count,), value, device="cuda", dtype=torch.int64), 64, 128)
        ids = torch.arange(96, device="cuda", dtype=torch.int32).reshape(12, 8).t() % 17
        self.compare(ids, 32, 17)

    def test_graph_replay_with_changed_routes(self):
        # Same captured addresses must accept new expert counts and padding.
        for count in (64, 257, 16384):
            ids = torch.arange(count, device="cuda", dtype=torch.int32) % 128
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.align(ids, 64, 128, True)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                actual = self.align(ids, 64, 128, True)
            for value in (-1, 0, 127, 128):
                ids.fill_(value)
                graph.replay()
                expected = REFERENCE(ids, 64, 128, True)
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got, want, atol=0, rtol=0)


@unittest.skipUnless(CUDA, "Run in the CUDA-enabled Inkling container")
class DraftInt8CudaTests(unittest.TestCase):
    def test_projection_shapes_strides_bias_and_refill(self):
        from inkling_kernels.gemv_q8 import gemv_q8, quantize_rows

        torch.manual_seed(110)
        # Cover LM-head, Markov-fold, small draft layers and concurrency.
        for m, n, k in ((1, 257, 256), (8, 201024, 256), (8, 4096, 2304),
                         (32, 513, 256), (64, 257, 256), (0, 257, 256)):
            with self.subTest(m=m, n=n, k=k):
                weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.01
                # Non-contiguous input and weight row strides are supported.
                x = torch.randn(m, k * 2, device="cuda", dtype=torch.bfloat16)[:, ::2]
                quantized = quantize_rows(weight, "int8")
                pointers = [t.data_ptr() for t in quantized]
                for refill in (False, True):
                    if refill:
                        weight.mul_(0.5)
                        quantized = quantize_rows(weight, "int8", quantized)
                        self.assertEqual(pointers, [t.data_ptr() for t in quantized])
                    q, scales = quantized
                    for bias in (None, torch.randn(n, device="cuda", dtype=torch.bfloat16)):
                        actual = gemv_q8(x, q, scales, bias=bias)
                        expected = (x.float() @ q.float().T) * scales
                        if bias is not None:
                            expected += bias.float()
                        torch.testing.assert_close(actual, expected.bfloat16(), atol=0.0078125, rtol=0.01)
                    self.assertTrue(torch.isfinite(scales).all())

    def test_zero_weights_and_graph_replay(self):
        from inkling_kernels.gemv_q8 import gemv_q8, quantize_rows

        weight = torch.zeros(257, 256, device="cuda", dtype=torch.bfloat16)
        q, scales = quantize_rows(weight, "int8")
        x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            gemv_q8(x, q, scales)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = gemv_q8(x, q, scales)
        weight.fill_(0.125)
        quantize_rows(weight, "int8", (q, scales))
        graph.replay()
        expected = (x.float() @ q.float().T * scales).bfloat16()
        torch.testing.assert_close(actual, expected, atol=0.0078125, rtol=0.01)


if __name__ == "__main__":
    unittest.main()
