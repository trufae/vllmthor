"""Validate actual SM110 cubins via libcuda when CUDA PyTorch is unavailable.

Requires CPU PyTorch and Triton; bypasses Docker, never changes device settings.
This checks kernels and raw CUDA graph replay, not vLLM integration.
"""

import ctypes as C
import ctypes.util
from pathlib import Path
import random
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget

from inkling_kernels import alignment
from inkling_kernels.gemv_q8 import _gemv_q8_kernel, _config, quantize_rows


class Driver:
    def __init__(self):
        self.cuda = C.CDLL(C.util.find_library("cuda") or "libcuda.so.1")
        self.modules = []
        self.allocations = []
        signatures = {
            "cuInit": [C.c_uint],
            "cuDevicePrimaryCtxRetain": [C.POINTER(C.c_void_p), C.c_int],
            "cuCtxSetCurrent": [C.c_void_p],
            "cuStreamCreate": [C.POINTER(C.c_void_p), C.c_uint],
            "cuStreamDestroy_v2": [C.c_void_p],
            "cuStreamBeginCapture_v2": [C.c_void_p, C.c_int],
            "cuStreamEndCapture": [C.c_void_p, C.POINTER(C.c_void_p)],
            "cuGraphInstantiateWithFlags": [C.POINTER(C.c_void_p), C.c_void_p, C.c_uint64],
            "cuGraphLaunch": [C.c_void_p, C.c_void_p],
            "cuGraphExecDestroy": [C.c_void_p],
            "cuGraphDestroy": [C.c_void_p],
            "cuMemAlloc_v2": [C.POINTER(C.c_uint64), C.c_size_t],
            "cuMemFree_v2": [C.c_uint64],
            "cuMemcpyHtoD_v2": [C.c_uint64, C.c_void_p, C.c_size_t],
            "cuMemcpyDtoH_v2": [C.c_void_p, C.c_uint64, C.c_size_t],
            "cuModuleLoadData": [C.POINTER(C.c_void_p), C.c_void_p],
            "cuModuleGetFunction": [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p],
            "cuFuncSetAttribute": [C.c_void_p, C.c_int, C.c_int],
            "cuLaunchKernel": [C.c_void_p] + [C.c_uint] * 7 +
                              [C.c_void_p, C.POINTER(C.c_void_p), C.c_void_p],
            "cuCtxSynchronize": [],
            "cuModuleUnload": [C.c_void_p],
            "cuDevicePrimaryCtxRelease_v2": [C.c_int],
        }
        for name, types in signatures.items():
            getattr(self.cuda, name).argtypes = types
        self.call("cuInit", 0)
        context = C.c_void_p()
        self.call("cuDevicePrimaryCtxRetain", C.byref(context), 0)
        self.call("cuCtxSetCurrent", context)
        self.stream = C.c_void_p()
        self.call("cuStreamCreate", C.byref(self.stream), 1)

    def call(self, name, *args):
        result = getattr(self.cuda, name)(*args)
        if result:
            raise RuntimeError(f"{name} failed with CUDA driver error {result}")

    def put(self, tensor):
        tensor = tensor.contiguous()
        pointer = C.c_uint64()
        size = tensor.numel() * tensor.element_size()
        self.call("cuMemAlloc_v2", C.byref(pointer), size + 128)
        guard = C.create_string_buffer(b"\xa5" * 64)
        self.call("cuMemcpyHtoD_v2", pointer.value, guard, 64)
        self.call("cuMemcpyHtoD_v2", pointer.value + 64, tensor.data_ptr(), size)
        self.call("cuMemcpyHtoD_v2", pointer.value + 64 + size, guard, 64)
        self.allocations.append((pointer.value, size))
        return C.c_uint64(pointer.value + 64)

    def get(self, pointer, tensor):
        self.call("cuCtxSynchronize")
        self.call("cuMemcpyDtoH_v2", tensor.data_ptr(), pointer, tensor.numel() * tensor.element_size())
        return tensor

    def clear(self):
        self.call("cuCtxSynchronize")
        for pointer, size in self.allocations:
            for offset in (0, size + 64):
                guard = C.create_string_buffer(64)
                self.call("cuMemcpyDtoH_v2", guard, pointer + offset, 64)
                assert guard.raw == b"\xa5" * 64, "Kernel wrote outside its buffer"
            self.call("cuMemFree_v2", pointer)
        self.allocations.clear()

    def kernel(self, fn, signature, constants, warps=4):
        compiled = triton.compile(ASTSource(fn, signature, constants),
                                  target=GPUTarget("cuda", 110, 32),
                                  options={"num_warps": warps})
        assert compiled.metadata.global_scratch_size == 0
        assert compiled.metadata.profile_scratch_size == 0
        module = C.c_void_p()
        data = C.create_string_buffer(compiled.asm["cubin"])
        self.call("cuModuleLoadData", C.byref(module), data)
        self.modules.append(module)
        function = C.c_void_p()
        self.call("cuModuleGetFunction", C.byref(function), module, compiled.metadata.name.encode())
        shared = compiled.metadata.shared
        if shared > 48 * 1024:
            self.call("cuFuncSetAttribute", function, 8, shared)

        def launch(grid, values):
            # Triton appends global/profile scratch pointers to the ABI.
            params = [*values, C.c_uint64(0), C.c_uint64(0)]
            args = (C.c_void_p * len(params))(*[C.addressof(p) for p in params])
            self.call("cuLaunchKernel", function, *grid, warps * 32, 1, 1,
                      shared, self.stream, args, None)
        return launch

    def close(self):
        self.clear()
        for module in self.modules:
            self.call("cuModuleUnload", module)
        self.call("cuStreamDestroy_v2", self.stream)
        self.call("cuDevicePrimaryCtxRelease_v2", 0)


def main():
    driver = Driver()
    reference = runpy.run_path(str(ROOT / "inkling-thor.py"))["thor_moe_align_block_size"]
    rng = random.Random(110)
    torch.set_num_threads(1)
    torch.manual_seed(110)
    try:
        cases = [(n, e, b, None) for n in (1, 8, 64, 255, 256, 257, 1024, 16384)
                 for e, b in ((1, 1), (17, 16), (128, 64))]
        cases += [(257, 128, 64, fill) for fill in (-2, -1, 0, 127, 128)]
        for n, e, b, fill in cases:
            ids = torch.tensor([rng.randrange(-2, e + 2) for _ in range(n)], dtype=torch.int32)
            if fill is not None:
                ids.fill_(fill)
            expected = reference(ids, b, e, True)
            rows, experts, total = [torch.empty_like(t) for t in expected]
            capacity = rows.numel()
            chunks = triton.cdiv(n, 256)
            ids_d, ranks_d = driver.put(ids), driver.put(torch.empty(n, dtype=torch.int32))
            counts_d = driver.put(torch.empty(chunks, e, dtype=torch.int32))
            rows_d, experts_d, total_d = [driver.put(t) for t in (rows, experts, total)]
            count = driver.kernel(alignment._count_routes,
                                  dict.fromkeys(("Ids", "Ranks", "Counts", "Rows", "Experts"), "*i32"),
                                  dict(N=n, E=e, BLOCK=b, CAPACITY=capacity, CHUNK=256,
                                       CHUNKS=chunks, INIT=triton.next_power_of_2(triton.cdiv(capacity, e * chunks))))
            count((e, chunks, 1), [ids_d, ranks_d, counts_d, rows_d, experts_d])
            if chunks == 1:
                finish = driver.kernel(alignment._finish_decode,
                                       dict.fromkeys(("Ids", "Ranks", "Counts", "Rows", "Experts", "Total"), "*i32"),
                                       dict(N=n, E=e, BLOCK=b, EP=triton.next_power_of_2(e), RP=triton.next_power_of_2(n)))
                finish((1, 1, 1), [ids_d, ranks_d, counts_d, rows_d, experts_d, total_d])
            else:
                offsets_d = driver.put(torch.empty(chunks, e, dtype=torch.int32))
                prefix = driver.kernel(alignment._prefix_chunks,
                                       dict.fromkeys(("Counts", "Offsets", "Total"), "*i32"),
                                       dict(E=e, CHUNKS=chunks, EP=triton.next_power_of_2(e),
                                            CP=triton.next_power_of_2(chunks), BLOCK=b), 8)
                prefix((1, 1, 1), [counts_d, offsets_d, total_d])
                scatter = driver.kernel(alignment._scatter_routes,
                                        dict.fromkeys(("Ids", "Ranks", "Offsets", "Rows", "Experts"), "*i32"),
                                        dict(N=n, E=e, BLOCK=b, CHUNK=256))
                scatter((chunks, 1, 1), [ids_d, ranks_d, offsets_d, rows_d, experts_d])
            for pointer, actual, want in zip((rows_d, experts_d, total_d), (rows, experts, total), expected):
                torch.testing.assert_close(driver.get(pointer, actual), want, atol=0, rtol=0)
            if e == 128 and n in (64, 257, 16384) and fill is None:
                graph, executable = C.c_void_p(), C.c_void_p()
                driver.call("cuStreamBeginCapture_v2", driver.stream, 0)
                count((e, chunks, 1), [ids_d, ranks_d, counts_d, rows_d, experts_d])
                if chunks == 1:
                    finish((1, 1, 1), [ids_d, ranks_d, counts_d, rows_d, experts_d, total_d])
                else:
                    prefix((1, 1, 1), [counts_d, offsets_d, total_d])
                    scatter((chunks, 1, 1), [ids_d, ranks_d, offsets_d, rows_d, experts_d])
                driver.call("cuStreamEndCapture", driver.stream, C.byref(graph))
                driver.call("cuGraphInstantiateWithFlags", C.byref(executable), graph, 0)
                try:
                    for new_expert in (-1, 0, 127, 128):
                        ids.fill_(new_expert)
                        driver.call("cuMemcpyHtoD_v2", ids_d, ids.data_ptr(), n * 4)
                        driver.call("cuGraphLaunch", executable, driver.stream)
                        expected = reference(ids, b, e, True)
                        for pointer, actual, want in zip((rows_d, experts_d, total_d), (rows, experts, total), expected):
                            torch.testing.assert_close(driver.get(pointer, actual), want, atol=0, rtol=0)
                finally:
                    driver.call("cuGraphExecDestroy", executable)
                    driver.call("cuGraphDestroy", graph)
                print(f"PASS GPU routing CUDA graph replay n={n}, changed routes", flush=True)
            driver.clear()
            print(f"PASS GPU routing n={n} experts={e} block={b} fill={fill}", flush=True)

        for m, n, k in ((1, 257, 256), (8, 201024, 256), (8, 4096, 2304),
                         (32, 513, 256), (64, 257, 256)):
            weight = torch.randn(n, k, dtype=torch.bfloat16) * 0.01
            q, scale = quantize_rows(weight, "int8")
            x = torch.randn(m, k, dtype=torch.bfloat16)
            for has_bias in (False, True):
                bias = torch.randn(n, dtype=torch.bfloat16)
                actual = torch.empty(m, n, dtype=torch.bfloat16)
                expected = (x.float() @ q.float().T) * scale
                if has_bias:
                    expected += bias.float()
                mp = 16 if m <= 16 else 32 if m <= 32 else 64
                bn, bk, warps, _ = _config(n, k)
                if mp > 16:
                    bn, bk = 32, min(bk, 256)
                kernel = driver.kernel(_gemv_q8_kernel,
                                       {"X": "*bf16", "W": "*i8", "S": "*fp32", "B": "*bf16", "Y": "*bf16",
                                        **dict.fromkeys(("M", "N", "K", "SX", "SW", "SY"), "i32")},
                                       dict(HAS_BIAS=has_bias, BN=bn, BK=bk, MP=mp), warps)
                pointers = [driver.put(t) for t in (x, q, scale, bias, actual)]
                kernel((triton.cdiv(n, bn), triton.cdiv(m, mp), 1),
                       [*pointers, *[C.c_int(v) for v in (m, n, k, k, k, n)]])
                torch.testing.assert_close(driver.get(pointers[-1], actual), expected.bfloat16(),
                                           atol=0.0078125, rtol=0.01)
                driver.clear()
            print(f"PASS GPU INT8 projection m={m} n={n} k={k}, bias on/off", flush=True)
        print(f"{len(cases)} routing cases and 10 INT8 projections passed on the GPU.")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
