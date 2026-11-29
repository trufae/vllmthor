# ROUTE2 · Int64 expert IDs in small routing

**Classification** Correctness. **Scope** Light's small-route Triton kernel. [Kernel](../kernels/routes.py#L14)

At `f5b10dc2e28e9eb477894ab7f5d37cd11b51d426` the kernel narrowed int64 route IDs to int32 before checking their range. An otherwise invalid ID of `2**32` or `-(2**32)` became expert zero. With that ID and seven `-1` entries, the old kernel emitted eight padded rows. The correct total is zero.

The kernel now checks 64-bit IDs at full width. It converts valid IDs and the invalid-expert sentinel to int32 after the range check. Narrower integers still convert to int32 first so their dtype can hold the sentinel even for a large expert table. The sort still uses the original route position within each expert.

The CUDA regression checks the complete route, expert and total buffers against both the shared Triton path and the independent CPU reference. It covers 8 and 64 routes, positive and negative wrapping values, the signed int64 extremes, and experts 0, 127 and 128 in a 128-expert table. Both shapes passed four graph replays with changed input. Int8, int16 and int32 boundary checks also passed. The original eight-route case failed before the fix.

## Thor disassembly

The original and fixed specializations were built with Triton 3.7.1, 128 experts, eight rows per output block and four warps per CTA. Comparing the instruction text and operands from `nvdisasm -c` gave identical digests for both int32 specializations.

| Int32 shape | Instruction digest before and after |
| --- | --- |
| 8 routes | `00588e5e04cb7bde1337a5ae20b20410911cae79c8985fd606eebe24f5e38c22` |
| 64 routes | `767ba7dd59881bccc6e7da7721a1b7263327e17d8a72ba9b4f624a1dc419f2e8` |

The int64 builds now issue a full-width `LDG.E.64` for the expert ID. The original builds used `LDG.E` with an eight-byte pitch and consumed only the lower word. [CUDA checker](../../tests/check_inkling_kernels.py)

```sh
python tests/check_inkling_kernels.py --cuda
```
