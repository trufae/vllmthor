# ROUTE5 · Shared routing prefix capacity

**Classification** Capacity and correctness. **Status** Landed in `400a1dd`. **Scope** Shared Triton MoE alignment when the power-of-two chunk-by-expert scan would exceed 32,768 elements. [Source](../../inkling_kernels/alignment.py)

With 128 experts and eight rows per output block, 65,536 routes fit in 256 chunks. Route 65,537 adds a chunk and rounds the scan dimension to 512. The old single-CTA scan requests 262,144 bytes of shared memory, above the 232,448 bytes available on Thor.

The grouped path scans groups of 128 chunks and then scans their per-expert totals. Scatter combines the group offset, the chunk's offset within the group and the route's rank within the chunk. The layout keeps route order stable and pads each expert once across all groups. It adds one launch for the grouped path. A device-wide PyTorch scan handles group-total tables that also exceed the CTA bound.

| Prefix at 65,537 routes | Thor dynamic shared memory per CTA |
| --- | ---: |
| Original single CTA | 262,144 bytes |
| Group scan | 1,024 bytes |
| Prefix over group totals | 2,048 bytes |

On Thor, the grouped path matched all CPU reference outputs at 65,537 and 131,073 routes. Four CUDA graph replays at 65,537 routes passed with mixed, invalid and single-expert inputs. The 65,536-route prefix and scatter emitted identical instructions before and after the change. These checks establish the capacity fix and output equivalence on the exercised inputs. They leave serving latency unmeasured. [CUDA checks](../../tests/check_inkling_kernels.py)

From the repository root, use the Thor Python environment.

```sh
python tests/check_inkling_kernels.py --cuda
python tests/check_inkling_kernels.py --compile
```
