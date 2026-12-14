# Light kernel source collection

Browse the GPU implementations used by Light under [py/](py/). The [kernel index](index.json) maps each profiler symbol to its local files. It covers all **153 distinct names** in the four archived profiles, plus **11** entries for startup, request-specific and experimental paths. The [kernel inventory](../KERNELS.md) explains when each runs.

| Directory | What to open |
| --- | --- |
| [Light](py/light/) | [Small expert routes](py/light/kernels/routes.py), [fitted token selection](py/light/kernels/shortlist.py), and [batched INT8 vocabulary projection](py/light/experiments/runtime/kernels/batch_vocab.py). The other experiment kernels sit alongside the batched projection. |
| [Shared Thor kernels](py/inkling_kernels/) | General MoE alignment, INT8 draft projection, and the Python patch that connects the projection to DSpark. Relative links in the vLLM mirror resolve the two installed copies back to these files. |
| [Inkling in vLLM](py/vllm/models/) | Target and DSpark model kernels in [Inkling 2's NVIDIA ops](py/vllm/models/inkling2/nvidia/ops/), plus the [sequence metadata kernel](py/vllm/models/inkling/nvidia/ops/sconv.py) shared with the earlier Inkling package. |
| [vLLM engine](py/vllm/v1/) | [Worker kernels](py/vllm/v1/worker/gpu/) for input preparation, sampling, speculative verification and grammar masks, and the [paged KV-cache writer](py/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py). |
| [Humming](py/humming/) | [Expert GEMM template](py/humming/include/humming/kernel/humming.cuh), [Python generator](py/humming/kernel/humming.py), and [generated CUDA sources](py/humming/generated/) grouped by weight precision and projection. The [variant index](py/humming/generated/variants.json) pairs each translation unit with its NVRTC template expression. |
| [FlashInfer](py/flashinfer/norm/kernels/) | CuTe DSL implementations of RMS normalization and fused residual add plus RMS normalization. |
| [FlashAttention 2](py/vllm/vllm_flash_attn/) | Python binding and the [BF16 head-dimension-64 PTX module](py/vllm/vllm_flash_attn/ptx/flash_fwd_hdim64_bf16.sm80.ptx) from the installed extension. Its 14 entry names match the Thor driver cache for the [vision startup check](py/inkling-thor.py). The profiler ranges cover text requests. |
| [PyTorch](py/torch/) and [CUB](py/cccl/) | ATen CUDA implementations, elementwise and reduction templates, the add-functor generator, and the CUB segmented scan. The index also lists the PyTorch dispatch sources for the fitted draft's linear solve and scaled dot-product attention. |
| [cuBLASLt](py/nvidia/cublaslt/) and [CUTLASS](py/cutlass/include/cutlass/device_kernel.h) | The installed native library supplies the 45 named nvJet matrix-multiply variants and three split-K reductions. It also contains the named CUTLASS BF16 specialization. The CUTLASS header defines its public launch template. |

Paths in the index are relative to this directory. A `traces` value is the zero-based position in that profile's `kernels` array. From the repository root, this lookup prints the source, profile and position for the shared draft projection.

```sh
jq '.kernels[] | select(.name == "_gemv_q8_kernel")' light/allkernels/index.json
```

## Where the copies came from

Repository sources and the installed Python modules retain their original layout and contents. The image ID, package versions and PyTorch source revision are in the index. The copy of vLLM includes the Thor bootstrap patches. The native ATen sources come from the commit reported by the installed PyTorch build. The collection is for source inspection. Running these implementations uses their original package imports and runtime dependencies. [Pinned PyTorch source](https://github.com/pytorch/pytorch/tree/08187d9e0fba026dc8217405802ab5381dc88d90) · [Light launcher](../run-inkling-light.sh)

For Humming, the 98 CUDA files are the generated sources found alongside the cubins mapped by the live server. Their filenames contain the block shape and the original cache key. For the experimental 8×128×64 NVFP4 gate/up tile, the installed generator reproduced the stock control byte for byte before rendering the experimental configuration. The candidate file is labeled separately. [Candidate source](py/humming/generated/nvfp4/gate_up/8x128x64_source_gate_candidate.cu) · [Tile selection](py/light/experiments/runtime/kernels/expert_tiles.py)

The cuBLASLt implementation is distributed as a native shared object. Its **601 MiB** copy is present locally at `py/nvidia/cublaslt/libcublasLt.so.13`. Git excludes that one file. To restore it in another checkout from the pinned running image, use the commands below from the repository root. The index records the installed path, byte count and SHA-256 digest.

```sh
docker cp -L inkling-light:/usr/local/lib/python3.14/dist-packages/nvidia/cu13/lib/libcublasLt.so.13 \
  light/allkernels/py/nvidia/cublaslt/libcublasLt.so.13
(cd light/allkernels && jq -r '.cuBLASLt | "\(.sha256)  \(.file)"' index.json | sha256sum -c -)
```
