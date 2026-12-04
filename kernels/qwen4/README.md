# Qwen4 kernels on Jetson AGX Thor

This snapshot comes from the running `qwen4-vllm` container for `Qwen/Qwen4-35B-A3B-FP8` on SM110. It uses Triton for FP8 sparse-attention indexing, BF16 QSA, Gated DeltaNet, vision attention, and the routed FP8 experts. The running profile uses the built-in three-token MTP drafter. [Kernel index](index.json) · [Launcher](../../run-qwen4.sh)

| Files | Contents |
| --- | --- |
| [py](py/) | 69 installed Python files, including kernel definitions, inlined helpers, and model dispatch code |
| [ptx/triton](ptx/triton/) | All 248 PTX specializations present in the running Triton cache, covering 79 kernel entry names |
| [ptx/cute](ptx/cute/) | 12 recompiled CuTe DSL PTX modules for hyperconnection down-projection and BF16 router GEMMs |
| [ptx/flashinfer](ptx/flashinfer/) | Two PTX modules rebuilt from FlashInfer's `sampling.cu` and `renorm.cu` using the image's build flags and CUDA 13.2 |

The Triton cache includes startup warmup and the shapes seen by the live server. Other input shapes and configuration changes can trigger more compilation. The PyTorch CUDA library ships SM110 cubins. The vLLM and cuBLAS libraries also ship native code, with embedded PTX for some other targets and paths. Cubin-only kernels have machine code available through CUDA's binary utilities. A launch trace is still needed to inventory native kernels and rank time spent across backends. [NVIDIA CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/)

## Replace a Triton specialization

From the repository root, list the variants for a symbol and choose a row. The `override_path` matches the generated PTX body and launch configuration. Variants that generate the same PTX under the same launch configuration share that path.

```bash
jq '.triton.fused_moe_kernel[] | {ptx, override_path, source, num_warps, num_stages, shared_bytes}' kernels/qwen4/index.json
```

For example, stage the first variant in an experiment directory before editing it.

```bash
archive=kernels/qwen4
read -r ptx override < <(jq -r '.triton.fused_moe_kernel[0] | [.ptx, .override_path] | @tsv' "$archive/index.json")
mkdir -p "./qwen4-ptx-edits/$(dirname "$override")"
cp "$archive/$ptx" "./qwen4-ptx-edits/$override"
"${EDITOR:-vi}" "./qwen4-ptx-edits/$override"
QWEN4_PTX_OVERRIDES=./qwen4-ptx-edits ./run-qwen4.sh
```

Keep the kernel entry name, parameter ABI, block geometry, and shared-memory contract when editing PTX. The launcher gives each experimental container its own Triton cache and logs `Qwen4 PTX replacement:` when it applies a file. Loading a variant requires reaching its exact compiled shape. Use `QWEN4_PY_OVERRIDES=./qwen4-py-edits` for Python changes, with paths relative to [py](py/), such as `vllm/models/qwen4_exp/nvidia/ops/qsa.py`. Python changes that alter generated PTX also change its override key. The Python files use the installed image's dependencies.

## Speculative decoding and speed

| Method | Installed Qwen4 vLLM image |
| --- | --- |
| MTP | Native draft in the FP8 checkpoint. The launcher defaults to three proposals. |
| `ngram`, `ngram_gpu` | Allowed by the Qwen4 model validator. They propose tokens by matching repeated text and use no external draft weights. |
| DSpark, EAGLE, EAGLE3, DFlash, DFlash2 | The Qwen4 validator rejects these methods. RadixArk publishes a Qwen4 DFlash2 draft for SGLang. Running it with this vLLM image requires Qwen4 target-side hidden-state integration. |

[Official vLLM Qwen4 recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) · [RadixArk DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

The running server accepted proposals at positions 1, 2, and 3 on **74.7%, 38.9%, and 14.0%** of 7,606 draft steps, respectively. Compare MTP depths 1, 2, and 3 on the same prompts with the same context and batch limits. Measure completion throughput, time to first token, and acceptance on isolated runs. The existing [bench.sh](../../bench.sh) reports end-to-end completion throughput. These live acceptance counters do not measure an MTP-2 speedup.

```bash
# Start one configuration at a time for the comparison.
QWEN4_SPECULATIVE_CONFIG='{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}' ./run-qwen4.sh

# Test without speculative decoding.
QWEN4_SPECULATIVE_CONFIG= ./run-qwen4.sh

# Test GPU n-gram drafting for workloads with repeated text.
QWEN4_SPECULATIVE_CONFIG='{"method":"ngram_gpu","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":4}' ./run-qwen4.sh
```

For kernel tuning, the startup log reports a missing Thor-specific config for the 256-expert FP8 MoE. vLLM falls back to default tiles. Use `QWEN4_MOE_CONFIG_DIR` to point the launcher at a directory containing measured tile settings in `E=256,N=512,device_name=NVIDIA_Thor,dtype=fp8_w8a8,block_shape=[128,128].json`. Tune the small token batches used in decode separately from the larger batches used in prefill. [Triton MoE source](py/vllm/model_executor/layers/fused_moe/fused_moe.py)
