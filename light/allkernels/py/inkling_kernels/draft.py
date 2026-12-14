# SPDX-License-Identifier: Apache-2.0
"""Checked, minimal DSpark changes ported from sxuff/inkling-2-mini-spark.

Only draft projections change. The target's shared BF16 LM head is never
modified in place. The separate Thor cache-writer patch still applies.
"""

# Derived from patches/inkling2-gb10-draft-int8.patch, blob
# 70ef21a91858e6797f702b6188cfff3e620096c8 (Apache-2.0).
REPLACEMENTS = [
    [
        "# SPDX-License-Identifier: Apache-2.0\n# SPDX-FileCopyrightText: Copyright contributors to the vLLM project\n\"\"\"Inkling2 DSpark draft (`mtp.safetensors`): an anchor plus mask block run\nthrough a small dense transformer over DFlare-mixed target-feature K/V, then a\nrecurrent (`rnn_hidden`) Markov head. Numerics follow the reference\nimplementation's draft (flashinfer RMSNorms, bf16 logits).\"\"\"\n\nfrom collections.abc import Iterable\nfrom typing import cast\n\n",
        "# SPDX-License-Identifier: Apache-2.0\n# SPDX-FileCopyrightText: Copyright contributors to the vLLM project\n# Modified for the inkling-2-mini-gb10 recipe (2026-11-21): optional 8-bit copies of the\n# draft-only weights (shared LM head, Markov fold, draft layers), INKLING2_DRAFT_QUANT.\n\"\"\"Inkling2 DSpark draft (`mtp.safetensors`): an anchor plus mask block run\nthrough a small dense transformer over DFlare-mixed target-feature K/V, then a\nrecurrent (`rnn_hidden`) Markov head. Numerics follow the reference\nimplementation's draft (flashinfer RMSNorms, bf16 logits).\"\"\"\n\nimport os\nfrom collections.abc import Iterable\nfrom typing import cast\n\n"
    ],
    [
        "    rope_,\n    silu_and_mul,\n)\nfrom .ops.linear import linear\n\n\nclass _RMSNorm(nn.Module):\n    def __init__(self, hidden_size: int, eps: float) -> None:\n        super().__init__()\n",
        "    rope_,\n    silu_and_mul,\n)\nfrom .ops.gemv_q8 import MAX_M as Q8_MAX_M\nfrom .ops.gemv_q8 import draft_quant_mode, gemv_q8, quantize_rows\nfrom .ops.linear import linear\n\n\ndef _draft_linear(x: torch.Tensor, module: nn.Module) -> torch.Tensor:\n    \"\"\"`linear` on the module's bf16 weight, or on its 8-bit copy (draft-only\n    weights, `INKLING2_DRAFT_QUANT`) for low-M batches. The target verifies\n    every draft token with its own weights, so only acceptance can change.\"\"\"\n    q8 = getattr(module, \"q8\", None)\n    if q8 is not None and 0 < x.numel() // x.shape[-1] <= Q8_MAX_M:\n        return gemv_q8(x, *q8)\n    return linear(x, module.weight)\n\n\nclass _RMSNorm(nn.Module):\n    def __init__(self, hidden_size: int, eps: float) -> None:\n        super().__init__()\n"
    ],
    [
        "    def forward(\n        self, positions: torch.Tensor, x: torch.Tensor, cos_sin_cache: torch.Tensor\n    ) -> torch.Tensor:\n        qkv = linear(x, self.qkv_proj.weight)\n        qk_norm_rope_(\n            qkv,\n            positions,\n",
        "    def forward(\n        self, positions: torch.Tensor, x: torch.Tensor, cos_sin_cache: torch.Tensor\n    ) -> torch.Tensor:\n        qkv = _draft_linear(x, self.qkv_proj)\n        qk_norm_rope_(\n            qkv,\n            positions,\n"
    ],
    [
        "                window=self.window,\n                num_splits=num_splits,\n            )\n        return linear(out, self.o_proj.weight)\n\n    def store_context_kv(\n        self,\n",
        "                window=self.window,\n                num_splits=num_splits,\n            )\n        return _draft_linear(out, self.o_proj)\n\n    def store_context_kv(\n        self,\n"
    ],
    [
        "        cos_sin_cache: torch.Tensor,\n        slot_mapping: torch.Tensor | None,\n    ) -> None:\n        k, v = linear(context, self.kv_proj_ctx.weight).split(\n            [self.kv_size, self.kv_size], -1\n        )\n        k = self.k_norm_ctx(k.reshape(-1, self.head_dim))\n",
        "        cos_sin_cache: torch.Tensor,\n        slot_mapping: torch.Tensor | None,\n    ) -> None:\n        k, v = _draft_linear(context, self.kv_proj_ctx).split(\n            [self.kv_size, self.kv_size], -1\n        )\n        k = self.k_norm_ctx(k.reshape(-1, self.head_dim))\n"
    ],
    [
        "        )\n\n    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        x = silu_and_mul(linear(x, self.gate_up_proj.weight))\n        return linear(x, self.down_proj.weight)\n\n\nclass Inkling2DraftLayer(nn.Module):\n",
        "        )\n\n    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        x = silu_and_mul(_draft_linear(x, self.gate_up_proj))\n        return _draft_linear(x, self.down_proj)\n\n\nclass Inkling2DraftLayer(nn.Module):\n"
    ],
    [
        "        self.fold_weight: torch.Tensor | None = None\n        self.fold_bias: torch.Tensor | None = None\n        self.rnn_bias: torch.Tensor | None = None\n\n    @torch.no_grad()\n    def fold(self, lm_head_weight: torch.Tensor) -> None:\n",
        "        self.fold_weight: torch.Tensor | None = None\n        self.fold_bias: torch.Tensor | None = None\n        self.rnn_bias: torch.Tensor | None = None\n        # 8-bit copy of fold_weight (INKLING2_DRAFT_QUANT): (values, row scales).\n        self.fold_q8: tuple[torch.Tensor, torch.Tensor] | None = None\n\n    @torch.no_grad()\n    def fold(self, lm_head_weight: torch.Tensor) -> None:\n"
    ],
    [
        "        weight = self.rnn_proj.weight[:, : 2 * self.markov_rank]\n        raw = torch.addmm(context, inputs, weight.T, out_dtype=torch.float32)\n        state, latent = markov_gate(raw, state)\n        return state, torch.addmm(self.fold_bias, latent, self.fold_weight.T)\n\n\n",
        "        weight = self.rnn_proj.weight[:, : 2 * self.markov_rank]\n        raw = torch.addmm(context, inputs, weight.T, out_dtype=torch.float32)\n        state, latent = markov_gate(raw, state)\n        if self.fold_q8 is not None and latent.shape[0] <= Q8_MAX_M:\n            return state, gemv_q8(latent, *self.fold_q8, bias=self.fold_bias)\n        return state, torch.addmm(self.fold_bias, latent, self.fold_weight.T)\n\n\n"
    ],
    [
        "            config, vllm_config.model_config.max_model_len, f\"{prefix}model\"\n        )\n        self.lm_head: nn.Module | None = None\n\n    @torch.no_grad()\n    def attach_target(self, target_model: nn.Module) -> None:\n",
        "            config, vllm_config.model_config.max_model_len, f\"{prefix}model\"\n        )\n        self.lm_head: nn.Module | None = None\n        # 8-bit copy of the shared LM head for the draft's base logits.\n        self.lm_head_q8: tuple[torch.Tensor, torch.Tensor] | None = None\n\n    @torch.no_grad()\n    def attach_target(self, target_model: nn.Module) -> None:\n"
    ],
    [
        "        head = self.model.markov_head\n        assert head.rnn_bias is not None\n        head.fold(self.lm_head.weight)\n        head.rnn_bias.copy_(head.rnn_proj.bias)\n        self.model.fuse_alpha.copy_(\n            torch.softmax(self.model.fuse_weight.float(), dim=-1)\n",
        "        head = self.model.markov_head\n        assert head.rnn_bias is not None\n        head.fold(self.lm_head.weight)\n        mode = draft_quant_mode()\n        if mode is not None:\n            self.lm_head_q8 = quantize_rows(self.lm_head.weight, mode, self.lm_head_q8)\n            assert head.fold_weight is not None\n            head.fold_q8 = quantize_rows(head.fold_weight, mode, head.fold_q8)\n            if os.environ.get(\"INKLING2_DRAFT_QUANT_LAYERS\", \"0\") == \"1\":\n                for layer in self.model.layers:\n                    attn, mlp = layer.self_attn, layer.mlp\n                    for mod in (\n                        attn.qkv_proj,\n                        attn.o_proj,\n                        attn.kv_proj_ctx,\n                        mlp.gate_up_proj,\n                        mlp.down_proj,\n                    ):\n                        mod.q8 = quantize_rows(mod.weight, mode, getattr(mod, \"q8\", None))\n        head.rnn_bias.copy_(head.rnn_proj.bias)\n        self.model.fuse_alpha.copy_(\n            torch.softmax(self.model.fuse_weight.float(), dim=-1)\n"
    ],
    [
        "        return self.model(input_ids, positions)\n\n    def compute_base_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:\n        \"\"\"TP-local bf16 base logits (bf16 GEMM, as the reference).\"\"\"\n        assert self.lm_head is not None\n        return linear(hidden_states, self.lm_head.weight)\n\n    def markov_step(\n",
        "        return self.model(input_ids, positions)\n\n    def compute_base_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:\n        \"\"\"TP-local bf16 base logits (bf16 GEMM, as the reference; or the\n        8-bit head copy with INKLING2_DRAFT_QUANT).\"\"\"\n        assert self.lm_head is not None\n        if self.lm_head_q8 is not None and 0 < hidden_states.shape[0] <= Q8_MAX_M:\n            return gemv_q8(hidden_states, *self.lm_head_q8)\n        return linear(hidden_states, self.lm_head.weight)\n\n    def markov_step(\n"
    ]
]


def patch_draft_int8(source):
    if all(new in source for _, new in REPLACEMENTS):
        return source
    for old, new in REPLACEMENTS:
        if source.count(old) != 1:
            raise RuntimeError(
                "Cannot apply the Inkling INT8 draft patch: unexpected vLLM source. "
                "Review the DSpark implementation before updating this patch."
            )
        source = source.replace(old, new, 1)
    return source

