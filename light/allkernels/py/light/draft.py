"""Roll Inkling's seven-token masked draft forward using prompt-conditioned feature estimates."""

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from vllm.models.inkling2.nvidia.ops.dspark import (
    markov_gate, mix_rmsnorm, qk_norm_rope_, rope_, silu_and_mul,
)

from kernels.shortlist import choose


def norm(x, weight):
    return F.rms_norm(x, (weight.numel(),), weight, eps=1e-6)


class Draft:
    # Language and draft dimensions of the pinned Inkling 2 Mini checkpoint.
    block, hidden, rank, window = 8, 2304, 256, 128

    def __init__(self, target, limit, vocab_size=12288, neurons=2048):
        self.neurons = neurons
        self.importance = []
        self.w = load_file(target.snapshot / "mtp.safetensors", device="cuda")
        self.embedding = target.model.model.embed_tokens.weight
        self.embed_norm = target.model.model.embed_norm.weight.reshape(-1)
        self.head = target.model.lm_head.weight
        self.alpha = self.w["fuse_weight"].float().softmax(-1)
        self.layers = []
        for i in range(3):
            prefix = f"layers.{i}."
            layer = {k[len(prefix):]: v for k, v in self.w.items() if k.startswith(prefix)}
            for name, parts in [
                ("qkv", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
                ("kv", ["self_attn.k_proj_ctx", "self_attn.v_proj_ctx"]),
                ("mlp", ["mlp.gate_proj", "mlp.up_proj"]),
            ]:
                layer[name] = torch.cat([layer.pop(p + ".weight") for p in parts])
            down = layer["mlp.down_proj.weight"]
            layer["strength"] = torch.linalg.vector_norm(down, dim=0, dtype=torch.float32)
            layer["local_up"] = down.new_empty(neurons * 2, self.hidden)
            layer["local_down"] = down.new_empty(self.hidden, neurons)
            layer["correction"] = down.new_empty(self.hidden)
            self.layers.append(layer)
        self.m = {k.removeprefix("markov_head."): v for k, v in self.w.items() if k.startswith("markov_head.")}
        self.w = {k: self.w[k] for k in ("mask_embed", "norm.weight")}
        inv_freq = 1e6 ** (-torch.arange(0, 128, 2, device="cuda").float() / 128)
        angle = torch.arange(limit + self.block, device="cuda")[:, None] * inv_freq
        self.rope = torch.cat((angle.cos(), angle.sin()), dim=1)
        self.position = torch.zeros((), dtype=torch.long, device="cuda")
        self.offsets = torch.arange(8, device="cuda")
        self.anchor = torch.zeros(1, dtype=torch.long, device="cuda")
        self.f_rnn = torch.zeros(1, self.hidden, dtype=torch.bfloat16, device="cuda")
        self.kvs = [self.f_rnn.new_zeros((2, self.window, 8, 128)) for _ in self.layers]
        self.pinned_kv = self.f_rnn.new_zeros(2, 32, 8, 128)
        self.pinned_valid = self.anchor.new_zeros(32, dtype=torch.bool)
        self.vocab = self.anchor.new_zeros(vocab_size)
        self.base_head = self.head.new_empty(vocab_size, self.hidden)
        self.fold = self.head.new_empty(vocab_size, self.rank)
        self.bias = self.head.new_empty(vocab_size)
        self.counts = self.vocab.new_zeros(vocab_size, dtype=torch.float32)
        self.bank = self.head.new_zeros(self.window, self.hidden)
        self.semantic_bank = torch.empty_like(self.bank)
        self.final_norm = self.head.new_ones(())
        self.coef = self.head.new_zeros(self.window, self.hidden * 4)
        self.mean = self.head.new_zeros(1, self.hidden * 4)
        self.graph = None

    def ctx_kv(self, i, taps, pos):
        layer = self.layers[i]
        x = mix_rmsnorm(taps, self.alpha[i], layer["dflare_norm.weight"], 1e-6)
        key, value = F.linear(x, layer["kv"]).view(-1, 16, 128).chunk(2, dim=1)
        key = norm(key, layer["self_attn.k_norm_ctx.weight"]).contiguous()
        rope_(key, pos, self.rope)
        return torch.stack((key, value))

    def fit(self, token_ids, taps, prior):
        # Fit the four feature streams to actual prompt embeddings by ridge regression.
        fit_ids, fit_taps = token_ids, taps
        if prior is not None:
            remaining = self.window - min(len(token_ids), self.window // 2)
            history = torch.tensor(prior.ids[-remaining:], device="cuda")
            current = self.window - len(history)
            fit_ids = torch.cat((history, token_ids[-current:]))
            fit_taps = torch.cat((prior.taps[-remaining:], taps[-current:]))
        emb = F.normalize(self.embedding[fit_ids].float(), dim=1)
        features = fit_taps.flatten(1).float()
        mean = features.mean(dim=0, keepdim=True)
        semantic = F.normalize(fit_taps[:, -1].float(), dim=1)
        gram = emb @ emb.T + semantic @ semantic.T
        self.semantic_bank.zero_()
        self.semantic_bank[:len(emb)].copy_(semantic)
        self.final_norm.copy_(fit_taps[:, -1].float().norm(dim=1).mean())
        gram.diagonal().add_(0.15)
        self.bank.zero_()
        self.coef.zero_()
        self.bank[:len(emb)].copy_(emb)
        self.coef[:len(emb)].copy_(torch.linalg.solve(gram, features - mean))
        self.mean.copy_(mean)

    def pack(self, layer, rows):
        # Stable addresses are required because the CUDA graph reads these buffers.
        down = layer["mlp.down_proj.weight"]
        layer["rows"] = rows
        layer["local_up"].copy_(layer["mlp"][torch.cat((rows, rows + down.shape[1]))])
        layer["local_down"].copy_(down[:, rows])

    def adapter(self):
        return dict(regression=[x.clone() for x in self.regression_buffers()],
                    rows=[layer["rows"].clone() for layer in self.layers],
                    bias=[layer["correction"].clone() for layer in self.layers])

    def regression_buffers(self):
        return self.bank, self.semantic_bank, self.coef, self.mean, self.final_norm

    def prepare(self, ids, taps, anchor, prior=None, reuse=False, landmarks=None):
        pos = torch.arange(len(ids), device="cuda")[-self.window:]
        taps = taps[-self.window:]
        token_ids = torch.tensor(ids[-self.window:], device="cuda")
        self.pinned_valid.zero_()
        if landmarks is not None:
            positions, features = landmarks
            kv = self.ctx_kv(1, features, positions)
            self.pinned_kv[:, :len(positions)].copy_(kv)
            self.pinned_valid[:len(positions)] = True
        if reuse:
            for dest, saved in zip(self.regression_buffers(), prior.adapter["regression"]):
                dest.copy_(saved)
            for i, layer in enumerate(self.layers):
                self.pack(layer, prior.adapter["rows"][i])
                layer["correction"].copy_(prior.adapter["bias"][i])
        else:
            if landmarks is None:
                self.fit(token_ids, taps, prior)
            else:
                positions, features = landmarks
                n = self.window - len(positions)
                pinned_ids = torch.tensor(ids, device="cuda")[positions]
                self.fit(torch.cat((pinned_ids, token_ids[-n:])), torch.cat((features, taps[-n:])), prior)
        for i, kv in enumerate(self.kvs):
            kv.zero_()
            kv.index_copy_(1, pos % self.window, self.ctx_kv(i, taps, pos))
        self.f_rnn.copy_(mix_rmsnorm(taps[-1:], self.alpha[-1], self.m["dflare_norm.weight"], 1e-6))
        # Include likely continuations of prompt states and exact input IDs, then BPE rank.
        likely = F.linear(taps[-32:, -1], self.head[:200058]).topk(64).indices
        seeds = torch.cat((token_ids, likely.flatten(), torch.arange(199998, 200058, device="cuda"))).unique()
        common = torch.cat((torch.arange(3072, device="cuda"),
                            149852 + torch.arange(self.vocab.numel(), device="cuda")))
        vocab = torch.cat((seeds, common[~torch.isin(common, seeds)]))[:self.vocab.numel()].sort().values
        self.vocab.copy_(vocab)
        self.base_head.copy_(self.head[vocab])
        self.fold.copy_(self.base_head @ self.m["hidden_out.weight"])
        self.bias.copy_(self.base_head @ self.m["hidden_out.bias"])
        self.counts.zero_()
        self.anchor.fill_(anchor)
        self.position.fill_(len(ids))
        if not reuse:
            self.importance = []
            self.backbone(calibrate=True, prior=prior)

    def backbone(self, calibrate=False, prior=None):
        pos = self.position + self.offsets
        x = torch.cat((norm(self.embedding[self.anchor], self.embed_norm),
                       self.w["mask_embed"].expand(7, -1)))
        # Physical ring order is immaterial after RoPE. Mask unwritten positions.
        valid = torch.arange(self.window, device="cuda") < self.position
        attn_mask = torch.cat((valid, torch.ones(8, device="cuda", dtype=torch.bool)))
        for i, (layer, cache) in enumerate(zip(self.layers, self.kvs)):
            normalized = norm(x, layer["input_layernorm.weight"])
            qkv = F.linear(normalized, layer["qkv"])
            qk_norm_rope_(qkv, pos, layer["self_attn.q_norm.weight"], layer["self_attn.k_norm.weight"],
                          self.rope, 24, 8, 1e-6)
            q, k, v = qkv.view(8, 40, 128).split((24, 8, 8), dim=1)
            k = torch.cat((cache[0], k))
            v = torch.cat((cache[1], v))
            visible = attn_mask
            if i == 1:  # Only the global DSpark layer attends outside the rolling window.
                k = torch.cat((self.pinned_kv[0], k))
                v = torch.cat((self.pinned_kv[1], v))
                visible = torch.cat((self.pinned_valid, attn_mask))
            o = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                attn_mask=visible[None, None, None], enable_gqa=True,
            )
            x = x + F.linear(o[0].transpose(0, 1).reshape(8, -1), layer["self_attn.o_proj.weight"])
            normalized = norm(x, layer["post_attention_layernorm.weight"])
            if calibrate:
                active = silu_and_mul(F.linear(normalized, layer["mlp"]))
                down = layer["mlp.down_proj.weight"]
                out = F.linear(active, down)
                scores = active.float().square().mean(0).sqrt() * layer["strength"]
                if prior is not None:
                    scores = 0.75 * scores + 0.25 * prior.importance[i]
                self.importance.append(scores)
                rows = scores.topk(self.neurons, sorted=False).indices.sort().values
                self.pack(layer, rows)
                kept = F.linear(active[:, rows], layer["local_down"])
                layer["correction"].copy_((out.float() - kept.float()).mean(0))
            else:
                active = silu_and_mul(F.linear(normalized, layer["local_up"]))
                out = F.linear(active, layer["local_down"], layer["correction"])
            x = x + out
        return norm(x[1:], self.w["norm.weight"])

    def block_forward(self):
        pos = self.position + self.offsets
        h = self.backbone()
        base = F.linear(h, self.base_head)
        proj = self.m["rnn_proj.weight"]
        ctx = F.linear(torch.cat((h, self.f_rnn.expand_as(h)), dim=1),
                       proj[:, 512:], self.m["rnn_proj.bias"]).float()
        state = h.new_zeros(1, self.rank)
        prev = self.anchor
        tokens = []
        latents = []
        self.counts.mul_(0.85)
        for i in range(7):
            prev_embed = self.m["markov_w1.weight"][prev]
            raw = F.linear(torch.cat((state, prev_embed), dim=1), proj[:, :512]).float() + ctx[i]
            state, latent = markov_gate(raw.contiguous(), state)
            latents.append(latent)
            prev = choose(self.fold, latent, base[i], self.bias, self.counts, self.vocab, 0.7)
            tokens.append(prev)
        result = torch.cat(tokens)
        # The last generated ID is the anchor of the next block. Only earlier IDs enter memory.
        committed = torch.cat((self.anchor, result[:-1]))
        emb = F.normalize(self.embedding[committed].float(), dim=1).to(h.dtype)
        # The Markov head projects this latent through hidden_out then the shared
        # LM head. Undo the folding to get a next-token predictive feature.
        effective = h + F.linear(torch.cat(latents), self.m["hidden_out.weight"], self.m["hidden_out.bias"])
        direction = F.normalize(effective.float(), dim=1).to(h.dtype)
        similarity = emb @ self.bank.T + direction @ self.semantic_bank.T
        proxy = (similarity @ self.coef + self.mean).view(7, 4, self.hidden)
        proxy[:, -1] = direction * self.final_norm
        for i, cache in enumerate(self.kvs):
            cache.index_copy_(1, pos[:7] % self.window, self.ctx_kv(i, proxy, pos[:7]))
        self.f_rnn.copy_(mix_rmsnorm(proxy[-1:], self.alpha[-1], self.m["dflare_norm.weight"], 1e-6))
        self.anchor.copy_(result[-1:])
        self.position.add_(7)
        return result

    def warmup(self, ids, taps, anchor):
        self.prepare(ids, taps, anchor)
        self.block_forward()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self.block_forward()

    def step(self):
        self.graph.replay()
        return self.output.tolist()
