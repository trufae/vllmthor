"""Repair the first low-scoring token in each window and re-draft its suffix in parallel."""

import torch
import torch.nn.functional as F
from vllm.models.inkling2.nvidia.ops.dspark import markov_gate, mix_rmsnorm, qk_norm_rope_, silu_and_mul

from draft import norm


def continuations(draft, taps, starts, anchors, origin):
    """A full DSpark block per repair site, using teacher context strictly before each anchor."""
    n = len(starts)
    offsets = draft.offsets
    positions = (starts[:, None] + offsets).flatten()
    history = starts[:, None] + torch.arange(-draft.window, 0, device=starts.device)
    mask = torch.cat((history >= origin, (offsets >= 0).expand(n, -1)), dim=1)
    history = (history - origin).clamp_min(0)
    x = draft.w["mask_embed"].expand(n, 8, -1).clone()
    x[:, 0] = norm(draft.embedding[anchors], draft.embed_norm)
    x = x.flatten(0, 1)
    context_pos = torch.arange(origin, origin + len(taps), device=starts.device)
    for i, layer in enumerate(draft.layers):
        cache = draft.ctx_kv(i, taps, context_pos)
        qkv = F.linear(norm(x, layer["input_layernorm.weight"]), layer["qkv"])
        qk_norm_rope_(qkv, positions, layer["self_attn.q_norm.weight"], layer["self_attn.k_norm.weight"],
                      draft.rope, 24, 8, 1e-6)
        q, k, v = qkv.view(n, 8, 40, 128).split((24, 8, 8), dim=2)
        k = torch.cat((cache[0][history], k), dim=1)
        v = torch.cat((cache[1][history], v), dim=1)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           attn_mask=mask[:, None, None], enable_gqa=True)
        x = x + F.linear(o.transpose(1, 2).reshape(n * 8, -1), layer["self_attn.o_proj.weight"])
        active = silu_and_mul(F.linear(norm(x, layer["post_attention_layernorm.weight"]), layer["mlp"]))
        x = x + F.linear(active, layer["mlp.down_proj.weight"])
    h = norm(x.reshape(n, 8, -1)[:, 1:], draft.w["norm.weight"])
    f_rnn = mix_rmsnorm(taps[starts - 1 - origin], draft.alpha[-1], draft.m["dflare_norm.weight"], 1e-6)
    proj = draft.m["rnn_proj.weight"]
    ctx = F.linear(torch.cat((h, f_rnn[:, None].expand_as(h)), dim=2), proj[:, 512:], draft.m["rnn_proj.bias"])
    state = h.new_zeros(n, draft.rank)
    prev = anchors
    tokens = [prev]
    for i in range(7):
        inputs = torch.cat((state, draft.m["markov_w1.weight"][prev]), dim=1)
        raw = F.linear(inputs, proj[:, :512]).float() + ctx[:, i].float()
        state, latent = markov_gate(raw.contiguous(), state)
        effective = h[:, i] + F.linear(latent, draft.m["hidden_out.weight"], draft.m["hidden_out.bias"])
        prev = F.linear(effective, draft.head[:200058]).argmax(1)
        tokens.append(prev)
    return torch.stack(tokens, dim=1)


def repair(target, draft, prompt, output, passes, gap, stops):
    changes = []
    for _ in range(passes):
        _, taps = target.run(prompt + output[:-1], capture=True, ignore_eos=True, rows=len(output) + draft.window)
        origin = len(prompt) + len(output) - 1 - len(taps)
        # Row P-1 predicts the first output token. Each token is scored against its old prefix.
        hidden = taps[-len(output):, -1].contiguous()
        old = torch.tensor(output, device=hidden.device)
        best_ids, gaps = [], []
        for pos in range(0, len(old), 64):
            logits = target.model.compute_logits(hidden[pos:pos + 64])
            ids = old[pos:pos + len(logits)]
            best_score, best = logits.max(dim=1)
            best_ids.append(best)
            gaps.append(best_score - logits.gather(1, ids[:, None]).flatten())
        padded = F.pad(torch.cat(gaps), (0, -len(old) % 8), value=-1)
        bad = padded.view(-1, 8) > gap
        windows = torch.where(bad.any(dim=1))[0]
        if not len(windows):
            changes.append(0)
            break
        first = bad[windows].int().argmax(dim=1)
        sites = windows * 8 + first
        best = torch.cat(best_ids)[sites]
        new = old.clone()
        # Bound temporary attention and full-vocabulary logit workspace for long responses.
        for s, offset, anchor in zip(sites.split(64), first.split(64), best.split(64)):
            block = continuations(draft, taps, s + len(prompt), anchor, origin)
            write = s[:, None] + draft.offsets
            valid = (offset[:, None] + draft.offsets < 8) & (write < len(old))
            new[write[valid]] = block[valid]
        # Preserve a natural end boundary when refining a short, completed answer.
        if output[-1] in stops:
            new[-1] = old[-1]
        changes.append((new != old).sum().item())
        output = new.tolist()
        for i, token in enumerate(output):
            if token in stops:
                output = output[:i + 1]
                break
    return output, changes


def check_completion(target, prompt, output, limit, end, ignore_eos):
    """Return native greedy decoding and the length of the matching draft prefix."""
    greedy, _ = target.run(prompt, count=limit, capture=False, end=end, ignore_eos=ignore_eos)
    shared = min(len(output), len(greedy))
    first = next((i for i in range(shared) if output[i] != greedy[i]), shared)
    return greedy, first
