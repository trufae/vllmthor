"""Check draft attention, the restricted target and fused policy on an idle Thor."""

from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
import sysconfig
import tempfile
from types import SimpleNamespace as NS

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer
import torch

import thor_latin
from thor_dflash2 import DIGESTS, RUNNER, SCREEN, transform
from thor_verify import try_policy

BASE = Path(sysconfig.get_path("purelib"))


def check_policy():
    # Exercise the exact reference code in the pinned, unmodified container.
    source = (BASE / RUNNER).read_bytes()
    assert sha256(source).hexdigest() == DIGESTS[RUNNER]
    state = {}
    env = dict(
        torch=torch,
        _AVW_S=state,
        _avw_init=lambda _: True,
        _AVW_TH0=0.03,
        _AVW_TH1=0.03,
    )
    exec(source[source.index(b"def _avw_policy(") :], env)
    reference = env["_avw_policy"]
    total = 0
    for n in (1, 2, 4, 4096):
        slots = torch.randperm(n, dtype=torch.int32, device="cuda")
        batch = NS(num_reqs=n, idx_mapping=slots)
        temps = torch.rand(n, device="cuda")
        temps[::3] = 0
        scores = torch.randn(n, 7, 16, device="cuda") * 3
        scores[:, :, 15] = -torch.inf
        ids = torch.randint(0, 248320, scores.shape, device="cuda")
        tokens = ids[slots.long(), :, 0].contiguous()
        tokens[::5] = -1  # missing candidate uses the highest probability
        cs = NS(scores=scores, cached_candidate_ids=ids)
        spec = NS(candidate_sampler=cs)
        runner = NS(
            speculator=spec, sampler=NS(sampling_states=NS(temperature=NS(gpu=temps)))
        )
        state["policyL"] = torch.empty(n, dtype=torch.int32, device="cuda")
        out = torch.empty_like(state["policyL"])
        for spec.draft_logits in (None, NS(row_mapping=None)):
            reference(runner, batch, tokens)
            assert try_policy(runner, batch, tokens, out, 0.03, 0.03)
            torch.testing.assert_close(out, state["policyL"], rtol=0, atol=0)
            total += n
        if n == 4:
            for label, fn in [
                ("eager", lambda: reference(runner, batch, tokens)),
                ("fused", lambda: try_policy(runner, batch, tokens, out, 0.03, 0.03)),
            ]:
                start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start.record()
                for _ in range(500):
                    fn()
                end.record()
                end.synchronize()
                print(label, round(start.elapsed_time(end) * 2, 2), "us per call")
        spec.draft_logits.row_mapping = slots
        assert not try_policy(runner, batch, tokens, out, 0.03, 0.03)
    print(f"Matched {total:,} verification widths")


def check_screen(root, tmp):
    thor_latin.configure_latin(compact=True)
    sys.modules["mjolnir.thor_latin"] = thor_latin
    test = tmp / "compact_screen.py"
    test.write_text(transform((BASE / SCREEN).read_bytes(), SCREEN, compact=True))
    cls = runpy.run_path(str(test))["ScreenedLMHead"]
    index = json.loads((root / "model.safetensors.index.json").read_bytes())
    with safe_open(
        root / index["weight_map"]["lm_head.weight"], framework="pt", device="cuda:0"
    ) as f:
        weight = f.get_tensor("lm_head.weight")
    head = cls(weight, len(weight), 32, 32)
    ids = head.token_ids
    assert head.w_fp8.shape == (thor_latin.COMPACT_ROWS, 2048)
    kept = set(ids.tolist())
    tokenizer = Tokenizer.from_file(str(root / "tokenizer-compat/tokenizer.json"))
    assert set(range(256)).issubset(kept)
    assert set(tokenizer.get_added_tokens_decoder()).issubset(kept)
    assert set(tokenizer.encode("JETSON-42").ids).issubset(kept)
    for token_id in tokenizer.get_vocab().values():
        if token_id < 256:
            continue
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if text.isascii():
            assert token_id in kept, (token_id, text)
        if any(0x4E00 <= ord(c) <= 0x9FFF for c in text):
            assert token_id not in kept
    excluded = torch.ones(len(weight), dtype=torch.bool, device="cuda")
    excluded[ids] = False
    for n, k in ((1, 1), (8, 20), (16, 22), (32, 32)):
        x = torch.randn(n, 2048, device="cuda", dtype=weight.dtype)
        actual = head(x, k)
        assert actual.shape == (n, len(weight)) and actual[:, excluded].isneginf().all()
        expected = torch.nn.functional.linear(x, weight)
        expected[:, excluded] = -torch.inf
        top = expected.topk(k).indices
        assert actual.gather(1, top).isfinite().all()
        mask = actual.isfinite()
        torch.testing.assert_close(actual[mask], expected[mask], rtol=0.01, atol=1e-4)
        print(f"Screen retained all top {k} tokens on {n} rows")
    check_sampling(ids, actual)


def check_sampling(ids, logits):
    from vllm.v1.worker.gpu.sample.states import SamplingStates

    states = SamplingStates.__new__(SamplingStates)
    states.vocab_size = logits.shape[1]
    states.top_k = NS(
        np=np.array([20]), gpu=torch.tensor([20], dtype=torch.int32, device="cuda")
    )
    states.top_p = NS(np=np.array([0.95]), gpu=torch.tensor([0.95], device="cuda"))
    mapped = torch.zeros(logits.shape[0], dtype=torch.int32, device="cuda")
    idx = np.array([0])

    def sample():
        return states.apply_top_k_top_p(logits.float(), mapped, idx)

    reference = sample()
    thor_latin.install_compact_sampling()
    states._thor_ids = ids
    torch.testing.assert_close(sample(), reference, rtol=0, atol=0)
    states._thor_ids = None
    torch.testing.assert_close(sample(), reference, rtol=0, atol=0)
    print("Matched sampled masks and fallback on global token IDs")


def check_attention():
    """Compare paged BF16 draft attention with direct causal FP32 attention."""
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    # Eight queries, 16 Q / 2 KV heads, a 2,048-token sliding window and
    # 64-token pages. Reuse buffers, scrambling physical pages between calls.
    q = torch.randn(32, 16, 128, dtype=torch.bfloat16, device="cuda")
    k, v = torch.randn(2, 137, 64, 2, 128, dtype=q.dtype, device="cuda")
    table = torch.zeros(4, 8192, dtype=torch.int32, device="cuda")
    scratch = torch.empty(32, 16, 16, 128, device="cuda")
    stats = torch.empty(2, 32, 16, 16, device="cuda")
    starts = torch.arange(5, dtype=torch.int32, device="cuda") * 8
    scale = 128**-0.5
    worst = 0.0
    for lengths in ([64], [65, 2048], [8, 63, 2049, 524288], [127, 8193, 524287, 36]):
        n = len(lengths)
        table.zero_()
        pages = torch.randperm(136, device="cuda").view(4, 34) + 1
        references = []
        for i, length in enumerate(lengths):
            first = max(0, length - 2048 - 7)
            lo, hi = first // 64, (length + 63) // 64
            table[i, lo:hi] = pages[i, : hi - lo]
            pos = torch.arange(first, length, device="cuda")
            block = table[i, pos // 64]
            keys, values = (
                t[block, pos % 64].float().repeat_interleave(8, dim=1) for t in (k, v)
            )
            scores = (
                torch.einsum("qhd,khd->hqk", q[8 * i : 8 * i + 8].float(), keys) * scale
            )
            dist = pos[-8:, None] - pos[None, :]
            scores.masked_fill_((dist < 0) | (dist >= 2048), -torch.inf)
            references.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), values))
        ref = torch.cat(references)
        out = torch.empty_like(q[: n * 8])
        unified_attention(
            q=q[: n * 8],
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=starts[: n + 1],
            max_seqlen_q=8,
            seqused_k=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
            max_seqlen_k=max(lengths),
            softmax_scale=scale,
            causal=True,
            window_size=(2047, 0),
            block_table=table[:n],
            softcap=0.0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            use_td=False,
            seq_threshold_3D=32,
            num_par_softmax_segments=16,
            softmax_segm_output=scratch,
            softmax_segm_max=stats[0],
            softmax_segm_expsum=stats[1],
        )
        error = (out.float() - ref).norm() / ref.norm()
        assert error < 0.01, (lengths, error)
        worst = max(worst, error.item())
    print(f"Draft sliding attention worst relative L2 error {worst:.3%}")


if __name__ == "__main__":
    torch.manual_seed(42)
    root = Path(os.environ["HF_HUB_CACHE"]) / thor_latin.TOKENIZER
    with torch.inference_mode(), tempfile.TemporaryDirectory() as tmp:
        check_policy()
        check_screen(root.parent.parent, Path(tmp))
        check_attention()
