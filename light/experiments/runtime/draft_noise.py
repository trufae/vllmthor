"""Hold target sampling at zero and set a reproducible temperature on DSpark proposals."""

from contextlib import contextmanager
from math import isclose
from unittest.mock import patch

import torch


@contextmanager
def draft_noise(temperature, seed=17):
    from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator

    initialize = Inkling2DSparkSpeculator.__init__

    def setup(spec, *args, **kwargs):
        initialize(spec, *args, **kwargs)
        if not spec.use_draft_logits:
            raise ValueError("A separate draft temperature requires probabilistic draft logits")
        local_temperature = torch.full_like(spec.temperature, temperature)
        local_seeds = torch.full_like(spec.seeds, seed)
        propose = spec.propose
        observed = False

        def propose_with_noise(input_batch, attn_metadata, slot_mappings, last_hidden_states,
                               aux_hidden_states, num_sampled, num_rejected, last_sampled,
                               next_prefill_tokens, temperature, seeds, **options):
            nonlocal observed
            # DFlash copies these inputs into its sampler buffers in a fused kernel.
            result = propose(input_batch, attn_metadata, slot_mappings, last_hidden_states,
                             aux_hidden_states, num_sampled, num_rejected, last_sampled,
                             next_prefill_tokens, local_temperature, local_seeds, **options)
            if spec.light_noise_ready and not observed and not options.get("dummy_run") and input_batch.num_reqs:
                slot = int(input_batch.idx_mapping_np[0])
                actual = spec.temperature[slot].item()
                actual_seed = spec.seeds[slot].item()
                expected = spec.light_draft_noise["temperature"]
                if not isclose(actual, expected, rel_tol=1e-5) or actual_seed != seed:
                    raise RuntimeError(f"DSpark sampler received temperature {actual} and seed {actual_seed}")
                print(f"DSpark sampling buffers: draft_temperature={actual} draft_seed={actual_seed} "
                      f"target_temperature={temperature[slot].item()}", flush=True)
                observed = True
            return result

        spec.propose = propose_with_noise
        spec.light_noise_ready = False
        spec.light_draft_noise = dict(temperature=temperature, seed=seed, input_path="dflash_propose")

    with patch.object(Inkling2DSparkSpeculator, "__init__", setup):
        yield


def applied_noise(worker):
    spec = worker.model_runner.speculator
    if spec.draft_logits is None:
        raise RuntimeError("The loaded speculator has no probabilistic logits cache")
    # LLM initialization runs a non-dummy synthetic request at target temperature 0.9.
    spec.light_noise_ready = True
    return spec.light_draft_noise


@torch.inference_mode()
def check_sampling():
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    positions = torch.arange(256, device="cuda", dtype=torch.int64)
    mapping = torch.zeros_like(positions, dtype=torch.int32)
    seed = torch.tensor([17], device="cuda", dtype=torch.int64)
    logits = torch.full((len(positions), 256), -20., device="cuda", dtype=torch.float32)
    logits[:, :3] = torch.tensor([0., -.08, -.23], device="cuda")
    counts = {}
    for value in (0., .08, .25):
        temperature = torch.tensor([value], device="cuda")
        ids = gumbel_sample(logits, mapping, temperature, seed, positions, True, True)
        again = gumbel_sample(logits, mapping, temperature, seed, positions, True, True)
        if not torch.equal(ids, again) or ((ids != 0).any().item() != (value > 0)):
            raise ValueError(f"Failed reproducible draft sampling at temperature {value}")
        counts[str(value)] = torch.bincount(ids.long(), minlength=3).tolist()
    return dict(device=torch.cuda.get_device_name(), positions=len(positions), seed=17,
                leading_logits=[0, -.08, -.23], other_logit=-20, token_counts=counts)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    p = argparse.ArgumentParser(description="Check the pinned GPU proposal sampler on near-tied logits")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(check_sampling(), indent=2) + "\n")
