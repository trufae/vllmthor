"""Exercise Inkling's installed DFlash input kernel through its actual propose method."""

import _light_path

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.runtime.draft_noise import applied_noise, draft_noise
from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator


def check(device):
    def integers(count):
        return torch.zeros(count, dtype=torch.int32, device=device)

    def initialize(spec):
        spec.temperature = torch.zeros(2, device=device)
        spec.seeds = torch.zeros(2, dtype=torch.int64, device=device)
        spec.use_draft_logits = True
        spec.draft_logits = object()
        spec.context_kv_only = True
        spec.num_query_per_req, spec.num_speculative_steps = 8, 7
        spec.max_num_reqs, spec.max_num_tokens = 2, 16
        spec.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32))
        spec.parallel_drafting_token_id = 1
        spec.sample_from_anchor = False
        spec.pcp_manager = None
        spec.draft_kv_cache_group_id, spec.draft_kv_cache_group_ids = 0, [0]
        spec.attn_groups = [[SimpleNamespace(kernel_block_stride=None)]]
        spec.dcp_size = 1
        spec.block_tables = SimpleNamespace(block_sizes=[16], cp_rank=0, cp_interleave=1, slot_mappings=[integers(16)],
                                            input_block_tables=[torch.ones((2, 2), dtype=torch.int32, device=device)])
        spec._context_slot_mappings = [integers(16)]
        spec.context_positions = integers(16)
        spec.sample_indices, spec.sample_pos, spec.sample_idx_mapping = (integers(14) for _ in range(3))
        spec.input_buffers = SimpleNamespace(input_ids=integers(16), positions=integers(16),
                                             is_padding=torch.zeros(16, dtype=torch.bool, device=device),
                                             query_start_loc=integers(3), seq_lens=integers(2))
        spec.draft_tokens = integers(14).view(2, 7)
        spec._store_hidden_states = lambda *args: None
        spec._precompute_context_kv = lambda *args: None

    batch = SimpleNamespace(num_reqs=1, num_tokens=1, seq_lens_cpu_upper_bound=np.array([1]),
                            idx_mapping_np=np.array([1]), num_scheduled_tokens=np.array([1]),
                            positions=integers(1), query_start_loc=torch.tensor([0, 1], device=device),
                            idx_mapping=torch.tensor([1], device=device))
    temperatures = torch.zeros(2, device=device)
    seeds = torch.tensor([2, 11], device=device)
    records = []
    with patch.object(Inkling2DSparkSpeculator, "__init__", initialize):
        for value in (None, .08, .25):
            with (draft_noise(value) if value is not None else nullcontext()):
                spec = Inkling2DSparkSpeculator()
            arguments = dict(input_batch=batch, attn_metadata={}, slot_mappings={}, last_hidden_states=None,
                             aux_hidden_states=None, num_sampled=integers(1), num_rejected=integers(1),
                             last_sampled=integers(2), next_prefill_tokens=integers(2),
                             temperature=temperatures, seeds=seeds)
            # The installed runner passes these positionally during generation and by name for dummy runs.
            spec.propose(**arguments, dummy_run=True)
            if value is not None:
                assert applied_noise(SimpleNamespace(model_runner=SimpleNamespace(speculator=spec)))["temperature"] == value
            spec.propose(*arguments.values())
            actual = spec.temperature.tolist()
            actual_seeds = spec.seeds.tolist()
            if (not np.allclose(actual, [0, value or 0]) or actual_seeds != [0, 11 if value is None else 17]
                    or temperatures.tolist() != [0, 0] or seeds.tolist() != [2, 11]):
                raise AssertionError((value, actual, actual_seeds))
            records.append(dict(requested=value, draft=actual, draft_seeds=actual_seeds,
                                target=temperatures.tolist(), target_seeds=seeds.tolist()))
    return dict(device=device, request_slot=1, records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    args.output.write_text(json.dumps(check(args.device), indent=2) + "\n")
