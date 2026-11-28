import argparse
import os
from pydantic import ValidationError

from generation import GenerationOptions


def check_threshold(value):
    return None if value == "all" else int(value)


parser = argparse.ArgumentParser()
parser.add_argument("--revision")
parser.add_argument("--context", type=int, default=262144, help="Shared input and output window (default: 256K)")
parser.add_argument("--kv-cache-gib", type=float, help="KV reservation in GiB (2 for short contexts, 16 for 256K)")
parser.add_argument("--teacher", choices=("eager", "dspark"), default="dspark",
                    help="Full-model decoding backend; dspark uses native verified speculation and decode CUDA graphs")
parser.add_argument("--draft-sampling", choices=("probabilistic", "greedy"), default="greedy",
                    help="Draft proposal sampler for the verified DSpark teacher")
parser.add_argument("--draft-vocab", type=int,
                    help="Use N common and prompt-local tokens in the verified greedy draft head (0 for full)")
parser.add_argument("--draft-depth", type=int, choices=(4, 6, 7, 8, 9), default=7,
                    help="Verified proposals per decode block (8/9 extend the seven learned IDs using request history)")
parser.add_argument("--draft-selection", choices=("stock", "fused", "audit"), default="stock",
                    help="Local greedy selection kernel; audit compares both on live draft tensors")
parser.add_argument("--draft-metrics", action="store_true",
                    help="Report native verification counters and sample the first 64 target graph replays in /health")
parser.add_argument("--decode-alignment", choices=("stock", "small", "wide"),
                    help="Single-launch alignment for up to 64 (small) or 80 (wide) expert routes")
parser.add_argument("--draft-consensus", action="store_true",
                    help="Use unambiguous input continuations inside native verified DSpark proposals")
parser.add_argument("--parallel-tool-calls", action=argparse.BooleanOptionalAction, default=False,
                    help="Allow multiple native tool calls when the client omits parallel_tool_calls")
generation = parser.add_argument_group("generation defaults for requests that omit the field")
generation.add_argument("--sampler", choices=("native", "adaptive", "auto"), default=argparse.SUPPRESS,
                        help="Native DSpark, adaptive proposals, or source copying after 32 matching text tokens (chat default auto, raw default native)")
generation.add_argument("--copy-max-tokens", type=int, default=argparse.SUPPRESS,
                        help="Maximum teacher-verified tokens per source-copy proposal (48 to 1024)")
generation.add_argument("--max-tokens", type=int, default=argparse.SUPPRESS,
                        help="Default output budget per response (8192, or up to 128 for test contexts of 8192 or less)")
generation.add_argument("--unchecked", type=int, default=argparse.SUPPRESS,
                        help="Draft tokens between teacher refreshes, or 0 for full teacher decoding (built-in: 511)")
generation.add_argument("--seed-tokens", type=int, default=argparse.SUPPRESS,
                        help="Initial teacher tokens before drafting (built-in: 1)")
generation.add_argument("--check-tokens", type=check_threshold, metavar="all|N", default=argparse.SUPPRESS,
                        help="Check whole proposals up to N tokens, 0 disables, all requires teacher-greedy output (default)")
generation.add_argument("--repair-passes", type=int, default=argparse.SUPPRESS,
                        help="Number of draft repair sweeps, 0 to 8 (built-in: 0)")
generation.add_argument("--repair-gap", type=float, default=argparse.SUPPRESS,
                        help="Minimum logit gap to trigger a repair (built-in: 2.0)")
args = parser.parse_args()
if args.draft_vocab is None:
    quantized = os.environ.get("INKLING2_DRAFT_QUANT") == "int8"
    args.draft_vocab = 32768 if args.teacher == "dspark" and args.draft_sampling == "greedy" and quantized else 0
if args.decode_alignment is None:
    args.decode_alignment = "small" if args.teacher == "dspark" else "stock"
if args.draft_consensus and (args.teacher != "dspark" or args.draft_sampling != "greedy"):
    parser.error("--draft-consensus requires --teacher dspark and --draft-sampling greedy")
if args.draft_vocab and (not 1024 <= args.draft_vocab <= 49152 or args.teacher != "dspark" or args.draft_sampling != "greedy"):
    parser.error("--draft-vocab requires 1024..49152 rows, --teacher dspark and --draft-sampling greedy")
if args.draft_selection != "stock" and not args.draft_vocab:
    parser.error("--draft-selection fused/audit requires a local --draft-vocab")
if args.draft_depth != 7 and (args.teacher != "dspark" or args.draft_sampling != "greedy" or args.draft_consensus):
    parser.error("experimental --draft-depth requires greedy DSpark with draft consensus disabled")
if args.draft_metrics and args.teacher != "dspark":
    parser.error("--draft-metrics requires --teacher dspark")
if args.context < 32 or args.context > 1048576:
    parser.error("context must be between 32 and 1048576")
kv_gib = args.kv_cache_gib if args.kv_cache_gib is not None else (16 if args.context > 8192 else 2)
if not 0 < kv_gib <= 120:
    parser.error("kv-cache-gib must be positive and fit this Thor")
try:
    options = GenerationOptions(**{k: v for k, v in vars(args).items() if k in GenerationOptions.model_fields})
except ValidationError as error:
    parser.error(str(error))
defaults = options.model_dump(exclude_unset=True)
if "max_tokens" in defaults and options.max_tokens >= args.context:
    parser.error("--max-tokens must leave room for the prompt inside --context")
if "max_tokens" not in defaults and options.max_tokens >= args.context:
    defaults["max_tokens"] = min(128, args.context // 2)

from target import Target
from service import serve

target = Target(args.revision, args.context, kv_gib, args.teacher, args.draft_sampling, args.draft_vocab,
                args.decode_alignment, args.draft_consensus, args.draft_selection, args.draft_metrics, args.draft_depth)
print("Target ready", flush=True)
serve(target, args.context, defaults, args.parallel_tool_calls)
