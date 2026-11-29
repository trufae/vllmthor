import argparse
import math
import os
from pydantic import ValidationError

from generation import GenerationOptions
from experiments.runtime.kernels.expert_tiles import TILES


def check_threshold(value):
    return None if value == "all" else int(value)


parser = argparse.ArgumentParser()
parser.add_argument("--revision")
parser.add_argument("--draft-temperature", type=float, help="Give only DSpark proposals a positive temperature (seed 17)")
parser.add_argument("--refresh-upload", choices=("sync", "pinned"), default="sync",
                    help="Transfer rolling shortlist indices from pageable tensors or a single pinned host tensor")
target_adapters = parser.add_mutually_exclusive_group()
target_adapters.add_argument("--target-adapter", help="Load a revision-matched target logit adapter (.safetensors)")
target_adapters.add_argument("--fit-target-adapters", metavar="CASES", help="Fit target adapters from verified fixtures at startup")
parser.add_argument("--proposal-head", help="Collect verified DSpark rankings with 'collect' or load trained JSON weights")
parser.add_argument("--proposal-strength", type=float, default=1.0, help="Multiplier for the trained proposal correction")
parser.add_argument("--proposal-table", action="store_true", help="Precompute the trained candidate corrections at model load")
parser.add_argument("--fitted-span", type=int, choices=(7, 14), help="Verify this many prompt-fitted draft tokens per scoring pass")
parser.add_argument("--fitted-reuse-features", action="store_true", help="Prepare the next draft from causal rows captured during verification")
parser.add_argument("--batch-sessions", type=int, choices=(0, 1, 2, 4),
                    help="Concurrent sequences (4 by default for checked decoding, 0 for serial-only settings)")
parser.add_argument("--batch-wait-ms", type=int, choices=(0, 1, 2, 4), default=0,
                    help="Delay the first step of an idle batch by N milliseconds")
parser.add_argument("--batch-shortlist", choices=("full", "mask", "rows"),
                    help="Use a full draft head or isolate each client's shortlist with masking or indexed Q8")
parser.add_argument("--checkpoint", choices=("Inkling-2-Mini", "TML-d24-varloop-research"), default="Inkling-2-Mini")
parser.add_argument("--loop-passes", type=int, help="Core layer passes for the variable-loop research checkpoint")
parser.add_argument("--context", type=int, default=262144, help="Shared input and output window (default: 256K)")
parser.add_argument("--kv-cache-gib", type=float, help="KV reservation in GiB (2 for short contexts, 16 for 256K)")
parser.add_argument("--attention-kv", choices=("bf16", "global", "all"), default="bf16",
                    help="Store global or all target attention caches as E4M3 on SM110; draft and convolution stay BF16")
parser.add_argument("--teacher", choices=("eager", "target", "dspark"), default="dspark",
                    help="Full-model decoding backend; target captures target-only decode graphs, dspark adds verified proposals")
parser.add_argument("--draft-sampling", choices=("probabilistic", "greedy"), default="greedy",
                    help="Draft proposal sampler for the verified DSpark teacher")
parser.add_argument("--draft-vocab", type=int,
                    help="Use N common and prompt-local tokens in the verified greedy draft head (0 for full)")
parser.add_argument("--draft-code-rows", type=int, default=0,
                    help="Prioritize up to 4096 fitted code token IDs after controls and prompt tokens")
parser.add_argument("--draft-vocab-refresh", type=int, default=0,
                    help="Refresh shortlist rows every N committed tokens using the most recent 256 IDs")
parser.add_argument("--refresh-kernel", choices=("torch", "fused128", "fused256"), default="torch",
                    help="GPU kernel for replacing displaced rows in the rolling draft shortlist")
parser.add_argument("--draft-depth", type=int, choices=(4, 6, 7, 8, 9), default=7,
                    help="Verified proposals per decode block (8/9 extend the seven learned IDs using request history)")
parser.add_argument("--source-verify-width", choices=(0, 32, 64), type=int, default=0,
                    help="Verify visible source spans inside the native request, with seven DSpark tokens on misses")
parser.add_argument("--source-tool-spans", nargs="?", choices=("mixed", "full", "reads", "files"), const="mixed",
                    help="Verify repeated tool arguments with mixed or full-width offers. "
                         "Reads adds earlier numbered file ranges. Files also includes whole-file reads.")
parser.add_argument("--adaptive-depth-window", type=int, default=0,
                    help="Choose four or seven proposals from the last N decode blocks (0 keeps a fixed depth)")
parser.add_argument("--adaptive-depth-cost-ratio", type=float,
                    help="Use a measured seven/four block-time ratio for adaptive width decisions")
parser.add_argument("--draft-selection", choices=("stock", "fused", "audit"), default="stock",
                    help="Local greedy selection kernel; audit compares both on live draft tensors")
parser.add_argument("--draft-metrics", action="store_true",
                    help="Report native verification counters and sample the first 64 target graph replays in /health")
parser.add_argument("--trace-chat-ids", action="store_true", help="Log SHA-256 digests of rendered chat and output IDs")
parser.add_argument("--trace-prompt-ids", metavar="SHA256", action="append", default=[],
                    help="Trace rendered and generated IDs for this benchmark prompt, repeatable for later tool rounds")
parser.add_argument("--trace-vocab-coverage", action="store_true",
                    help="Include actual off-shortlist output counts in fixed-vocabulary chat ID traces")
parser.add_argument("--probe-prefix-cache", action="store_true", help="Enable container-local control for cache experiments")
parser.add_argument("--expert-tiles", default="stock/stock",
                    help="Small NVFP4 gate-up/down Humming tile pair, e.g. n128k128/n128k64")
parser.add_argument("--mxfp8-expert-tiles", default="stock/stock", help="Small MXFP8 gate-up/down Humming tile pair")
parser.add_argument("--source-gate-tile", choices=("stock", "n128k64"), default="stock",
                    help="NVFP4 Humming gate/up tile at exactly 800 expected local routed rows")
parser.add_argument("--decode-alignment", choices=("stock", "small", "wide"),
                    help="Single-launch alignment for up to 64 (small) or 80 (wide) expert routes")
parser.add_argument("--draft-consensus", action="store_true",
                    help="Use unambiguous input continuations inside native verified DSpark proposals")
parser.add_argument("--parallel-tool-calls", action=argparse.BooleanOptionalAction, default=False,
                    help="Allow multiple native tool calls when the client omits parallel_tool_calls")
generation = parser.add_argument_group("generation defaults for requests that omit the field")
generation.add_argument("--sampler", choices=("native", "adaptive", "auto", "in_request", "fitted"), default=argparse.SUPPRESS,
                        help="Native DSpark, adaptive proposals, or source copying after 32 matching text tokens (chat default auto, raw default native)")
generation.add_argument("--copy-max-tokens", type=int, default=argparse.SUPPRESS,
                        help="Maximum teacher-verified tokens per source-copy proposal (48 to 1024)")
generation.add_argument("--copy-policy", choices=("last", "suffix", "cost"), default=argparse.SUPPRESS,
                        help="Select checked source spans by last anchor, longest suffix or measured time saved")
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
quantized = os.environ.get("INKLING2_DRAFT_QUANT") == "int8"
greedy_dspark = args.teacher == "dspark" and args.draft_sampling == "greedy"
batch_decode = (args.teacher in ("dspark", "target") and args.draft_depth == 7 and args.draft_selection == "stock"
                and not (args.draft_vocab_refresh or args.adaptive_depth_window
                         or args.source_verify_width or args.draft_consensus))
serial_only = (not batch_decode or args.draft_temperature is not None or args.proposal_head or args.fit_target_adapters
               or args.fitted_span or args.trace_vocab_coverage or args.draft_code_rows or args.probe_prefix_cache
               or getattr(args, "sampler", "native") not in ("native", "auto")
               or (getattr(args, "check_tokens", None) is not None and getattr(args, "unchecked", 511))
               or getattr(args, "unchecked", 0) or getattr(args, "repair_passes", 0))
if args.batch_sessions is None:
    args.batch_sessions = 0 if serial_only else 4
    if args.batch_sessions and args.batch_shortlist is None and quantized and greedy_dspark and args.draft_vocab != 0:
        args.batch_shortlist = "rows"
if args.batch_shortlist is None:
    args.batch_shortlist = "full"
if args.batch_wait_ms and not args.batch_sessions:
    parser.error("--batch-wait-ms requires --batch-sessions")
if args.batch_shortlist != "full" and not args.batch_sessions:
    parser.error("--batch-shortlist mask/rows requires --batch-sessions")
if args.loop_passes is not None and (args.checkpoint != "TML-d24-varloop-research" or args.loop_passes < 1
                                    or args.teacher != "target"):
    parser.error("--loop-passes requires the research checkpoint, a positive count and --teacher target")
if args.draft_vocab is None:
    local = not args.batch_sessions or args.batch_shortlist != "full"
    args.draft_vocab = 32768 if greedy_dspark and quantized and local else 0
if args.batch_sessions and (not batch_decode or bool(args.draft_vocab) != (args.batch_shortlist != "full")):
    parser.error("--batch-sessions needs a native target or fixed-seven DSpark with a matching batch shortlist")
if args.batch_shortlist == "rows" and os.environ.get("INKLING2_DRAFT_QUANT") != "int8":
    parser.error("indexed shortlist rows require INKLING2_DRAFT_QUANT=int8")
if args.draft_temperature is not None and (not math.isfinite(args.draft_temperature) or args.draft_temperature <= 0
        or args.teacher != "dspark" or args.draft_sampling != "probabilistic" or args.draft_vocab or args.batch_sessions):
    parser.error("--draft-temperature needs a positive value and serial full-vocabulary probabilistic DSpark")
if args.proposal_head and (args.teacher != "dspark" or args.draft_sampling != "greedy" or not args.draft_vocab
                           or args.batch_sessions or args.draft_depth != 7 or args.draft_consensus
                           or args.adaptive_depth_window or args.source_verify_width or args.draft_selection != "stock"):
    parser.error("--proposal-head needs a serial seven-proposal stock greedy shortlist")
if not 0 <= args.proposal_strength <= 4:
    parser.error("--proposal-strength must be between zero and four")
if args.proposal_table and args.proposal_head in (None, "collect"):
    parser.error("--proposal-table requires trained proposal weights")
if args.decode_alignment is None:
    args.decode_alignment = "small" if args.teacher == "dspark" else "stock"
for option, value in (("--expert-tiles", args.expert_tiles), ("--mxfp8-expert-tiles", args.mxfp8_expert_tiles)):
    pairs = value.split("/")
    if len(pairs) != 2 or any(tile != "stock" and tile not in TILES for tile in pairs):
        parser.error(option + " requires two slash-separated choices from stock, " + ", ".join(TILES))
if args.draft_consensus and (args.teacher != "dspark" or args.draft_sampling != "greedy"):
    parser.error("--draft-consensus requires --teacher dspark and --draft-sampling greedy")
if args.draft_vocab and (not 1024 <= args.draft_vocab <= 49152 or args.teacher != "dspark" or args.draft_sampling != "greedy"):
    parser.error("--draft-vocab requires 1024..49152 rows, --teacher dspark and --draft-sampling greedy")
if args.draft_vocab_refresh < 0 or (args.draft_vocab_refresh and not args.draft_vocab):
    parser.error("--draft-vocab-refresh requires a positive interval and a local greedy shortlist")
if args.trace_vocab_coverage and (not args.draft_vocab or args.draft_vocab_refresh or args.batch_sessions):
    parser.error("--trace-vocab-coverage needs a fixed serial draft vocabulary")
if not 0 <= args.draft_code_rows <= 4096 or (args.draft_code_rows and (not args.draft_vocab or args.batch_sessions)):
    parser.error("--draft-code-rows requires 0..4096 ranked tokens and a serial local draft vocabulary")
if args.refresh_upload != "sync" and not args.draft_vocab_refresh:
    parser.error("--refresh-upload pinned requires a rolling draft vocabulary")
if args.refresh_kernel != "torch" and not args.draft_vocab_refresh:
    parser.error("a fused refresh kernel requires --draft-vocab-refresh")
if args.draft_selection != "stock" and not args.draft_vocab:
    parser.error("--draft-selection fused/audit requires a local --draft-vocab")
if args.draft_depth != 7 and (args.teacher != "dspark" or args.draft_sampling != "greedy" or args.draft_consensus):
    parser.error("experimental --draft-depth requires greedy DSpark with draft consensus disabled")
if args.adaptive_depth_window < 0 or (args.adaptive_depth_window and (
        args.teacher != "dspark" or args.draft_sampling != "greedy" or args.draft_depth != 7 or args.draft_consensus)):
    parser.error("--adaptive-depth-window requires a positive window, greedy seven-proposal DSpark and disabled consensus")
if args.adaptive_depth_cost_ratio is not None and (not args.adaptive_depth_window
        or not math.isfinite(args.adaptive_depth_cost_ratio) or args.adaptive_depth_cost_ratio <= 0):
    parser.error("--adaptive-depth-cost-ratio requires a positive finite ratio and --adaptive-depth-window")
if args.draft_metrics and args.teacher != "dspark":
    parser.error("--draft-metrics requires --teacher dspark")
if any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value) for value in args.trace_prompt_ids):
    parser.error("--trace-prompt-ids expects a lowercase SHA-256 digest")
if args.probe_prefix_cache and (args.batch_sessions or args.context <= 8192):
    parser.error("--probe-prefix-cache needs a serial server with prefix caching enabled")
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
if args.source_tool_spans and not args.source_verify_width:
    parser.error("--source-tool-spans requires --source-verify-width")
if args.source_verify_width:
    defaults.setdefault("sampler", "in_request")
elif defaults.get("sampler") == "in_request":
    parser.error("the in_request sampler requires --source-verify-width")
if args.fitted_span:
    if args.batch_sessions or args.teacher != "dspark":
        parser.error("--fitted-span requires the serial DSpark teacher")
    defaults.setdefault("sampler", "fitted")
elif defaults.get("sampler") == "fitted" or args.fitted_reuse_features:
    parser.error("the fitted sampler and feature reuse require --fitted-span")
if args.teacher == "target" or args.batch_sessions:
    defaults.setdefault("unchecked", 0)
if "max_tokens" in defaults and options.max_tokens >= args.context:
    parser.error("--max-tokens must leave room for the prompt inside --context")
if "max_tokens" not in defaults and options.max_tokens >= args.context:
    defaults["max_tokens"] = min(128, args.context // 2)

from target import Target
from service import serve

target = Target(args.revision, args.context, kv_gib, args.teacher, args.draft_sampling, args.draft_vocab,
                args.decode_alignment, args.draft_consensus, args.draft_selection, args.draft_metrics, args.draft_depth,
                args.draft_vocab_refresh, args.adaptive_depth_window, args.expert_tiles,
                args.checkpoint, args.loop_passes, args.attention_kv, args.source_verify_width, args.refresh_kernel,
                args.batch_sessions, args.batch_shortlist, args.proposal_head, args.proposal_strength, args.target_adapter,
                args.draft_temperature, args.refresh_upload, mxfp8_expert_tiles=args.mxfp8_expert_tiles,
                draft_code_rows=args.draft_code_rows, adaptive_depth_cost_ratio=args.adaptive_depth_cost_ratio,
                source_tool_spans=args.source_tool_spans, source_gate_tile=args.source_gate_tile, proposal_table=args.proposal_table)
if args.fit_target_adapters:
    from experiments.runtime.fit_target_adapter import fit_target_adapters
    target.adapter_fit = fit_target_adapters(target, args.fit_target_adapters, "/tmp/light-target-fit")
print("Target ready", flush=True)
target.fitted_span = args.fitted_span
target.fitted_reuse_features = args.fitted_reuse_features
target.trace_prompt_digests = tuple(dict.fromkeys(args.trace_prompt_ids))
target.trace_chat_ids = bool(args.trace_chat_ids or args.probe_prefix_cache or
                             args.trace_vocab_coverage or args.trace_prompt_ids)
target.trace_vocab_coverage = args.trace_vocab_coverage
if args.probe_prefix_cache:
    from experiments.runtime.cache_probe import install
    install()
    target.cache_probe = True
serve(target, args.context, defaults, args.parallel_tool_calls, args.batch_wait_ms)
