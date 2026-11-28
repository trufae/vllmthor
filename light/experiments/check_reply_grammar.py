"""Check native marker dispatch and wrong-but-valid values using the actual Inkling tokenizer."""

import _light_path

import argparse
from hashlib import sha256
import json
from time import perf_counter
from pathlib import Path

import xgrammar as xgr
from transformers import AutoTokenizer
from vllm.renderers.inkling import _HfBackedTmlTokenizer

from reply_grammar import native_grammar, without_root_title
from pmai_claim_benchmark import answer_contract, standalone_object


def recorded_tools(compiler, render, capture, reports):
    from pmai_shortlist_repair_benchmark import digest

    schemas = json.loads(capture.read_text())["tool_schemas"]
    grammar = compiler.compile_structural_tag(native_grammar(render, schemas, None))
    tool = render.encode_special("<|content_invoke_tool_json|>")
    end = render.encode_special("<|end_message|>")
    rows = []
    for path in reports:
        trial = json.loads(path.read_text())
        trace = trial["trace"]
        ids = trace["output"]
        if not trial["condition_met"] or digest(ids) != trace["output_sha256"]:
            raise ValueError(f"Unmatched repair trace in {path}")
        matcher = xgr.GrammarMatcher(grammar)
        rejected = next((i for i, token in enumerate(ids) if not matcher.accept_token(token)), None)
        start = ids.index(tool) if tool in ids else None
        closed = start is not None and end in ids[start + 1:]
        can_close = matcher.accept_token(end) if start is not None and not closed and rejected is None else None
        rows.append(dict(source=path.name, output_sha256=trace["output_sha256"], output_tokens=len(ids),
                         tool_start=start, closed_in_output=closed, first_rejected=rejected,
                         accepts_message_end_at_cutoff=can_close))
    return dict(schema_source=capture.name, schemas=sorted(schemas), traces=rows)


def recorded_answers(compiler, render, path):
    """Test the returned text separately from the same values in each key order."""
    report = json.loads(path.read_text())
    start, end = (render.encode_special(t) for t in ("<|content_text|>", "<|end_message|>"))
    rows = []
    for case in report["runs"]:
        fields = list(case["expected"])
        if ", ".join(fields) not in case["prompt"]:
            raise ValueError("The schema fields no longer match the requested output order")
        schema = answer_contract(case["expected"])
        # Pocket Mai's JSON encoder sorts dictionary keys on the wire.
        wire = json.loads(json.dumps(schema, sort_keys=True))
        value = standalone_object(case["answer"])
        texts = {"returned": case["answer"]}
        if isinstance(value, dict) and set(value) == set(fields):
            for order, keys in (("requested", fields), ("alphabetical", sorted(fields))):
                texts[order] = json.dumps({k: value[k] for k in keys}, ensure_ascii=False, separators=(",", ":"))
        accept = {}
        for name in ("stock", "required_order"):
            layout = native_grammar(render, {}, wire, preserve_required_order=name == "required_order")
            grammar = compiler.compile_structural_tag(layout)
            accept[name] = {}
            for sample, text in texts.items():
                matcher = xgr.GrammarMatcher(grammar)
                accept[name][sample] = matcher.accept_token(start) and matcher.accept_string(text) and matcher.accept_token(end)
        rows.append(dict(case=case["case"], passed=case["grade"]["passed"], requested_keys=fields,
                         returned_keys=list(value) if isinstance(value, dict) else None, accepts=accept))
    return dict(source=path.name, cases=rows)


def compile_times(info, render, answers, schema_capture, threads, cache_mb):
    cases = json.loads(answers.read_text())["runs"]
    tools = json.loads(schema_capture.read_text())["tool_schemas"]
    modes = {}
    for mode in ("tools", "answers", "both"):
        compiler = xgr.GrammarCompiler(info, max_threads=threads, cache_limit_bytes=cache_mb*1024*1024)
        seen, timing = set(), []
        for case in cases:
            layout = native_grammar(render, tools if mode != "answers" else {},
                                    answer_contract(case["expected"]) if mode != "tools" else None)
            start = perf_counter()
            compiler.compile_structural_tag(layout)
            first = perf_counter()
            compiler.compile_structural_tag(layout)
            repeat = perf_counter()
            timing.append(dict(case=case["case"], new_layout=layout not in seen, first_ms=round((first-start)*1000, 3),
                               immediate_repeat_ms=round((repeat-first)*1000, 3)))
            seen.add(layout)
        modes[mode] = timing
    return dict(threads=threads, cache_mb=cache_mb, vocab_size=info.vocab_size, answers=answers.name,
                tools=schema_capture.name, modes=modes)


def title_replay(compiler, render, path):
    cases = json.loads(path.read_text())["runs"]
    marker, end = (render.encode_special(k) for k in ("<|content_text|>", "<|end_message|>"))
    rows = []
    for case in cases:
        base = answer_contract(case["expected"])
        baseline = native_grammar(render, {}, base, True)
        layouts = {}
        for title in ("List declarations A", "List declarations B"):
            schema = dict(base, title=title)
            raw = native_grammar(render, {}, schema, True)
            compact = native_grammar(render, {}, without_root_title(schema), True)
            if compact != baseline or raw == compact or schema["title"] != title:
                raise ValueError("Unexpected change to the grammar or original schema")
            outcomes = []
            for spec in (raw, compact):
                matcher = xgr.GrammarMatcher(compiler.compile_structural_tag(spec))
                outcomes.append(matcher.accept_token(marker) and matcher.accept_string(case["answer"]) and matcher.accept_token(end))
            if outcomes[0] != outcomes[1]:
                raise ValueError(f"Title removal changed acceptance on {case['case']}")
            layouts[title] = dict(raw_sha256=sha256(raw.encode()).hexdigest(), accepted=outcomes[0])
        rows.append(dict(case=case["case"], canonical_sha256=sha256(baseline.encode()).hexdigest(), titles=layouts))
    schema = dict(type="object", title="Metadata", properties={"title": {"enum": ["A"]}}, required=["title"],
                  additionalProperties=False)
    program = compiler.compile_structural_tag(native_grammar(render, {}, without_root_title(schema), True))
    controls = {}
    for value in ("A", "B"):
        matcher = xgr.GrammarMatcher(program)
        controls[value] = (matcher.accept_token(marker) and matcher.accept_string(json.dumps({"title": value}))
                           and matcher.accept_token(end))
    if controls != {"A": True, "B": False}:
        raise ValueError("A real property named title lost its constraint")
    return dict(source=path.name, cases=rows, title_property_enum=controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capture", type=Path, help="Pocket Mai dispatch report containing the advertised schemas")
    parser.add_argument("--repairs", type=Path, nargs="+", help="Saved Pocket Mai repair reports with output IDs")
    parser.add_argument("--answers", type=Path, help="Replay real visible JSON replies with both property orders")
    parser.add_argument("--titles", type=Path, help="Replay real answers across two display titles and their common grammar")
    parser.add_argument("--time-compile", type=Path, help="Use these captured tool schemas to time the answer workload's actual grammar layouts")
    args = parser.parse_args()
    if bool(args.capture) != bool(args.repairs):
        parser.error("--capture and --repairs must be used together")
    if args.time_compile and not args.answers:
        parser.error("--time-compile requires --answers")
    hub = Path("/root/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini")
    revision = (hub / "refs/main").read_text().strip()
    tok = AutoTokenizer.from_pretrained(hub / "snapshots" / revision, local_files_only=True)
    render = _HfBackedTmlTokenizer(tok, split_special_tokens=True)
    end = render.encode_special("<|end_message|>")
    vt, tool = (render.encode_special(t) for t in ("<|content_text|>", "<|content_invoke_tool_json|>"))
    info = xgr.TokenizerInfo.from_huggingface(tok)
    timings = {}
    if args.time_compile:
        from vllm import envs
        config = json.loads((hub / "snapshots" / revision / "config.json").read_text())
        full_vocab = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=config["text_config"]["vocab_size"])
        for threads in (1, 8):
            timings[str(threads)] = compile_times(full_vocab, render, args.answers, args.time_compile, threads,
                                                  envs.VLLM_XGRAMMAR_CACHE_MB)
    compiler = xgr.GrammarCompiler(info, max_threads=1)
    schema = dict(type="object", properties={"n": {"type": "integer"}}, required=["n"], additionalProperties=False)
    encoded = native_grammar(render, {"read": schema}, schema)
    grammar = compiler.compile_structural_tag(encoded)
    rows = []
    for case, trigger, body, expect in (("visible integer", vt, '{"n":7}', True),
                                         ("wrong but valid value", vt, '{"n":-19}', True),
                                         ("wrong type", vt, '{"n":"seven"}', False),
                                         ("valid tool", tool, '{"name":"read","args":{"n":3}}', True),
                                         ("unknown tool", tool, '{"name":"invent","args":{"n":3}}', False),
                                         ("missing argument", tool, '{"name":"read","args":{}}', False)):
        matcher = xgr.GrammarMatcher(grammar)
        accepted = (matcher.accept_token(trigger) and matcher.accept_string(body) and matcher.accept_token(end))
        rows.append(dict(case=case, accepts=accepted, expected=expect))
    result = dict(revision=revision, cases=rows)
    if args.titles:
        result["title_replay"] = title_replay(compiler, render, args.titles)
    if args.repairs:
        result["recorded_tools"] = recorded_tools(compiler, render, args.capture, args.repairs)
    if args.answers:
        result["recorded_answers"] = recorded_answers(compiler, render, args.answers)
    if timings:
        result["compiler_timing"] = timings
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if any(r["accepts"] != r["expected"] for r in rows):
        raise SystemExit("Token grammar failed its native marker checks")


if __name__ == "__main__":
    main()
