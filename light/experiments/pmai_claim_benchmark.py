#!/usr/bin/env python3
"""Grade independently checkable repository facts in actual Pocket Mai turns."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

from patch_benchmark import run_pmai, trial_directory
from pmai_benchmark import agent_config, benchmark_health


# Each fixture exposes the same pinned public header, implementation and tests in every arm.
REPOS = {
    "sdb": ("a74d2da56c06d59a486ca8bed30f52e625aec91c",
            ["include/sdb/sdb.h", "src/array.c", "test/unit/test_array.c"]),
    "radare2": ("8c1f4cd02c25efa5a6cd6e3a2dced89e2be88e9a",
                ["libr/include/r_list.h", "libr/util/list.c", "test/unit/test_list.c"]),
}
CASES = [
    ("sdb-count", "sdb", "For sdb_array_length and sdb_array_size, identify the helper called by each. "
     "Is sdb_array_length_fast declared in the supplied public header?",
     {"length_helper": "sdb_alen_ignore_empty", "size_helper": "sdb_alen", "fast_declared": False},
     ["sdb_array_length", "sdb_array_size", "sdb_array_length_fast"]),
    ("sdb-number", "sdb", "For sdb_array_get_num, give its public return type, third argument name, "
     "and return value for a missing key. Is sdb_array_get_uint64 declared in the supplied public header?",
     {"return_type": "ut64", "third_arg": "idx", "missing": 0, "uint64_declared": False},
     ["sdb_array_get_num", "sdb_array_get_uint64"]),
    ("r2-list", "radare2", "Which function returns the iterator at index n and which returns the element's "
     "data? Is r_list_at_index declared in the supplied public header?",
     {"iterator_function": "r_list_get_nth", "data_function": "r_list_get_n", "at_index_declared": False},
     ["r_list_get_nth", "r_list_get_n", "r_list_at_index"]),
    ("r2-append", "radare2", "For r_list_append, give its public return type and second argument name. "
     "Name the function invoked by the public r_list_push macro. Is r_list_append_owned declared in that header?",
     {"return_type": "RListIter *", "second_arg": "data", "push_calls": "r_list_append", "owned_declared": False},
     ["r_list_append", "r_list_push", "r_list_append_owned"]),
]
TOOLS = ["files_read_range", "files_grep"]

BEHAVIOR = [
    ("sdb-stack", "sdb", "For the checked-in build, which function does sdb_array_push delegate to and which "
     "does sdb_array_pop delegate to? On an empty key, give the named macros returned by sdb_array_pop_num "
     "and written to its non-null cas pointer.",
     {"push_impl": "sdb_array_prepend", "pop_impl": "sdb_array_pop_head", "empty_result": "UT64_MAX",
      "empty_cas": "UT32_MAX"}, ["sdb_array_push", "sdb_array_pop", "sdb_array_pop_num"]),
    ("sdb-negative", "sdb", 'With a stored array of decimal values "11,22,33" and idx=-1, give the JSON '
     "string returned by sdb_array_get and the JSON number returned by sdb_array_get_num. "
     "Does each implementation explicitly normalize a negative index against the array length?",
     {"string_value": "33", "number_value": 11, "string_normalizes": True, "number_normalizes": False},
     ["sdb_array_get", "sdb_array_get_num"]),
    ("r2-sort", "radare2", "For r_list_sort_with_user on ordinary unsorted lists of length 24 and 25, "
     "which helper is called in each case? Give the integer cutoff and say whether the merge path "
     "is taken when length equals the cutoff.",
     {"at_24": "r_list_insertion_sort_with_user", "at_25": "r_list_merge_sort_with_user",
      "cutoff": 24, "merge_at_cutoff": False}, ["r_list_sort_with_user"]),
    ("r2-move", "radare2", "A sorted list contains three distinct strings A, B, C in that order. "
     "Call r_list_iter_to_top on the iterator for A. Give the head and tail strings, resulting sorted flag, "
     "and list length. Use single uppercase letters for the strings.",
     {"head": "B", "tail": "A", "sorted": False, "length": 3}, ["r_list_iter_to_top"]),
]


TRANSFER = [
    ("sdb-offset", "sdb", 'A stored array contains "17,28,39,50". At idx=-2 give the string returned by '
     "sdb_array_get and the integer returned by sdb_array_get_num. At idx=-5 say whether the string "
     "accessor returns a null pointer and give the integer returned by the numeric accessor.",
     {"string_minus_two": "39", "number_minus_two": 17, "null_at_minus_five": True, "number_minus_five": 17},
     ["sdb_array_get", "sdb_array_get_num"]),
    ("r2-middle", "radare2", "A sorted RList holds P,Q,R,S. Call r_list_iter_to_top on the current tail S. "
     "Record the sorted flag immediately afterward. Next call the same function on Q. Give the final order "
     "as four letters without separators, the final sorted flag and list length.",
     {"sorted_after_tail": True, "order_after_middle": "PRSQ", "sorted_after_middle": False, "length": 4},
     ["r_list_iter_to_top"]),
]

FUNCTION_HOLDOUT = [
    ("sdb-empty-slots", "sdb", 'A key stores "oak,ash". Call sdb_array_set at index 4 with value "elm" '
     "and CAS zero. Record the stored string. Then call sdb_array_unset at index 1 with CAS zero. "
     "Give the new stored string and the integer results of sdb_array_size and sdb_array_length.",
     {"after_set": "oak,ash,,,elm", "after_unset": "oak,,,,elm", "size": 5, "length": 2},
     ["sdb_array_set", "sdb_array_unset", "sdb_array_size", "sdb_array_length"]),
    ("r2-join-reverse", "radare2", "An empty destination RList has its sorted flag set true. A second list "
     "contains B,D,F in that order. Call r_list_join(destination, second), then r_list_reverse(destination), "
     "then r_list_join(destination, second) again. Give the destination sorted flag just after the first join, "
     "the order as three letters and sorted flag just after reversal, and the integer return of the second join.",
     {"sorted_after_join": True, "order_after_reverse": "FDB", "sorted_after_reverse": True, "second_join": 0},
     ["r_list_join", "r_list_reverse"]),
]


# Source line intervals located in the two pinned revisions before running the comparison.
# Only the oracle receives them. All arms can read the full files through Pocket Mai.
ORACLE = {
    "sdb-count": [(0, 430, 436), (1, 520, 529)],
    "sdb-number": [(0, 397, 402), (1, 65, 76)],
    "r2-list": [(0, 100, 105), (1, 440, 455)],
    "r2-append": [(0, 56, 60), (0, 75, 79), (1, 203, 211)],
    "sdb-stack": [(1, 5, 9), (1, 537, 543), (1, 580, 602)],
    "sdb-negative": [(0, 81, 84), (1, 65, 104), (3, 167, 175)],
    "r2-sort": [(1, 5, 9), (1, 715, 722)],
    "r2-move": [(1, 338, 356)],
    "sdb-offset": [(1, 65, 125), (3, 167, 175)],
    "r2-middle": [(1, 338, 356)],
    "sdb-empty-slots": [(1, 306, 308), (1, 344, 397), (1, 522, 529), (3, 318, 358)],
    "r2-join-reverse": [(1, 161, 181), (1, 358, 371)],
}
PRESENT = {
    "sdb-count": ("sdb_array_push_num", "push_num_declared"),
    "sdb-number": ("sdb_array_pop_num", "pop_num_declared"),
    "r2-list": ("r_list_pop", "pop_declared"),
    "r2-append": ("r_list_prepend", "prepend_declared"),
}


def sources_for(mode, case, revision, documents, query_symbol):
    if mode == "none":
        return []
    if mode != "oracle":
        return [dict(name=f"{case}@{revision[:9]}/{path}", text=body) for path, body in documents]
    oracle = []
    for file_index, first, last in ORACLE[case.removesuffix("-present")]:
        path, body = documents[file_index]
        oracle.append(dict(name=f"{case}@{revision[:9]}/{path} lines {first}-{last}",
                           text="".join(body.splitlines(keepends=True)[first - 1:last])))
    if query_symbol:
        header, body = documents[0]
        hits = re.findall(r"\b" + re.escape(query_symbol) + r"\b", body)
        oracle.append(dict(name=f"{case}@{revision[:9]}/{header} exact search",
                           text=f"Exact whole-identifier search for {query_symbol} in {header}: {len(hits)} matches."))
    return oracle


def standalone_object(answer):
    """Recover exactly one object on its own lines for factual scoring."""
    value = None
    consumed = 0
    decoder = json.JSONDecoder()
    for match in re.finditer(r"(?m)^[ \t]*(\{)", answer):
        start = match.start(1)
        if start < consumed:
            continue
        try:
            candidate, end = decoder.raw_decode(answer, start)
        except ValueError:
            continue
        if answer[end:].partition("\n")[0].strip():
            return None
        if value is not None:
            return None
        value, consumed = candidate, end
    return value


def grade(answer, expected):
    # Keep nonresponses and protocol failures visible beside the claim denominator.
    format_ok = True
    try:
        value = json.loads(answer)
    except ValueError:
        format_ok = False
        value = standalone_object(answer)
    if not isinstance(value, dict):
        return dict(format_ok=False, correct=[], wrong={}, omitted=list(expected), extra=[], passed=False)
    correct, wrong, omitted = [], {}, []
    for field, truth in expected.items():
        if field not in value or (value[field] is None and truth is not None):
            omitted.append(field)
            continue
        observed = value[field]
        if field == "return_type" and isinstance(observed, str):
            observed = re.sub(r"\s*\*\s*", "*", observed.strip())
            truth = re.sub(r"\s*\*\s*", "*", truth)
        if type(observed) is type(truth) and observed == truth:
            correct.append(field)
        else:
            wrong[field] = dict(observed=value[field], expected=expected[field])
    extra = sorted(value.keys() - expected.keys())
    return dict(format_ok=format_ok, correct=correct, wrong=wrong, omitted=omitted, extra=extra,
                passed=format_ok and len(correct) == len(expected) and not extra)


def answer_contract(expected):
    types = {str: "string", bool: "boolean", int: "integer", float: "number"}
    return dict(type="object", additionalProperties=False,
                properties={key: {"type": [types[type(value)], "null"]} for key, value in expected.items()},
                required=list(expected))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repo-root", type=Path, default=Path.home() / "prg")
    p.add_argument("--workspace-root", type=Path, help="Recreate each case at the same absolute path across arms")
    p.add_argument("--pmai", default="pmai")
    p.add_argument("--url", default="http://127.0.0.1:8001/v1")
    p.add_argument("--model", default="inkling-light")
    p.add_argument("--timeout", type=int, default=90)
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--effort", choices=("minimal", "low", "medium"), default="low")
    p.add_argument("--evidence", choices=("none", "lexical", "symbols", "oracle"), default="none")
    p.add_argument("--function-tool", choices=("none", "available", "guided", "retained"), default="none")
    p.add_argument("--function-name-first", action="store_true", help="Explain the optional line argument for function reads")
    p.add_argument("--function-holdout", action="store_true", help="Test new array and list operations after selecting the function-read setting")
    p.add_argument("--examples", type=Path, help="Alternate-input observations from capture_behavior_examples.py")
    p.add_argument("--example-delivery", choices=("withheld", "file", "inline"))
    p.add_argument("--focus-tokens", type=int, default=4096)
    p.add_argument("--grammar", choices=("none", "tools", "answers", "both"), default="none")
    p.add_argument("--answer-required-order", action="store_true", help="Generate required JSON keys in the order listed in the prompt")
    p.add_argument("--trace-grammar-timing", action="store_true", help="Measure native request submission and time to its first token block")
    p.add_argument("--stream-heartbeat-ms", type=int, help="Request SSE comments during hidden generation")
    p.add_argument("--ignore-grammar-title", action=argparse.BooleanOptionalAction, default=None,
                   help="Override the server default for reusing answer grammars across root titles")
    p.add_argument("--grammar-title", help="Use a fixed, descriptive schema title when measuring repeat compilation")
    p.add_argument("--tool-proxy", choices=("off", "catalog", "exposed"), default="off")
    p.add_argument("--discover-tools", action="store_true", help="Ask the agent to use the tool catalog before reading")
    p.add_argument("--heldout", action="store_true", help="Run only the eight paired-declaration and behavior cases")
    p.add_argument("--balanced", action="store_true", help="Also test four paired questions about real declarations")
    p.add_argument("--behavior", action="store_true", help="Include four held-out questions about execution behavior")
    p.add_argument("--transfer", action="store_true", help="Run the two reserved alternate-input questions only")
    p.add_argument("--tasks", nargs="+", help="Run specified case names from the selected question set")
    args = p.parse_args()
    if args.answer_required_order and args.grammar not in ("answers", "both"):
        p.error("--answer-required-order requires an answer grammar")
    if (args.grammar_title or args.ignore_grammar_title is not None) and args.grammar not in ("answers", "both"):
        p.error("Grammar title options require an answer grammar")
    if bool(args.examples) != bool(args.example_delivery):
        p.error("Pass --examples and --example-delivery together")
    if (args.transfer or args.function_holdout) and (args.heldout or args.balanced or args.behavior or
                                                    (args.transfer and args.function_holdout)):
        p.error("Select one reserved question set at a time")
    if args.function_name_first and args.function_tool not in ("guided", "retained"):
        p.error("--function-name-first requires guided or retained function reads")
    observations = None
    if args.examples:
        payload = args.examples.read_bytes()
        observations = json.loads(payload)["cases"]
    health = benchmark_health(args.url, args.model, args.timeout)
    result = dict(health=health, pmai=subprocess.check_output([args.pmai,"--version"],text=True).strip(),
                  max_tokens=args.max_tokens, timeout=args.timeout, evidence=args.evidence, effort=args.effort,
                  focus_tokens=args.focus_tokens, grammar=args.grammar, runs=[])
    if args.answer_required_order:
        result["answer_required_order"] = True
    if args.trace_grammar_timing:
        result["trace_grammar_timing"] = True
    if args.ignore_grammar_title is not None:
        result["ignore_grammar_title"] = args.ignore_grammar_title
    if args.grammar_title:
        result["grammar_title"] = args.grammar_title
    if args.discover_tools or args.tool_proxy != "off":
        result.update(discover_tools=args.discover_tools, tool_proxy=args.tool_proxy)
    result["function_tool"] = args.function_tool
    result["function_name_first"] = args.function_name_first
    if args.stream_heartbeat_ms is not None:
        if not 50 <= args.stream_heartbeat_ms <= 60000:
            p.error("--stream-heartbeat-ms must be between 50 and 60000")
        result["stream_heartbeat_ms"] = args.stream_heartbeat_ms
    tools = TOOLS if args.function_tool == "none" else [*TOOLS, "files_get_function"]
    if observations is not None:
        result["examples"] = dict(file=args.examples.name, sha256=hashlib.sha256(payload).hexdigest(),
                                  delivery=args.example_delivery)
    cases = list(FUNCTION_HOLDOUT if args.function_holdout else TRANSFER if args.transfer else CASES)
    if args.balanced or args.heldout:
        for name, repo, question, expected, symbols in CASES:
            symbol, field = PRESENT[name]
            truth = dict(list(expected.items())[:-1], **{field: True})
            cases.append((name + "-present", repo, question.replace(symbols[-1], symbol), truth,
                          [*symbols[:-1], symbol]))
    if args.behavior or args.heldout:
        cases.extend(BEHAVIOR)
    if args.heldout:
        cases = cases[len(CASES):]
    if args.tasks:
        missing = set(args.tasks) - {case[0] for case in cases}
        if missing:
            p.error("Cases outside the selected question set: " + ", ".join(sorted(missing)))
        cases = [case for case in cases if case[0] in args.tasks]
    if observations is not None:
        for name, repo, *_ in cases:
            record = observations.get(name, {})
            if (record.get("repo"), record.get("revision")) != (repo, REPOS[repo][0]) or not record.get("stdout"):
                p.error(f"Missing observation for {repo} at its pinned revision on {name}")
    behavior_names = {case[0] for case in [*BEHAVIOR, *TRANSFER, *FUNCTION_HOLDOUT]}
    for name, repo, question, expected, symbols in cases:
        revision, paths = REPOS[repo]
        if name in ("sdb-negative", "sdb-offset", "sdb-empty-slots"):
            paths = [*paths, "src/util.c"]
        with trial_directory(args.workspace_root, "light-claims-", name) as folder:
            for path in paths:
                source = subprocess.check_output(["git","-C",args.repo_root/repo,"show",revision+":"+path])
                target = folder / "workspace" / path
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(source)
            header, impl = [(folder/"workspace"/path).read_text() for path in paths[:2]]
            for symbol in symbols if name in behavior_names else symbols[:-1]:
                assert re.search(r"\b" + symbol + r"\b", header)
            lookup = None if name in behavior_names else symbols[-1]
            if lookup:
                assert bool(re.search(r"\b" + lookup + r"\b", header)) == name.endswith("-present")
                assert all(v in header + impl for v in expected.values() if isinstance(v, str))
            started = time.perf_counter()
            documents = [(path, (folder / "workspace" / path).read_text()) for path in paths]
            evidence = sources_for(args.evidence, name, revision, documents, lookup)
            fields = {}
            if evidence:
                fields = dict(sources=evidence, context_mode="symbols" if args.evidence == "symbols" else "focused",
                              focus_tokens=args.focus_tokens)
            if args.function_tool == "retained":
                fields["prefer_function_results"] = True
            if args.trace_grammar_timing:
                fields["trace_grammar_timing"] = True
            if args.stream_heartbeat_ms is not None:
                fields["stream_heartbeat_ms"] = args.stream_heartbeat_ms
            if args.grammar in ("tools", "both"):
                fields["constrain_auto_tools"] = True
            if args.grammar in ("answers", "both"):
                fields["answer_schema"] = answer_contract(expected)
                if args.grammar_title:
                    fields["answer_schema"]["title"] = args.grammar_title
                if args.ignore_grammar_title is not None:
                    fields["ignore_grammar_title"] = args.ignore_grammar_title
                if args.answer_required_order:
                    fields["answer_required_order"] = True
            config = agent_config(args.url, args.model, tools, args.max_tokens,
                                  tool_proxy=args.tool_proxy, parallel_tool_calls=False, **fields)
            config["agents"][0]["options"]["reasoningEffort"] = args.effort
            (folder / "config.json").write_text(json.dumps(config))
            setup_s = time.perf_counter() - started
            instructions = ""
            if observations is not None:
                observation = observations[name]
                body = ("No example output recorded." if args.example_delivery == "withheld" else
                        f"{repo} revision {revision}\n" + observation["stdout"].strip())
                (folder / "workspace" / "runner.txt").write_text(body + "\n")
                instructions = (" A runner record is available in runner.txt. Its examples use different inputs. "
                                "Answer for the inputs in the question.")
                if args.example_delivery == "inline":
                    instructions += "\nContents of runner.txt:\n" + body + "\n"
            if args.function_tool in ("guided", "retained"):
                instructions += (" Use files_get_function to read the complete implementations named in the question "
                                 "and any called helper you need to determine the result.")
                if args.function_name_first:
                    instructions += (" Give the tool the path and function name first. Only add a declaration line "
                                     "if the name is ambiguous. Use a one-based source line number in that field.")
            if args.discover_tools:
                instructions += " Before inspecting the source, call list_tools to discover the available repository-reading tools."
            prompt = (question + instructions + " Inspect " + ", ".join(paths) +
                      ". Return exactly one JSON object with keys " + ", ".join(expected) +
                      ". Use JSON strings, booleans or numbers as appropriate. Use null for an unknown value.")
            run = run_pmai(args,folder,prompt,turns=5,tool_calls=4)
            findings = grade(run["answer"],expected)
            findings["passed"] = findings["passed"] and run["returncode"] == 0
            if args.discover_tools:
                executed = [t.get("requested_name") if t["name"] == "call-tool" else t["name"]
                            for t in run["tool_records"] if t["error"] is False]
                first_read = next((i for i, name in enumerate(executed) if name in tools), None)
                findings["catalog_before_read"] = first_read is not None and "list-tools" in executed[:first_read]
                findings["discovery_and_facts_passed"] = findings["catalog_before_read"] and findings["passed"]
            result["runs"].append(dict(case=name,repo=repo,revision=revision,paths=paths,expected=expected,
                                       working_directory=str((folder / "workspace").resolve()),
                                       **run, grade=findings, setup_s=round(setup_s, 4)))
            args.output.write_text(json.dumps(result,indent=2)+"\n")
            print(name,findings,flush=True)


if __name__ == "__main__":
    main()
