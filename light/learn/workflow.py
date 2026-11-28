"""Review captures, snapshot training examples and grade candidate backends."""

import json
import re
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

from store import digest, encode


def load(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as output:
        output.write(encode(data) + "\n")


def reviewed_arguments(command):
    command.add_argument("--domain", required=True)
    command.add_argument("--group", required=True, help="Stable repository or task-family identifier")
    command.add_argument("--evidence", required=True, help="How the answer was independently confirmed")


def commands(sub):
    sub.add_parser("pending").add_argument("turn", nargs="?")
    approve = sub.add_parser("approve", help="Review a captured turn and optionally replace its answer")
    approve.add_argument("turn")
    approve.add_argument("--answer-file", type=Path)
    reviewed_arguments(approve)
    add = sub.add_parser("import", help="Import an already confirmed text example")
    add.add_argument("request", type=Path, help="Chat Completions request JSON")
    add.add_argument("answer", type=Path, help="Correct assistant answer as plain text")
    reviewed_arguments(add)
    sub.add_parser("discard").add_argument("turn")
    sub.add_parser("forget").add_argument("example")
    export = sub.add_parser("export")
    export.add_argument("domain")
    export.add_argument("output", type=Path)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--domain", required=True)
    evaluate.add_argument("--backend", required=True)
    evaluate.add_argument("--pattern", required=True, help="Regex for the last user message")
    evaluate.add_argument("--cases", type=Path, required=True)
    evaluate.add_argument("--training", type=Path, required=True, help="Training manifest emitted by train.py")
    evaluate.add_argument("--report", type=Path, required=True)
    sub.add_parser("activate").add_argument("evaluation")
    sub.add_parser("deactivate").add_argument("domain")
    sub.add_parser("routes")


def answer_from(path):
    text = path.read_text()
    if not text.strip():
        raise ValueError("The reviewed answer is empty")
    return dict(role="assistant", content=text)


def group_key(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Supply a stable, nonempty task group")
    return value.strip().casefold()


def approval(args):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", args.domain) or not args.evidence.strip():
        raise ValueError("Supply a lowercase domain ID and an explanation of the evidence")
    return args.domain, group_key(args.group), args.evidence.strip()


def check(answer, case):
    if "expected_text" in case:
        return answer.strip() == case["expected_text"].strip()
    try:
        return encode(json.loads(answer)) == encode(case["expected_json"])
    except ValueError:
        return False


def percentile_95(samples):
    ordered = sorted(samples)
    return ordered[(95 * len(samples) + 99) // 100 - 1]


def evaluate(args, router, store):
    from router import ERRORS, finished_text, matches, specialist_input

    if args.report.exists():
        raise ValueError("Choose a new evaluation report path")
    training = load(args.training)
    if training["format"] != "light-learn-training-v1" or training["domain"] != args.domain:
        raise ValueError("Training manifest must belong to the specialist domain")
    backend = router.backends[args.backend]
    if backend == router.primary or backend == router.verifier or backend.version != training["artifact"]:
        raise ValueError("Bind a separate candidate backend version to the trained artifact in the config")
    re.compile(args.pattern)
    cases = load(args.cases)
    if not isinstance(cases, list) or len(cases) < 5:
        raise ValueError("Provide at least five held-out cases")
    groups = set()
    prompts = set()
    ids = set()
    for case in cases:
        group = group_key(case["group"])
        request = case["request"]
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages or not specialist_input(request) or not matches(request, args.pattern):
            raise ValueError("Each held-out case must be eligible under the proposed route")
        prompt = digest(messages)
        if group in training["groups"] or prompt in training["prompts"]:
            raise ValueError("Held-out case overlaps training by task group or prompt")
        if prompt in prompts or case["id"] in ids:
            raise ValueError("Held-out prompts and case IDs must be distinct")
        if ("expected_text" in case) == ("expected_json" in case):
            raise ValueError("Supply exactly one grading oracle per case")
        if "expected_text" in case and not isinstance(case["expected_text"], str):
            raise ValueError("Expected text oracle must be a string")
        groups.add(group)
        prompts.add(prompt)
        ids.add(case["id"])
    if len(groups) < 2:
        raise ValueError("Use at least two independent held-out task groups")

    rows = []
    for index, case in enumerate(cases):
        row = dict(id=case["id"], group=case["group"])
        arms = {
            "primary": lambda request: router.primary.complete(request),
            "candidate": lambda request: router.candidate(backend, request),
        }
        for arm in ("primary", "candidate") if index % 2 == 0 else ("candidate", "primary"):
            tick = perf_counter()
            try:
                completion = arms[arm](case["request"])
                answer = finished_text(completion)
                row[arm] = dict(ok=check(answer, case), answer_sha256=digest(answer), usage=completion.get("usage"))
            except ERRORS as error:
                row[arm] = dict(ok=False, error=type(error).__name__)
            row[arm]["seconds"] = perf_counter() - tick
        rows.append(row)

    scores = {}
    for arm in ("primary", "candidate"):
        samples = [row[arm]["seconds"] for row in rows]
        scores[arm] = dict(correct=sum(row[arm]["ok"] for row in rows),
                           median_s=median(samples), p95_s=percentile_95(samples))
    primary, candidate = scores["primary"], scores["candidate"]
    passed = (candidate["correct"] == len(rows) and candidate["median_s"] < primary["median_s"]
              and candidate["p95_s"] <= primary["p95_s"])
    report = dict(domain=args.domain, backend=backend.name, pattern=args.pattern, identity=router.identity(backend),
                  artifact=training["artifact"], training_sha256=digest(training), cases_sha256=digest(cases),
                  passed=passed, scores=scores, cases=rows)
    receipt = store.record_evaluation(report)
    write(args.report, dict(evaluation=receipt, **report))
    print(encode(dict(evaluation=receipt, passed=passed, scores=scores)))
    if not passed:
        raise SystemExit(1)


def run(args, store, router_class):
    if args.command == "pending":
        if args.turn:
            print(json.dumps(store.pending(args.turn), ensure_ascii=False, indent=2))
        else:
            for turn, created, item in store.pending():
                prompt = next((message.get("content") for message in reversed(item["request"]["messages"])
                               if message.get("role") == "user"), "")
                print(encode(dict(turn=turn, created=created, tool_call=bool(item["answer"].get("tool_calls")),
                                  prompt=str(prompt)[:120])))
    elif args.command == "approve":
        answer = answer_from(args.answer_file) if args.answer_file else None
        print(store.approve(args.turn, *approval(args), answer))
    elif args.command == "import":
        labels = approval(args)
        request = load(args.request)
        if (not isinstance(request, dict) or not isinstance(request.get("messages"), list)
                or not request["messages"] or not all(isinstance(row, dict) for row in request["messages"])):
            raise ValueError("Import requires a Chat Completions request with messages")
        answer = answer_from(args.answer)
        turn = uuid4().hex
        store.stage(turn, request, answer, "import")
        print(store.approve(turn, *labels, None))
    elif args.command == "discard":
        if not store.discard(args.turn):
            raise ValueError("No pending turn with that ID")
    elif args.command == "forget":
        if not store.forget(args.example):
            raise ValueError("No approved example with that ID")
    elif args.command == "export":
        examples = store.examples(args.domain)
        if not examples:
            raise ValueError("No confirmed examples for this domain")
        write(args.output, dict(format="light-learn-examples-v1", domain=args.domain, examples=examples))
        print(f"Exported {len(examples)} confirmed examples")
    elif args.command == "evaluate":
        evaluate(args, router_class(args.config, store), store)
    elif args.command == "activate":
        print(store.activate(args.evaluation))
    elif args.command == "deactivate":
        if not store.deactivate(args.domain):
            raise ValueError("No active route for that domain")
    elif args.command == "routes":
        print(encode([dict(domain=row["domain"], backend=row["backend"], pattern=row["pattern"],
                           evaluation=row["evaluation"]) for row in store.routes()]))
