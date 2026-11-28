#!/usr/bin/env python3
"""Compare one Pocket Mai patch with a retry given real SQLite diagnostic feedback."""

import argparse
from contextlib import closing, contextmanager
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import time
import urllib.request

from pmai_benchmark import agent_config


FIXTURES = Path(__file__).parent / "fixtures" / "patch-repair.json"
TOOLS = ["files_read", "files_patch"]
PATCH_REVIEW = {
    "none": "",
    "readback": " Before finishing, read the edited lines back from disk and correct any mistake you find.",
    "contracts": (" Before finishing, read the edited lines back from disk. Check sizes and boundaries, "
                  "return values, and behavior on each changed path. Correct any mistake you find."),
    "call-limit": " This attempt allows {tool_calls} tool calls in total.",
    "reserve-call": (" This attempt allows {tool_calls} tool calls in total. If the evidence supports an edit, "
                     "keep one tool call available to apply it."),
}


def unchanged_first_attempt(attempt):
    return (attempt["stage"] == "first" and not attempt["passed"] and attempt["returncode"] == 0
            and attempt["usage"].get("callCount", 0) > 0 and attempt.get("diff") == ""
            and attempt.get("scope_intact", attempt.get("intact")) is True)


def stop_blank_repair(attempt):
    return unchanged_first_attempt(attempt) and not attempt["answer"].strip()


@contextmanager
def trial_directory(parent, prefix, case):
    if parent is None:
        with tempfile.TemporaryDirectory(prefix=prefix) as folder:
            yield Path(folder)
        return
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / (prefix + case)
    folder.mkdir(mode=0o700)
    try:
        yield folder
    finally:
        shutil.rmtree(folder)


def test_query(source, schema, case):
    """Run the edited SELECT against an independent in-memory database."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(schema + "\n" + case["data"])
        db.execute("PRAGMA query_only = ON")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
        deadline = time.monotonic() + 2
        db.set_progress_handler(lambda: time.monotonic() >= deadline, 1000)

        def authorize(action, arg1, arg2, database, trigger):
            allowed = action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE)
            if action == sqlite3.SQLITE_FUNCTION:
                allowed = arg2 != "load_extension"
            return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY

        db.set_authorizer(authorize)
        try:
            records = db.execute(source).fetchmany(len(case["rows"]) + 1)
            rows = [[{"blob_hex": v.hex()} if isinstance(v, bytes) else v for v in record]
                    for record in records]
            return {"passed": rows == case["rows"], "observed": rows}
        except sqlite3.Error as exc:
            return {"passed": False, "error": str(exc)}


def ledger(home, model):
    path = home / "stats.json"
    if path.is_file():
        for record in json.loads(path.read_text()):
            if record.get("modelID") == model:
                return record
    return {}


def messages(state):
    chats = list(state.glob("*.json"))
    if not chats:
        return []
    if len(chats) != 1:
        raise RuntimeError("Expected a single Pocket Mai conversation")
    return json.loads(chats[0].read_text())["messages"]


def serial_result_positions(history):
    # In this single-question layout Pocket Mai emits one OpenAI message per stored message.
    if [m["role"] for m in history[:2]] != ["system", "user"] or history[-1]["role"] != "assistant":
        return {}
    positions = {}
    middle = history[2:-1]
    if len(middle) % 2:
        return {}
    for index in range(0, len(middle), 2):
        assistant, tool = middle[index:index + 2]
        calls = [p["toolCall"]["_0"]["id"] for p in assistant["content"] if "toolCall" in p]
        results = [p["toolResult"]["_0"]["callID"] for p in tool["content"] if "toolResult" in p]
        if assistant["role"] != "assistant" or tool["role"] != "tool" or len(calls) != 1 or calls != results:
            return {}
        positions[calls[0]] = index + 3
    return positions


def run_pmai(args, folder, prompt, resume=False, *, turns=5, tool_calls=4, capture_stderr=False):
    workspace, home, state = (folder / name for name in ("workspace", "home", "state"))
    previous = ledger(home, args.model)
    offset = len(messages(state))
    command = [args.pmai, "--config", str(folder / "config.json"), "--home", str(home),
               "--state", str(state), "-C", str(workspace), "--tool-agent", "-",
               "--tool-approval", "yolo", "--max-turns", str(turns), "--max-tool-calls", str(tool_calls),
               "--no-markdown"]
    if resume:
        chat, = state.glob("*.json")
        command += ["--resume", chat.stem]
    executable = Path(shutil.which(args.pmai) or args.pmai).resolve()
    with executable.open("rb") as binary:
        client_sha256 = hashlib.file_digest(binary, "sha256").hexdigest()
    start = time.perf_counter()
    try:
        run = subprocess.run(command + [prompt], text=True, capture_output=True,
                             stdin=subprocess.DEVNULL, timeout=args.timeout)
        status, answer, error = run.returncode, run.stdout.strip(), run.stderr[-600:]
    except subprocess.TimeoutExpired:
        status, answer, error = 124, "", "Pocket Mai timed out"
    cli_s = time.perf_counter() - start
    usage = ledger(home, args.model)
    tool_records = []
    by_id = {}
    history = messages(state)
    for msg in history[offset:]:
        for part in msg.get("content", []):
            if "toolCall" in part:
                call = part["toolCall"]["_0"]
                record = dict(name=call["name"], call_id=call["id"], error=None)
                arguments = call.get("arguments")
                if isinstance(arguments, dict):
                    if call["name"] == "call-tool":
                        record["requested_name"] = arguments.get("name")
                    record["files"] = {k: arguments[k] for k in ("path", "file", "file_path", "pattern")
                                       if k in arguments and isinstance(arguments[k], str)}
                    if call["name"] in ("files_read", "files_read_range", "files_grep", "files_get_function"):
                        record["read_arguments"] = arguments
                    if call["name"] == "files_patch" and isinstance(arguments.get("edits"), list):
                        paths = [edit.get("path", arguments.get("path"))
                                 for edit in arguments["edits"] if isinstance(edit, dict)]
                        record["edit_paths"] = sorted({path for path in paths if isinstance(path, str)})
                tool_records.append(record)
                by_id[call["id"]] = record
            if "toolResult" in part:
                result = part["toolResult"]["_0"]
                record = by_id.get(result["callID"])
                if record is not None:
                    record["error"] = result.get("isError", False)
                    if "read_arguments" in record:
                        payload = json.dumps(result.get("content", []), sort_keys=True, ensure_ascii=False)
                        record["result_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
                    if record["name"] == "files_get_function":
                        record["function_result"] = result.get("content", [])
                    if record["error"]:
                        record["detail"] = str(result.get("content", []))[:500]
    calls = [record["name"] for record in tool_records]
    if "files_get_function" in calls:
        positions = serial_result_positions(history)
        for record in tool_records:
            if record["name"] == "files_get_function":
                pos = positions.get(record["call_id"])
                record["result_message_index"] = pos
                if pos is not None:
                    record["latest_result"] = pos == len(history) - 2
    delta = {k: usage.get(k, 0) - previous.get(k, 0) for k in ("callCount", "inputTokens", "outputTokens")}
    # Optional counters appear only when the client's ledger measures them.
    for key in ("estimatedCallCount", "cachedTokens", "receivedTextTokens", "reasoningTokens",
                "firstTokenSecondsTotal", "firstTokenSampleCount", "promptSeconds", "generationSeconds"):
        if usage.get(key) is not None:
            delta[key] = usage[key] - (previous.get(key) or 0)
    last = usage.get("lastRequest") or {}
    return dict(cli_s=round(cli_s, 4), returncode=status, error=error if status or capture_stderr else "",
                **({"stderr_tail": error} if status == 0 and not answer else {}),
                pmai_sha256=client_sha256,
                calls=calls, tool_records=tool_records, prompt=prompt, answer=answer,
                usage=delta, last_completion_id=last.get("completionID") if delta["callCount"] else None)


def attempt(args, folder, task, prompt, resume=False):
    workspace = folder / "workspace"
    path = workspace / "report.sql"
    before = path.read_text() if path.is_file() else ""
    start = time.perf_counter()
    run = run_pmai(args, folder, prompt, resume)
    source = path.read_text() if path.is_file() else ""
    diagnostic = test_query(source, task["schema"], task["diagnostic"])
    wall_s = time.perf_counter() - start
    # The held-out grade is an offline observation and never triggers a retry.
    hidden = test_query(source, task["schema"], task["heldout"])
    intact = (sorted(x.name for x in workspace.iterdir()) == ["report.sql", "schema.sql"]
              and (workspace / "schema.sql").read_text() == task["schema"])
    changed = source != task["original"]
    diff = difflib.unified_diff(before.splitlines(True), source.splitlines(True),
                                fromfile="a/report.sql", tofile="b/report.sql")
    return dict(**run, passed=run["returncode"] == 0 and changed and intact and diagnostic["passed"] and hidden["passed"],
                wall_s=round(wall_s, 4), diff="".join(diff), source=source,
                changed=changed, scope_intact=intact, diagnostic=diagnostic, heldout=hidden)



def run_task(args, task, config, index):
    with tempfile.TemporaryDirectory(prefix="light-patch-") as tmp:
        folder = Path(tmp) / "run"
        workspace = folder / "workspace"
        workspace.mkdir(parents=True)
        (workspace / "report.sql").write_text(task["original"])
        (workspace / "schema.sql").write_text(task["schema"])
        (folder / "config.json").write_text(json.dumps(config))
        prompt = (task["request"] + " Read schema.sql and report.sql, then patch report.sql on disk. "
                  "It must contain one SQLite query. The test runner will check the file after you finish.")
        first = attempt(args, folder, task, prompt)
        outcome = {"first": first, "retries": {}}
        if first["diagnostic"]["passed"] or not messages(folder / "state"):
            return outcome
        # Both retries inherit the same failed query, transcript, usage ledger and workspace path.
        saved = Path(tmp) / "after-first"
        shutil.copytree(folder, saved)
        followup = ("The diagnostic test failed. Re-read and repair report.sql on disk. "
                    "The original requirements still apply.")
        case = task["diagnostic"]
        detail = (f"\nDiagnostic input:\n{case['data']}\nExpected rows: {json.dumps(case['rows'])}"
                  f"\nActual result: {json.dumps(first['diagnostic'])}")
        arms = ["feedback", "retry_only"] if index % 2 == 0 else ["retry_only", "feedback"]
        for arm in arms:
            shutil.rmtree(folder)
            shutil.copytree(saved, folder)
            prompt = followup + (detail if arm == "feedback" else "")
            outcome["retries"][arm] = attempt(args, folder, task, prompt, resume=True)
        return outcome


def summarize(runs):
    summary = {}
    for arm in ("first", "retry_only", "feedback"):
        passed = 0
        wall_s = 0
        for row in runs:
            first = row["first"]
            retry = row["retries"].get(arm)
            wall_s += first["wall_s"] + (retry["wall_s"] if retry else 0)
            passed += (retry or first)["passed"]
        summary[arm] = dict(passed=passed, tasks=len(runs), wall_s=round(wall_s, 3),
                            solved_per_hour=round(3600 * passed / wall_s, 2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default="inkling-light")
    parser.add_argument("--pmai", default="pmai")
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--timeout", type=int, default=150, help="Maximum seconds per CLI attempt")
    tasks = json.loads(FIXTURES.read_text())
    parser.add_argument("--tasks", nargs="+", choices=tasks, default=list(tasks))
    args = parser.parse_args()
    if min(args.max_tokens, args.timeout) < 1:
        parser.error("Budgets must be positive")
    config = agent_config(args.url, args.model, TOOLS, args.max_tokens, parallel_tool_calls=False)
    with urllib.request.urlopen(args.url.removesuffix("/v1") + "/health", timeout=5) as response:
        health = json.load(response)
    results = dict(health=health, client=subprocess.check_output([args.pmai, "--version"], text=True).strip(),
                   sqlite=sqlite3.sqlite_version, max_tokens=args.max_tokens, timeout=args.timeout,
                   fixture_sha256=hashlib.sha256(FIXTURES.read_bytes()).hexdigest(), runs=[])
    for index, name in enumerate(args.tasks):
        task = tasks[name]
        if any(test_query(task["original"], task["schema"], task[suite])["passed"]
               for suite in ("diagnostic", "heldout")):
            raise ValueError(f"{name}: baseline must fail both suites")
        row = {"task": name, **run_task(args, task, config, index)}
        results["runs"].append(row)
        results["summary"] = summarize(results["runs"])
        args.output.write_text(json.dumps(results, indent=2) + "\n")
        print(name, {arm: result["passed"] for arm, result in [("first", row["first"]), *row["retries"].items()]},
              flush=True)


if __name__ == "__main__":
    main()
