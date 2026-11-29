"""Inspect, verify, back up and maintain the Light learning store."""

import argparse
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from oracles import index_oracles, load_oracles, request_key, validates
from router import DEFAULT_STATE
from store import Store, digest, encode, example_key
from workflow import answer_from, approval, load, reviewed_arguments, write


def open_snapshot(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def snapshot(db, destination):
    # Publish a complete backup and fail if another process has used the filename.
    with NamedTemporaryFile(prefix=".learning-", dir=destination.parent) as tmp:
        with closing(sqlite3.connect(tmp.name)) as target:
            db.backup(target)
            target.execute("PRAGMA journal_mode=DELETE")
        os.link(tmp.name, destination)


def verify_store(db):
    problems = [row[0] for row in db.execute("PRAGMA integrity_check") if row[0] != "ok"]
    problems.extend(f"Broken foreign key in {row[0]} row {row[1]}"
                    for row in db.execute("PRAGMA foreign_key_check"))
    counts = dict(pending=0, reviewed=0, automatic=0, evaluations=0, routes=0)
    for turn_id, raw in db.execute("SELECT id, data FROM pending"):
        counts["pending"] += 1
        try:
            item = json.loads(raw)
            if not valid_capture(item):
                problems.append(f"Invalid pending capture {turn_id}")
        except (TypeError, ValueError, KeyError):
            problems.append(f"Unreadable pending capture {turn_id}")
    for uid, domain, group, raw in db.execute("SELECT id, domain, task_group, data FROM examples"):
        try:
            item = json.loads(raw)
            oracle = item.get("oracle")
            counts["automatic" if oracle is not None else "reviewed"] += 1
            if (not valid_capture(item) or not isinstance(item.get("evidence"), str) or not item["evidence"].strip()
                    or example_key(domain, group, item["request"]) != uid):
                problems.append(f"Invalid approved example {uid}")
            if oracle is not None:
                checked, = index_oracles([oracle]).values()
                if (checked["domain"] != domain or checked["group"] != group or checked["evidence"] != item["evidence"]
                        or not validates(item, checked)):
                    problems.append(f"Oracle mismatch for approved example {uid}")
        except (TypeError, ValueError, KeyError, AttributeError):
            problems.append(f"Unreadable approved example {uid}")
    for uid, created, raw in db.execute("SELECT id, created, data FROM evaluations"):
        counts["evaluations"] += 1
        try:
            if digest([created, json.loads(raw)]) != uid:
                problems.append(f"Evaluation checksum mismatch {uid}")
        except (TypeError, ValueError):
            problems.append(f"Unreadable evaluation {uid}")
    for domain, uid, raw in db.execute("SELECT routes.domain, evaluations.id, data FROM routes JOIN evaluations "
                                      "ON evaluation=id"):
        counts["routes"] += 1
        try:
            report = json.loads(raw)
            if report.get("domain") != domain or report.get("passed") is not True:
                problems.append(f"Invalid active route {domain} for evaluation {uid}")
        except (ValueError, AttributeError):
            problems.append(f"Unreadable active route {domain}")
    return dict(ok=not problems, counts=counts, problems=problems)


def valid_capture(item):
    return (isinstance(item, dict) and isinstance(item.get("request"), dict)
            and isinstance((messages := item["request"].get("messages")), list)
            and bool(messages) and all(isinstance(message, dict) for message in messages)
            and isinstance(item.get("answer"), dict) and item["answer"].get("role") == "assistant"
            and isinstance(item.get("backend"), str))


def restore(backup, destination):
    with closing(open_snapshot(backup)) as source:
        source.execute("BEGIN")
        if not verify_store(source)["ok"]:
            raise ValueError("The backup failed verification")
        destination.mkdir(mode=0o700)
        try:
            snapshot(source, destination / "learning.sqlite3")
        except (OSError, sqlite3.Error):
            destination.rmdir()
            raise


def status(store):
    with store.connect() as db:
        domains = dict(db.execute("SELECT domain, COUNT(*) FROM examples GROUP BY domain ORDER BY domain"))
        pending, evaluations, routes = db.execute(
            "SELECT (SELECT COUNT(*) FROM pending), (SELECT COUNT(*) FROM evaluations), (SELECT COUNT(*) FROM routes)"
        ).fetchone()
    return dict(database=str(store.path.resolve()), pending=pending, approved=domains, evaluations=evaluations, routes=routes)


def prune(store, days, apply):
    if not 1 <= days <= 36500:
        raise ValueError("Choose a retention period between 1 and 36500 days")
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    with store.connect() as db:
        if apply:
            db.execute("DELETE FROM completions WHERE turn IN (SELECT id FROM pending WHERE created < ?)", (cutoff,))
            rows = db.execute("DELETE FROM pending WHERE created < ?", (cutoff,)).rowcount
        else:
            rows, = db.execute("SELECT COUNT(*) FROM pending WHERE created < ?", (cutoff,)).fetchone()
    return dict(applied=apply, before=cutoff, pending=rows)


def collect(store, oracles):
    approved, mismatch, missing = [], 0, 0
    for turn, _, item in store.pending():
        oracle = oracles.get(request_key(item["request"]))
        if not oracle:
            missing += 1
        elif not validates(item, oracle):
            mismatch += 1
        else:
            example = store.approve(turn, oracle["domain"], oracle["group"], oracle["evidence"], None, oracle)
            if example:
                approved.append(dict(turn=turn, example=example))
    return dict(verified=approved, mismatched=mismatch, no_oracle=missing)


def commands(cli):
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Show the database path and record counts")
    sub.add_parser("list", help="List approved IDs and provenance").add_argument("--domain")
    sub.add_parser("show", help="Inspect an approved record").add_argument("example")
    change = sub.add_parser("revise", help="Replace an approved answer with a reviewed correction")
    change.add_argument("example")
    change.add_argument("--answer-file", type=Path, required=True)
    change.add_argument("--evidence", required=True)
    sub.add_parser("forget", help="Remove an approved example").add_argument("example")
    prune_cmd = sub.add_parser("prune-pending", help="Remove old pending captures")
    prune_cmd.add_argument("--days", required=True, type=int, metavar="DAYS")
    prune_cmd.add_argument("--apply", action="store_true", help="Delete the matching records")
    sub.add_parser("verify", help="Audit SQLite and replay stored oracle checks").add_argument("--backup", type=Path)
    sub.add_parser("backup", help="Write a live, consistent SQLite snapshot").add_argument("file", type=Path)
    restore_cmd = sub.add_parser("restore", help="Restore a verified snapshot into a new state directory")
    restore_cmd.add_argument("file", type=Path)
    restore_cmd.add_argument("directory", type=Path)
    oracle = sub.add_parser("oracle", help="Create an answer key for a captured request")
    oracle.add_argument("turn")
    oracle.add_argument("output", type=Path)
    expected = oracle.add_mutually_exclusive_group(required=True)
    expected.add_argument("--expected-text", type=Path)
    expected.add_argument("--expected-json", type=Path)
    reviewed_arguments(oracle)
    sub.add_parser("collect", help="Automatically approve pending turns against an oracle file").add_argument("file", type=Path)


def run(args, store):
    if args.command == "status":
        return status(store)
    if args.command == "list":
        fields = ("id", "domain", "group", "created", "updated", "evidence")
        return [{key: row[key] for key in fields if key in row} | {"automatic": "oracle" in row}
                for row in store.examples(args.domain)]
    if args.command == "show":
        records = store.examples(example_id=args.example)
        if not records:
            raise ValueError("No approved example with that ID")
        return records[0]
    if args.command == "revise":
        if not args.evidence.strip():
            raise ValueError("Explain how the replacement was confirmed")
        store.revise(args.example, answer_from(args.answer_file), args.evidence.strip())
        return dict(revised=args.example)
    if args.command == "forget":
        if not store.forget(args.example):
            raise ValueError("No approved example with that ID")
        return dict(forgotten=args.example)
    if args.command == "prune-pending":
        return prune(store, args.days, args.apply)
    if args.command == "backup":
        with store.connect() as source:
            snapshot(source, args.file)
        return dict(backup=str(args.file))
    if args.command == "oracle":
        domain, group, evidence = approval(args)
        row = dict(request_sha256=request_key(store.pending(args.turn)["request"]),
                   domain=domain, group=group, evidence=evidence)
        if args.expected_json is not None:
            row["expected_json"] = load(args.expected_json)
        else:
            row["expected_text"] = args.expected_text.read_text()
        write(args.output, list(index_oracles([row]).values()))
        return dict(oracle=str(args.output), request_sha256=row["request_sha256"])
    if args.command == "collect":
        return collect(store, load_oracles(args.file))
    raise ValueError("Unknown command")


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--state", type=Path, default=os.environ.get("LEARN_STATE", DEFAULT_STATE))
    commands(cli)
    args = cli.parse_args()
    try:
        if args.command == "restore":
            restore(args.file, args.directory)
            report = dict(restored=str(args.directory / "learning.sqlite3"))
        elif args.command == "verify":
            path = args.backup or args.state.expanduser() / "learning.sqlite3"
            with closing(open_snapshot(path)) as db:
                db.execute("BEGIN")
                report = verify_store(db)
            print(encode(report))
            cli.exit(0 if report["ok"] else 1)
        else:
            report = run(args, Store(args.state.expanduser()))
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except (ValueError, OSError, sqlite3.Error, KeyError) as error:
        cli.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
