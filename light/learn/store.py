"""Private pending captures, reviewed examples and immutable evaluation receipts."""

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def digest(value):
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, root):
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = root / "learning.sqlite3"
        self.path.touch(mode=0o600, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS pending (
                    id TEXT PRIMARY KEY, created TEXT NOT NULL, data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS examples (
                    id TEXT PRIMARY KEY, domain TEXT NOT NULL, task_group TEXT NOT NULL,
                    created TEXT NOT NULL, data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evaluations (
                    id TEXT PRIMARY KEY, created TEXT NOT NULL, data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS routes (
                    domain TEXT PRIMARY KEY, evaluation TEXT NOT NULL REFERENCES evaluations(id)
                );
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def stage(self, turn_id, payload, message, backend):
        with self.connect() as db:
            db.execute("INSERT INTO pending VALUES (?, ?, ?)", (
                turn_id, now(), encode(dict(request=payload, answer=message, backend=backend)),
            ))

    def pending(self, turn_id=None):
        with self.connect() as db:
            if turn_id:
                row = db.execute("SELECT data FROM pending WHERE id=?", (turn_id,)).fetchone()
                if not row:
                    raise ValueError("No pending turn with that ID")
                return json.loads(row[0])
            return [(turn_id, created, json.loads(data)) for turn_id, created, data in
                    db.execute("SELECT * FROM pending ORDER BY created, rowid")]

    def approve(self, turn_id, domain, group, evidence, answer):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT data FROM pending WHERE id=?", (turn_id,)).fetchone()
            if not row:
                raise ValueError("No pending turn with that ID")
            item = json.loads(row[0])
            if answer is not None:
                item["answer"] = answer
            request = item["request"]
            canonical = {key: request.get(key) for key in ("messages", "tools", "tool_choice")}
            example_id = digest([domain, group, canonical])
            item.update(evidence=evidence, turn=turn_id)
            db.execute("INSERT OR REPLACE INTO examples VALUES (?, ?, ?, ?, ?)",
                       (example_id, domain, group, now(), encode(item)))
            db.execute("DELETE FROM pending WHERE id=?", (turn_id,))
        return example_id

    def discard(self, turn_id):
        with self.connect() as db:
            return bool(db.execute("DELETE FROM pending WHERE id=?", (turn_id,)).rowcount)

    def forget(self, example_id):
        with self.connect() as db:
            return bool(db.execute("DELETE FROM examples WHERE id=?", (example_id,)).rowcount)

    def examples(self, domain):
        with self.connect() as db:
            return [dict(id=uid, domain=domain, group=group, created=created, **json.loads(data))
                    for uid, group, created, data in db.execute(
                        "SELECT id, task_group, created, data FROM examples WHERE domain=? ORDER BY id", (domain,))]

    def record_evaluation(self, report):
        stamp = now()
        evaluation = digest([stamp, report])
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO evaluations VALUES (?, ?, ?)", (evaluation, stamp, encode(report)))
        return evaluation

    def activate(self, evaluation):
        with self.connect() as db:
            row = db.execute("SELECT data FROM evaluations WHERE id=?", (evaluation,)).fetchone()
            if not row or not (report := json.loads(row[0]))["passed"]:
                raise ValueError("Activation requires a passing evaluation from this store")
            db.execute("INSERT OR REPLACE INTO routes VALUES (?, ?)", (report["domain"], evaluation))
        return report["domain"]

    def deactivate(self, domain):
        with self.connect() as db:
            return bool(db.execute("DELETE FROM routes WHERE domain=?", (domain,)).rowcount)

    def routes(self):
        with self.connect() as db:
            rows = db.execute("SELECT evaluation, data FROM routes JOIN evaluations ON evaluation=id ORDER BY domain")
            return [dict(evaluation=evaluation, **json.loads(data)) for evaluation, data in rows]
