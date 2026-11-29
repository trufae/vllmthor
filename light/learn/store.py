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


def example_key(domain, group, request):
    canonical = {key: request.get(key) for key in ("messages", "tools", "tool_choice")}
    return digest([domain, group, canonical])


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
                CREATE TABLE IF NOT EXISTS completions (
                    turn TEXT PRIMARY KEY, backend TEXT NOT NULL, request TEXT NOT NULL, data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS examples (
                    id TEXT PRIMARY KEY, domain TEXT NOT NULL, task_group TEXT NOT NULL,
                    created TEXT NOT NULL, data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS learning_attempts (
                    turn TEXT NOT NULL REFERENCES pending(id) ON DELETE CASCADE,
                    worker TEXT NOT NULL, started INTEGER NOT NULL, status TEXT NOT NULL,
                    PRIMARY KEY(turn, worker)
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

    def stage(self, turn_id, payload, message, backend, oracle=None, completion=None):
        item = dict(request=payload, answer=message, backend=backend)
        with self.connect() as db:
            if completion is not None:
                db.execute("INSERT INTO completions VALUES (?, ?, ?, ?)",
                           (turn_id, backend, encode(payload), encode(completion)))
            if message is None:
                return None
            if oracle:
                return self.save_example(db, turn_id, item, oracle["domain"], oracle["group"],
                                         oracle["evidence"], oracle)
            db.execute("INSERT INTO pending VALUES (?, ?, ?)", (
                turn_id, now(), encode(item),
            ))

    def pending(self, turn_id=None):
        query = """
            SELECT pending.id, pending.created, pending.data, json_extract(completions.data, '$.metadata.rating')
            FROM pending LEFT JOIN completions ON pending.id=completions.turn
        """
        with self.connect() as db:
            rows = (db.execute(query + " WHERE pending.id=?", (turn_id,)) if turn_id
                    else db.execute(query + " ORDER BY pending.created, pending.rowid"))
            pending = []
            for uid, created, raw, rating in rows:
                item = json.loads(raw)
                if rating is not None:
                    item["rating"] = rating
                pending.append((uid, created, item))
            if not turn_id:
                return pending
            if not pending:
                raise ValueError("No pending turn with that ID")
            return pending[0][2]

    def update_completion(self, turn_id, metadata):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT data FROM completions WHERE turn=?", (turn_id,)).fetchone()
            if row is None:
                return None
            completion = json.loads(row[0])
            updated = {} if metadata is None else {**(completion.get("metadata") or {}), **metadata}
            if len(updated) > 16:
                raise ValueError("Expected at most 16 metadata fields")
            completion["metadata"] = updated
            db.execute("UPDATE completions SET data=? WHERE turn=?", (encode(completion), turn_id))
            return completion

    def save_example(self, db, turn_id, item, domain, group, evidence, oracle=None):
        example_id = example_key(domain, group, item["request"])
        item.update(evidence=evidence, turn=turn_id)
        if oracle:
            # Automated collection must preserve a previously reviewed correction.
            item["oracle"] = oracle
            statement = "INSERT INTO examples VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING"
        else:
            statement = "INSERT OR REPLACE INTO examples VALUES (?, ?, ?, ?, ?)"
        db.execute(statement, (example_id, domain, group, now(), encode(item)))
        return example_id

    def approve(self, turn_id, domain, group, evidence, answer, oracle=None, teacher=None):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT data FROM pending WHERE id=?", (turn_id,)).fetchone()
            if not row:
                if oracle:
                    return None
                raise ValueError("No pending turn with that ID")
            item = json.loads(row[0])
            if answer is not None:
                item["answer"] = answer
            if teacher is not None:
                item["teacher"] = teacher
            example_id = self.save_example(db, turn_id, item, domain, group, evidence, oracle)
            db.execute("DELETE FROM pending WHERE id=?", (turn_id,))
        return example_id

    def claim_attempt(self, turn, worker, started, expired, retry):
        with self.connect() as db:
            result = db.execute("""
                INSERT INTO learning_attempts SELECT id, ?, ?, 'running' FROM pending WHERE id=?
                ON CONFLICT(turn, worker) DO UPDATE SET started=excluded.started, status='running'
                WHERE (status='running' AND started < ?) OR (status='failed' AND started < ?)
                """, (worker, started, turn, expired, retry))
            return bool(result.rowcount)

    def finish_attempt(self, turn, worker, started, status):
        with self.connect() as db:
            db.execute("UPDATE learning_attempts SET status=? WHERE turn=? AND worker=? AND started=?",
                       (status, turn, worker, started))

    def stage_replacement(self, turn, worker, started, replacement, item):
        with self.connect() as db:
            result = db.execute("""
                INSERT INTO pending SELECT ?, ?, ? FROM learning_attempts
                WHERE turn=? AND worker=? AND started=? AND status='running'
                """, (replacement, now(), encode(item), turn, worker, started))
            if result.rowcount:
                db.execute("UPDATE learning_attempts SET status='review' WHERE turn=? AND worker=?", (turn, worker))
            return bool(result.rowcount)

    def revise(self, example_id, answer, evidence):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT data FROM examples WHERE id=?", (example_id,)).fetchone()
            if not row:
                raise ValueError("No approved example with that ID")
            item = json.loads(row[0])
            item.pop("oracle", None)
            item.pop("teacher", None)
            item.update(answer=answer, evidence=evidence, updated=now())
            db.execute("UPDATE examples SET data=? WHERE id=?", (encode(item), example_id))

    def discard(self, turn_id):
        with self.connect() as db:
            removed = db.execute("DELETE FROM pending WHERE id=?", (turn_id,)).rowcount
            stored = db.execute("DELETE FROM completions WHERE turn=?", (turn_id,)).rowcount
            return bool(removed or stored)

    def forget(self, example_id):
        with self.connect() as db:
            return bool(db.execute("DELETE FROM examples WHERE id=?", (example_id,)).rowcount)

    def examples(self, domain=None, example_id=None):
        conditions, values = [], []
        if domain is not None:
            conditions.append("domain=?")
            values.append(domain)
        if example_id is not None:
            conditions.append("id=?")
            values.append(example_id)
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        query = "SELECT id, domain, task_group, created, data FROM examples" + where + " ORDER BY id"
        with self.connect() as db:
            return [dict(id=uid, domain=domain, group=group, created=created, **json.loads(data))
                    for uid, domain, group, created, data in db.execute(query, values)]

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
