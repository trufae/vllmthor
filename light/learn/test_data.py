"""Local learning store audit and backup lifecycle checks."""

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from data import collect, open_snapshot, prune, restore, snapshot, verify_store
from oracles import index_oracles, request_key
from store import Store, encode


class DataTests(unittest.TestCase):
    def test_collect_backup_restore_and_remove(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Store(root / "state")
            request = {"messages": [{"role": "user", "content": "What was the result?"}]}
            answer = {"role": "assistant", "content": '{"passed": false}'}
            store.stage("passed", request, answer, "local")
            store.stage("wrong", request, dict(answer, content='{"passed": 0}'), "local")
            oracle = dict(domain="status", group="repository", evidence="Checked exit status",
                          request_sha256=request_key(request), expected_json={"passed": False})
            results = collect(store, index_oracles([oracle]))
            self.assertEqual(results["mismatched"], 1)
            approved, = results["verified"]
            uid = approved["example"]

            archive = root / "snapshot.sqlite3"
            with store.connect() as db:
                db.execute("UPDATE pending SET created='2000-01-01T00:00:00+00:00'")
                db.commit()
                snapshot(db, archive)
                with self.assertRaises(FileExistsError):
                    snapshot(db, archive)
            restored = root / "restored"
            restore(archive, restored)
            with self.assertRaises(FileExistsError):
                restore(archive, restored)
            backup_store = Store(restored)
            with backup_store.connect() as db:
                self.assertTrue(verify_store(db)["ok"])
            self.assertEqual(prune(store, 30, False)["pending"], 1)
            self.assertEqual(len(store.pending()), 1)
            self.assertEqual(prune(store, 30, True)["pending"], 1)
            self.assertTrue(store.forget(uid))
            self.assertEqual(store.examples(), [])
            self.assertEqual(len(backup_store.examples()), 1)

            # A structurally sound SQLite snapshot can still contain an invalid example.
            with backup_store.connect() as db:
                raw, = db.execute("SELECT data FROM examples WHERE id=?", (uid,)).fetchone()
                changed = json.loads(raw)
                changed["answer"]["content"] = '{"passed":true}'
                db.execute("UPDATE examples SET data=? WHERE id=?", (encode(changed), uid))
            with closing(open_snapshot(backup_store.path)) as db:
                report = verify_store(db)
            self.assertFalse(report["ok"])
            self.assertIn(f"Oracle mismatch for approved example {uid}", report["problems"])
