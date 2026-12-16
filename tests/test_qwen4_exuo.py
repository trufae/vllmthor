"""Read-only Exuo preflight and launcher checks, with no Docker or weights."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "kernels/qwen4/exuo"
spec = importlib.util.spec_from_file_location("thor_exuo", MODULE / "runtime.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class Exuo(unittest.TestCase):
    def test_trace_and_cutoff(self):
        data = json.loads((MODULE / "routes.json").read_text())
        self.assertEqual(len(data["samples"]), 10)
        removed = []
        for a, b in zip(data["excluded"], data["retained"], strict=True):
            self.assertEqual(sum(a), 1490 * 8)
            self.assertEqual(sum(b), 5685 * 8)
            self.assertEqual(len(a), 256)
            removed.append(sum(x > 4 * y for x, y in zip(a, b, strict=True)))
        self.assertEqual(len(removed), 40)
        self.assertEqual(sum(removed), 311)

    def test_removed_expert_report(self):
        baseline = json.loads((MODULE / "routes.json").read_text())
        replay = json.loads((MODULE / "results/repeat.json").read_text())
        self.assertEqual(baseline["samples"], replay["samples"])
        html = (MODULE / "results/experts.html").read_text()
        data = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
        ids = {
            (i, j)
            for i, row in enumerate(baseline["excluded"])
            for j, hits in enumerate(row)
            if hits > 4 * baseline["retained"][i][j]
        }
        rows = data["rows"]
        self.assertEqual({(r["layer"], r["expert"]) for r in rows}, ids)
        self.assertEqual(len(rows), len(ids))
        samples = data["samples"]
        self.assertEqual(len(samples), 18)
        for r in rows:
            i, j = r["layer"], r["expert"]
            matching = 0
            for col, (s, hits) in enumerate(zip(samples, r["hits"], strict=True)):
                self.assertEqual(hits[0], sum(n for idx, n in hits[1:]))
                self.assertLessEqual(hits[0], s["size"])
                if col < 10 and s["filter"]:
                    matching += hits[0]
            self.assertEqual(matching, replay["excluded"][i][j])

    def test_invalid_budget_before_stopping(self):
        result = subprocess.run(
            [ROOT / "run-qwen4-good.sh"],
            env=dict(os.environ, QWEN4_KV_CACHE_BYTES="32GiB"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("positive integer", result.stderr)

    def test_recipe(self):
        text = (
            "model: RadixArk/Qwen4-35B-A3B-NVFP4\n"
            f"revision: {runtime.TARGET_REV}\n"
            "tokenizer: /data/models/huggingface/models--RadixArk--Qwen4-35B-A3B-NVFP4/"
            f"snapshots/{runtime.TARGET_REV}/tokenizer-compat\n"
            "speculative-config:\n  model: RadixArk/Qwen4-35B-A3B-Dflash2\n"
            f"  revision: {runtime.DRAFT_REV}\n  num_speculative_tokens: 7\n"
        )
        result = runtime.recipe(text)
        self.assertIn("model: /model\ntokenizer: /model\n", result)
        self.assertIn("  model: /draft\n  num_speculative_tokens: 7", result)
        self.assertNotIn("revision:", result)
        with self.assertRaises(ValueError):
            runtime.recipe(text.replace(runtime.DRAFT_REV, "wrong"))

    def test_incomplete_export_rejected_before_serving(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "qwen4_ple.py").touch()
            env = dict(
                os.environ,
                HOME=tmp,
                HF_CACHE=tmp,
                VLLM_CACHE=tmp,
                EXUO_ROOT=tmp,
                QWEN4_EXUO_DIR=tmp,
                QWEN4_DFLASH_TUNING="latin",
            )
            result = subprocess.run(
                [ROOT / "run-qwen4-good.sh", "--exuo-build"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("exuo.json", result.stderr)
            self.assertNotIn("Reclaiming", result.stdout)

    def test_exuo_requires_latin(self):
        result = subprocess.run(
            [ROOT / "run-qwen4-good.sh", "--exuo"],
            env=dict(os.environ, QWEN4_DFLASH_TUNING="stock"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("QWEN4_DFLASH_TUNING=latin", result.stderr)


if __name__ == "__main__":
    unittest.main()
