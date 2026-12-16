"""Read-only Exuo preflight and launcher checks, with no Docker or weights."""

import importlib.util
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "kernels/qwen4/exuo"
spec = importlib.util.spec_from_file_location("thor_exuo", MODULE / "runtime.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class Exuo(unittest.TestCase):
    def test_comparison_requires_matched_runs(self):
        spec = importlib.util.spec_from_file_location(
            "compare_code", MODULE / "compare_code.py"
        )
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
        rows = []
        for clients in (1, 4):
            batch = dict(
                clients=clients,
                elapsed=2,
                samples=[dict(tps=12, output_bytes=40, ttft=0.1)] * clients,
                drafts=5 * clients,
                accepted=15 * clients,
                cached_tokens=102144 * clients,
            )
            rows.extend([batch] * (8 // clients))
        with tempfile.TemporaryDirectory() as tmp:
            path, other = (Path(tmp) / s for s in ("first", "second"))
            run = dict(tokens=20, rows=rows, prefix_tokens=102400, prefix_sha256="one")
            path.write_text(json.dumps(run))
            _, one, four = next(report.compare([path]))
            self.assertEqual((one["wall"], four["wall"]), (10, 40))
            self.assertEqual((four["cached"], four["accepted"]), (102144, 3))
            other.write_text(json.dumps(dict(run, prefix_sha256="two")))
            with self.assertRaisesRegex(ValueError, "different prefix"):
                list(report.compare([path, other]))
            other.write_text(json.dumps(dict(run, rows=rows[:-1])))
            with self.assertRaisesRegex(ValueError, "all eight"):
                list(report.compare([other]))

    def test_shared_benchmark_prefix(self):
        spec = importlib.util.spec_from_file_location(
            "bench_code", MODULE / "bench_code.py"
        )
        benchmark = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", sys.path.copy()):
            spec.loader.exec_module(benchmark)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefix"
            path.write_text("shared text")
            args = SimpleNamespace(
                prefix_file=path, prefix_tokens=2, url="", model="qwen4"
            )
            with (
                patch.object(benchmark, "tokenize", return_value=[9, 8, 7]),
                patch.object(benchmark, "post") as post,
            ):
                post.return_value = io.StringIO('{"prompt":"shared"}')
                self.assertEqual(
                    benchmark.reference_prefix(args),
                    ([9, 8], sha256(b"shared").hexdigest()),
                )
                post.assert_called_once_with(
                    "", "detokenize", dict(model="qwen4", tokens=[9, 8])
                )
                post.return_value = io.StringIO('{"prompt":"mismatch"}')
                with self.assertRaisesRegex(ValueError, "round-trip"):
                    benchmark.reference_prefix(args)
                args.prefix_tokens = 4
                with self.assertRaisesRegex(ValueError, "Only 3"):
                    benchmark.reference_prefix(args)

    def test_bad_options_rejected_before_launch(self):
        for action, *options in [
            ("--exuo", "--threshold", "101"),
            ("--exuo", "--threshold", "080"),
            ("--exuo", "--threshold"),
            ("--exuo", "--router", "bad"),
            ("--exuo", "--full-edge-layers", "20"),
            ("--exuo", "--experts-per-token", "0"),
            ("--exuo", "--experts-per-token", "9"),
            ("--exuo-build", "--experts-per-token", "6"),
            ("--exuo-plan", "--router", "compact"),
        ]:
            with self.subTest(action=action, options=options):
                result = subprocess.run(
                    [ROOT / "run-qwen4-good.sh", action, *options],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Stopping", result.stdout)

    def test_plan_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            uv = Path(tmp) / "uv"
            uv.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            uv.chmod(0o755)
            for options, suffix, cutoff in [
                ([], "", "80"),
                (["--ple-nvfp4"], "-ple4", "80"),
                (["--threshold", "85"], "-p85", "85"),
                (["--ple-nvfp4", "--threshold", "100"], "-p100-ple4", "100"),
            ]:
                env = dict(HOME=tmp, PATH=tmp + os.pathsep + os.environ["PATH"])
                result = subprocess.check_output(
                    [ROOT / "run-qwen4-good.sh", "--exuo-plan", *options],
                    env=env,
                    text=True,
                )
                self.assertIn(f"{tmp}/.cache/vllmqwen/qwen4-exuo{suffix} (PLE", result)
                self.assertTrue(result.endswith(f"--threshold\n{cutoff}\n"))

    @unittest.skipUnless(
        (Path(sysconfig.get_path("purelib")) / runtime.MODEL).is_file(),
        "requires the pinned Mjolnir image",
    )
    def test_router_patches(self):
        lib = Path(sysconfig.get_path("purelib"))
        with patch.dict(sys.modules, {"qwen4_ple": SimpleNamespace(patch=lambda s: s)}):
            for mode in ("compact", "padded", "aligned"):
                with patch.dict(
                    os.environ,
                    QWEN4_EXUO_ROUTER=mode,
                    QWEN4_EXUO_TOP_K="6",
                    QWEN4_EXUO_FULL_EDGE="4",
                ):
                    files = runtime.patches(lib)
                    self.assertIn("num_experts_per_tok = 6", files[runtime.MODEL])
                    self.assertIn(
                        "4 <= self.layer_idx < config.num_hidden_layers - 4",
                        files[runtime.MODEL],
                    )
                    self.assertEqual(runtime.TOPK in files, mode == "padded")
                    self.assertEqual(runtime.GATE in files, mode == "aligned")
                    if mode == "padded":
                        self.assertIn("value=-torch.inf", files[runtime.TOPK])
                    elif mode == "aligned":
                        self.assertIn("bias[width:] = -torch.inf", files[runtime.MODEL])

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
