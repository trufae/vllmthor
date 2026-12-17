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

    def test_mixed_workload_normalizes_repeats_and_requires_answers(self):
        spec = importlib.util.spec_from_file_location(
            "compare_code", MODULE / "compare_code.py"
        )
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name, count, mode in (
                ("coding", 16, "default"),
                ("qa", 16, "default"),
                ("extra", 32, "off"),
            ):
                cases = [
                    dict(case=i, mode=mode, exact=i > 0, finish="stop", seconds=0.5)
                    for i in range(count)
                ]
                (directory / f"{name}.json").write_text(json.dumps(cases))
            for repeats in (1, 2):
                rows = [
                    dict(
                        clients=c,
                        elapsed=2,
                        drafts=8,
                        accepted=5,
                        cached_tokens=c * 102144,
                        samples=[dict(tps=99, output_bytes=40, ttft=0.1)] * c,
                    )
                    for c in (1, 4)
                    for _ in range(repeats * 8 // c)
                ]
                data = dict(tokens=192, rows=rows)
                (directory / "code.json").write_text(json.dumps(data))
                data.update(prefix_tokens=102400, prefix_sha256="hash")
                context = directory / "context.json"
                context.write_text(json.dumps(data))
                (row,) = report.workloads([directory])
                self.assertEqual(
                    (row["mixed_s"], row["answers_s"], row["exact"]), (72, 32, 61)
                )
            rows[0]["cached_tokens"] = 0
            context.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "insufficient prefix reuse"):
                list(report.workloads([directory]))
            rows[0]["cached_tokens"] = 102144
            context.write_text(json.dumps(data))
            (directory / "extra.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "32 ordered cases"):
                list(report.workloads([directory]))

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

    def test_launch_profiles(self):
        # Exercise the actual dispatch without contacting Docker, downloading
        # snapshots or replacing a server. Fake just the external dependencies.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "run-qwen4-good.sh").write_bytes(
                (ROOT / "run-qwen4-good.sh").read_bytes()
            )
            (root / "profiles.sh").write_text("SERVER_LABEL=stub\n")
            (root / "kernels").symlink_to(ROOT / "kernels")
            (root / "qwen4_ple.py").touch()
            (root / "bundle").mkdir()
            recipe = root / "configs/Qwen/Qwen4-35B-A3B/NVFP4_SFP8_DFLASH2_FG"
            recipe.mkdir(parents=True)
            for name in ("config.yaml", ".env"):
                (recipe / name).touch()
            for name, script in {
                "docker": 'case "$1" in image|ps) exit 0;; *) exit 1;; esac',
                "python3": "exit 0",
                "uvx": "exit 7",
                "run-qwen4.sh": (
                    'echo "${QWEN4_EXUO:-0}/${QWEN4_EXUO_TOP_K:-8}/'
                    "${QWEN4_EXUO_VERIFY_COST:-0}/${QWEN4_EXUO_ROUTER:-none}/"
                    "${QWEN4_EXUO_ADAPTIVE:-0}/${QWEN4_EXUO_STREAM_TILES:-0}/"
                    '${QWEN4_KV_CACHE_BYTES:-auto}/${GPU_MEMORY_UTILIZATION:-unset}"'
                ),
            }.items():
                file = root / name
                file.write_text("#!/bin/sh\n" + script + "\n")
                file.chmod(0o755)
            # Supply all pinned files as tiny placeholders for the original.
            for repo, rev, files in [
                ("Dflash2", runtime.DRAFT_REV, ["config.json", "model.safetensors"]),
                (
                    "NVFP4",
                    runtime.TARGET_REV,
                    [
                        "config.json",
                        "generation_config.json",
                        "hf_quant_config.json",
                        "model.safetensors.index.json",
                    ]
                    + [f"model-{i:05d}-of-00011.safetensors" for i in range(1, 12)]
                    + [
                        "tokenizer-compat/" + n
                        for n in (
                            "tokenizer.json",
                            "tokenizer_config.json",
                            "chat_template.jinja",
                            "merges.txt",
                            "vocab.json",
                        )
                    ],
                ),
            ]:
                snapshot = (
                    root
                    / ".cache/huggingface/hub"
                    / ("models--RadixArk--Qwen4-35B-A3B-" + repo)
                    / "snapshots"
                    / rev
                )
                for name in files:
                    (snapshot / name).parent.mkdir(exist_ok=True, parents=True)
                    (snapshot / name).write_text("stub")
            for options, tuning, expected in [
                ([], "latin", "0/8/0/none/0/0"),
                (["--exuo", "--router", "aligned"], "latin", "1/8/0/aligned/0/0"),
                (["--exuo-fast"], "latin", "1/8/4/aligned/82/1"),
                (["--exuo"], "latin", "1/8/0/padded/0/0"),
                (["--exuo", "--verify-cost", "5"], "latin", "1/8/5/padded/0/0"),
                (["--exuo", "--experts-per-token", "4"], "latin", "1/4/0/padded/0/0"),
                (["--original"], "latin", "0/8/0/none/0/0"),
                ([], "stock", "0/8/0/none/0/0"),
            ]:
                env = dict(
                    HOME=tmp,
                    PATH=tmp + os.pathsep + os.environ["PATH"],
                    QWEN4_RECLAIM="0",
                    QWEN4_DFLASH_TUNING=tuning,
                    QWEN4_MJOLNIR_DIR=tmp,
                    EXUO_ROOT=tmp,
                    QWEN4_EXUO_DIR=str(root / "bundle"),
                )
                result = subprocess.check_output(
                    ["bash", root / "run-qwen4-good.sh", *options], env=env, text=True
                )
                budget = "34359738368/0.30" if tuning == "latin" else "auto/unset"
                self.assertEqual(result.splitlines()[-1], f"{expected}/{budget}")
                if not options and tuning == "latin":
                    for overrides, budget in (
                        ({"GPU_MEMORY_UTILIZATION": "0.80"}, "auto/0.80"),
                        ({"QWEN4_KV_CACHE_BYTES": "1234"}, "1234/0.30"),
                    ):
                        result = subprocess.check_output(
                            ["bash", root / "run-qwen4-good.sh"],
                            env=env | overrides,
                            text=True,
                        )
                        self.assertEqual(
                            result.splitlines()[-1], f"{expected}/{budget}"
                        )

    def test_bad_options_rejected_before_launch(self):
        for action, *options in [
            ("--exuo-fast", "--experts-per-token", "4"),
            ("--exuo", "--adaptive-experts", "49"),
            ("--exuo", "--adaptive-experts", "99", "--experts-per-token", "6"),
            ("--exuo", "--adaptive-experts", "88", "--full-edge-layers", "2"),
            ("--exuo", "--verify-percent", "101"),
            ("--exuo", "--verify-cost", "0"),
            ("--exuo", "--verify-cost", "4", "--verify-percent", "3"),
            ("--exuo", "--ple-int3", "--ple-nvfp4"),
            ("--exuo", "--keep-characters", "unknown"),
            ("--exuo", "--calibration", "/does/not/exist"),
            ("--exuo-build", "--ple-int3"),
            ("--exuo-build", "--stream-tiles"),
            ("--exuo-build", "--verify-percent", "5"),
            ("--original", "--router", "padded"),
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

                with patch.dict(
                    os.environ,
                    QWEN4_EXUO_ROUTER=mode,
                    QWEN4_EXUO_ADAPTIVE="82",
                    QWEN4_EXUO_INT3="1",
                    QWEN4_EXUO_TOP_K="8",
                    QWEN4_EXUO_FULL_EDGE="0",
                ):
                    files = runtime.patches(lib)
                    self.assertIn(
                        "budget_experts(topk_weights, topk_indices, 82)",
                        files[runtime.TOPK],
                    )
                    self.assertIn("pack_shard(loaded_weight", files[runtime.PLE])
                    self.assertIn(
                        "return lookup(layer, input_)", files[runtime.COMMON_PLE]
                    )
                    self.assertIn("mjolnir/ple_int3.py", files)
                    with patch.dict(os.environ, QWEN4_EXUO_TOP_K="6"):
                        with self.assertRaisesRegex(ValueError, "top eight"):
                            runtime.patches(lib)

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
