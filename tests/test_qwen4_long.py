"""Qwen4 prefix checks and an installer regression test for the pinned image."""

import io
import json
import os
import shutil
import sys
import sysconfig
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

TUNING = Path(__file__).resolve().parents[1] / "kernels/qwen4/tuning"
with patch.object(sys, "path", [str(TUNING), *sys.path]):
    import audit_dflash2
    import bench_context
    import thor_dflash2
    import thor_latin

LIB = Path(sysconfig.get_path("purelib"))


@unittest.skipUnless(
    Path("/.dockerenv").is_file() and (LIB / thor_dflash2.HEAD).is_file(),
    "requires the pinned Mjolnir image",
)
class InstallerTests(unittest.TestCase):
    def test_patch_and_fallback(self):
        for mode, flag, custom_dtype, damaged in (
            ("latin", "1", False, False),
            ("latin", "0", False, False),
            ("latin", "1", True, False),
            ("latin", "1", False, True),
            ("compact", "1", False, False),
            ("wide", "1", False, False),
            ("balanced", "1", False, False),
            ("batch", "1", False, False),
        ):
            with (
                self.subTest(
                    mode=mode, flag=flag, custom_dtype=custom_dtype, damaged=damaged
                ),
                tempfile.TemporaryDirectory() as root,
            ):
                self.check_install(Path(root), mode, flag, custom_dtype, damaged)

    def check_install(self, root, mode, flag, custom_dtype, damaged):
        d = thor_dflash2
        for name in (*d.DIGESTS, d.STATES, d.DRAFT_ATTN, d.HC_OPS):
            (root / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(LIB / name, root / name)
        if damaged:
            (root / d.HC_OPS).write_text("# unexpected version\n")
        cfg = root / "recipe.yaml"
        cfg.write_text(
            "speculative-config:\n  num_speculative_tokens: 7\n  attention_backend: FLASHINFER\n"
        )
        args = [d.__file__, mode, "serve", "--config", str(cfg)]
        if custom_dtype:
            args.extend(["--mamba-ssm-cache-dtype", "float32"])
        with (
            patch.object(sys, "argv", args),
            patch.dict(os.environ, {"QWEN4_THOR_LONG": flag}),
            patch.object(sysconfig, "get_path", return_value=str(root)),
            patch.object(tempfile, "tempdir", str(root)),
            patch.object(os, "execvp") as launch,
            patch.object(thor_latin, "configure_latin"),
            redirect_stdout(io.StringIO()) as log,
        ):
            d.main()
        launch.assert_called_once()
        cmd = launch.call_args.args[1]
        enabled = mode == "latin" and flag == "1" and not damaged
        self.assertEqual(
            "--prefix-cache-retention-interval" in cmd, enabled and not custom_dtype
        )
        self.assertEqual("tuning skipped" in log.getvalue(), damaged)
        self.assertEqual((root / "mjolnir/thor_prefill.py").exists(), enabled)
        self.assertEqual((root / "mjolnir/thor_decode.py").exists(), enabled)
        self.assertEqual("try_prefill" in (root / d.HC).read_text(), enabled)
        self.assertEqual("wide_fp8" in (root / d.SIDE).read_text(), enabled)
        if damaged:
            self.assertEqual(cmd, ["vllm", *args[2:]])
            for name in d.DIGESTS:
                self.assertEqual((root / name).read_bytes(), (LIB / name).read_bytes())


class PrefixTests(unittest.TestCase):
    def test_usage_is_token_weighted_and_local(self):
        lines = [
            'vllm:prefix_cache_queries_total{engine="0"} 100',
            'vllm:prefix_cache_hits_total{engine="0"} 25',
            'vllm:prefix_cache_queries_total{engine="1"} 1e3',
            'vllm:prefix_cache_hits_total{engine="1"} 525.0',
            'vllm:external_prefix_cache_hits_total{engine="1"} 20',
        ]
        self.assertEqual(
            audit_dflash2.prefix_usage(lines),
            {"queried_tokens": 1100, "reused_tokens": 550, "fraction": 0.5},
        )
        self.assertIsNone(audit_dflash2.prefix_usage(lines[:1]))
        zeros = [line.split()[0] + " 0" for line in lines[:2]]
        self.assertIsNone(audit_dflash2.prefix_usage(zeros)["fraction"])

    def test_edit_preserves_length_and_only_changes_the_suffix(self):
        args = SimpleNamespace(
            url="",
            model="qwen4",
            edit=True,
            source=None,
            warm_runs=1,
            profile=False,
            chat_check=False,
            tokens=128,
        )
        samples = []

        def run(_, inputs, seed, tokens):
            samples.append(inputs)
            return {
                "cached_tokens": 0,
                "ttft": 1,
                "tps": 1,
                "step_ms": 1,
                "accepted_avg": 1,
            }

        with (
            patch.object(
                bench_context,
                "tokenize",
                side_effect=lambda url, model, s: list(s.encode()),
            ),
            patch.object(bench_context, "run", side_effect=run),
            patch.object(
                bench_context,
                "post",
                return_value=io.BytesIO(b'{"choices":[{"text":""}]}'),
            ),
            redirect_stdout(io.StringIO()),
        ):
            result = bench_context.experiment(args, [42] * 2048, 2048, "trial")
        cold, repeated, edited = samples
        offset = result["edited"]["unchanged_prefix"]
        self.assertEqual(cold, repeated)
        self.assertEqual(len(edited), len(cold))
        self.assertEqual(cold[:offset], edited[:offset])
        self.assertNotEqual(cold[offset], edited[offset])
        self.assertEqual(cold[offset + 8 :], edited[offset + 8 :])

    def test_edited_chat_rejects_stale_value(self):
        args = SimpleNamespace(url="", model="qwen4", edit=True)
        old = "ARCHIVE-012-045"
        messages = []

        def respond(url, endpoint, body):
            if endpoint == "detokenize":
                data = {"prompt": old}
            else:
                messages.append(body["messages"][0]["content"])
                data = {
                    "choices": [{"message": {"content": old}}],
                    "usage": {"prompt_tokens": 50},
                }
            return io.BytesIO(json.dumps(data).encode())

        with (
            patch.object(bench_context, "post", side_effect=respond),
            patch.object(
                bench_context,
                "idle_metrics",
                return_value={"prefix_cache_hits_total": 0},
            ),
            redirect_stdout(io.StringIO()),
        ):
            result = bench_context.chat_retrieval(args, [1] * 10, 10, [2], old)
        self.assertIn(old, messages[1])
        self.assertNotIn(old, messages[2])
        self.assertTrue(result["default"]["exact"])
        self.assertFalse(result["edited"]["exact"])
