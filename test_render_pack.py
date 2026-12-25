"""Unit tests for scripts/render_pack.py and Hermes plugin_packs.parse_pack() compatibility."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent
SCRIPT_PATH = ROOT / "scripts" / "render_pack.py"

_SPEC = importlib.util.spec_from_file_location("render_pack", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
render_pack_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(render_pack_mod)

SAMPLE_SHA = "0123456789abcdef0123456789abcdef01234567"
UPPER_SHA = "0123456789ABCDEF0123456789ABCDEF01234567"

EXPECTED_CONFIG = {
    "mistral-acp-voice": {
        "enable_pcm_streaming": True,
        "pcm_sample_rate": 24000,
        "enable_realtime_stt": True,
    },
    "mistral-acp-extras": {
        "enable_web_search": True,
        "enable_web_extract": True,
        "enable_ocr": True,
        "enable_status": True,
    },
}


def _import_plugin_packs():
    try:
        from hermes_cli import plugin_packs
        import hermes_yaml  # noqa: F401
    except ImportError:
        return None
    return plugin_packs


class RenderPackTest(unittest.TestCase):
    def test_exact_output_and_lowercase_normalization(self):
        expected = (
            "name: mistral-acp-suite\n"
            'version: "2.0.0"\n'
            'description: "Mistral Vibe ACP provider, Voxtral streaming voice, and web search/extract/OCR/status extras."\n'
            "plugins:\n"
            "  - name: mistral-acp\n"
            "    repo: M1n-74316D65/hermes-mistral-vibe\n"
            f"    ref: {SAMPLE_SHA}\n"
            "  - name: mistral-acp-voice\n"
            "    repo: M1n-74316D65/hermes-mistral-vibe\n"
            "    subdir: voice\n"
            f"    ref: {SAMPLE_SHA}\n"
            "  - name: mistral-acp-extras\n"
            "    repo: M1n-74316D65/hermes-mistral-vibe\n"
            "    subdir: extras\n"
            f"    ref: {SAMPLE_SHA}\n"
            "config:\n"
            "  mistral-acp-voice:\n"
            "    enable_pcm_streaming: true\n"
            "    pcm_sample_rate: 24000\n"
            "    enable_realtime_stt: true\n"
            "  mistral-acp-extras:\n"
            "    enable_web_search: true\n"
            "    enable_web_extract: true\n"
            "    enable_ocr: true\n"
            "    enable_status: true\n"
        )
        self.assertEqual(render_pack_mod.render_pack(SAMPLE_SHA), expected)
        self.assertEqual(render_pack_mod.render_pack(UPPER_SHA), expected)

    def test_custom_owner_repo_and_https_url(self):
        owner_repo = render_pack_mod.render_pack(SAMPLE_SHA, repo="ExampleOrg/custom-vibe")
        self.assertIn("    repo: ExampleOrg/custom-vibe\n", owner_repo)

        https_url = "https://github.com/ExampleOrg/custom-vibe.git"
        rendered_url = render_pack_mod.render_pack(SAMPLE_SHA, repo=https_url)
        self.assertIn(f'    repo: "{https_url}"\n', rendered_url)

    def test_invalid_commit_rejected(self):
        bad_commits = (
            "",
            "abc1234",
            SAMPLE_SHA[:-1],
            SAMPLE_SHA + "0",
            "v2.0.0",
            "main",
            "g" * 40,
            SAMPLE_SHA + "\n",
            " " + SAMPLE_SHA,
            None,
        )
        for bad in bad_commits:
            with self.subTest(commit=bad):
                with self.assertRaises(ValueError):
                    render_pack_mod.render_pack(bad)  # type: ignore[arg-type]

    def test_invalid_repo_rejected(self):
        bad_repos = (
            "",
            "barename",
            "a/b/c",
            "owner/repo\nname: evil",
            "owner/repo with space",
            "owner/repo\t",
            "../repo",
            "owner/..",
            "./repo",
            "http://github.com/owner/repo.git",
            "file:///tmp/repo",
            "ssh://git@github.com/owner/repo.git",
            "https://user:pass@github.com/owner/repo.git",
            "https://token@github.com/owner/repo.git",
            "https://github.com/owner/repo.git?ref=main",
            "https://github.com/owner/repo.git#voice",
            "https://github.com/",
            'https://github.com/owner/"repo".git',
            "https://github.com/owner/repo.git:bad",
            "https://github.com/owner/repo.git\r\n",
            None,
        )
        for bad in bad_repos:
            with self.subTest(repo=bad):
                with self.assertRaises(ValueError):
                    render_pack_mod.render_pack(SAMPLE_SHA, repo=bad)  # type: ignore[arg-type]

    def test_cli_stdout_and_output_file_and_errors(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            rc = render_pack_mod.main(["--commit", UPPER_SHA])
        self.assertEqual(rc, 0)
        self.assertEqual(stderr_buf.getvalue(), "")
        self.assertEqual(stdout_buf.getvalue(), render_pack_mod.render_pack(SAMPLE_SHA))

        out_path = tmp / "hermes-pack.yaml"
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            rc = render_pack_mod.main([
                "--commit", UPPER_SHA,
                "--repo", "ExampleOrg/custom-vibe",
                "-o", str(out_path),
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(stdout_buf.getvalue(), "")
        self.assertEqual(stderr_buf.getvalue(), "")
        self.assertEqual(
            out_path.read_text(encoding="utf-8"),
            render_pack_mod.render_pack(SAMPLE_SHA, repo="ExampleOrg/custom-vibe"),
        )

        # Bad commit exits non-zero with clear stderr message.
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            rc = render_pack_mod.main(["--commit", "not-a-sha"])
        self.assertNotEqual(rc, 0)
        self.assertEqual(stdout_buf.getvalue(), "")
        self.assertIn("40-character", stderr_buf.getvalue())

        # Unwritable output path exits non-zero.
        missing_parent = tmp / "does-not-exist" / "pack.yaml"
        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            rc = render_pack_mod.main(["--commit", SAMPLE_SHA, "-o", str(missing_parent)])
        self.assertNotEqual(rc, 0)
        self.assertIn("could not write", stderr_buf.getvalue())

        # Default --commit resolves git rev-parse HEAD.
        head_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        head_sha = head_proc.stdout.strip().lower()
        stdout_buf = io.StringIO()
        with contextlib.redirect_stdout(stdout_buf):
            rc = render_pack_mod.main([])
        self.assertEqual(rc, 0)
        self.assertIn(f"    ref: {head_sha}\n", stdout_buf.getvalue())

        # git failure exits non-zero cleanly.
        fake_fail = subprocess.CompletedProcess(
            args=["git", "rev-parse", "HEAD"], returncode=128, stdout="", stderr="fatal: not a git repo\n"
        )
        stderr_buf = io.StringIO()
        with mock.patch.object(render_pack_mod.subprocess, "run", return_value=fake_fail):
            with contextlib.redirect_stderr(stderr_buf):
                rc = render_pack_mod.main([])
        self.assertNotEqual(rc, 0)
        self.assertIn("git rev-parse HEAD", stderr_buf.getvalue())

    def test_hermes_parse_pack_accepts_rendered_yaml(self):
        plugin_packs = _import_plugin_packs()
        if plugin_packs is None:
            self.skipTest("hermes_cli.plugin_packs not importable in this environment")

        for repo in (
            render_pack_mod.DEFAULT_REPO,
            "https://github.com/ExampleOrg/custom-vibe.git",
        ):
            with self.subTest(repo=repo):
                text = render_pack_mod.render_pack(UPPER_SHA, repo=repo)
                pack = plugin_packs.parse_pack(text, source="render_pack.py")
                self.assertEqual(pack.name, "mistral-acp-suite")
                self.assertEqual(pack.version, "2.0.0")
                self.assertEqual(
                    pack.description,
                    "Mistral Vibe ACP provider, Voxtral streaming voice, and web search/extract/OCR/status extras.",
                )
                self.assertEqual(len(pack.plugins), 3)
                for entry in pack.plugins:
                    self.assertIsInstance(entry, plugin_packs.PackPluginEntry)
                self.assertEqual([e.name for e in pack.plugins], [
                    "mistral-acp",
                    "mistral-acp-voice",
                    "mistral-acp-extras",
                ])
                self.assertEqual([e.repo for e in pack.plugins], [repo, repo, repo])
                self.assertEqual([e.ref for e in pack.plugins], [SAMPLE_SHA] * 3)
                self.assertEqual(tuple(e.subdir for e in pack.plugins), (None, "voice", "extras"))
                self.assertEqual(pack.config, EXPECTED_CONFIG)
                for pid, seed in pack.config.items():
                    self.assertIsNone(plugin_packs._first_forbidden_key(seed), f"forbidden key in {pid}")


if __name__ == "__main__":
    unittest.main()
