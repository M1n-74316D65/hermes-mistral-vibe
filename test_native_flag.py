import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import vibe_session_model


KEY = "KEYMARK-not-a-real-provider-key"
INFO_FLAGS = ("--setup", "--help", "-h", "--version", "-v")
# Every module of vibe_session_model.REQUIRED_SYMBOLS (brief N2) and its parent packages, mocked by run_main(): the
# probe in main() then finds every symbol, under both interpreters.
MODULE_NAMES = (
    "acp", "acp.schema", "vibe", "vibe.acp", "vibe.acp.entrypoint", "vibe.acp.agent", "vibe.acp.exceptions",
    "vibe.app_server", "vibe.app_server._unified_harness_backend_adapter", "mistralai_vibe_local_harness",
    "mistralai_vibe_local_harness.vibe", "mistralai_vibe_local_harness.vibe.adapters",
    "mistralai_vibe_local_harness.vibe.adapters.mistral", "mistralai_vibe_local_harness.protocol", "mistralai",
    "mistralai.client", "mistralai.client.errors", "mistralai.client.utils",
    "mistralai.client.utils.retries", "vibe.utils", "vibe.utils.http", "httpx2",
    "vibe.app_server.web_tools", "vibe.app_server.web_tools._web_search", "vibe.app_server._billing",
    "mistralai.client.chat", "vibe.core", "vibe.core.config", "vibe.core.config._model_aliases",
    "vibe.app_server.web_tools._web_fetch", "mistralai.extra", "mistralai.extra.realtime",
)
START_ENV = {
    "MISTRAL_API_KEY": KEY, "DEBUG_MODE": "1", "VIBE_ENABLE_TELEMETRY": "true",
    "VIBE_ENABLE_CONNECTORS": "true", "VIBE_DEFAULT_AGENT": "auto-approve", "VIBE_DISABLED_TOOLS": "[]",
}
SAFE_ENV = {
    "VIBE_ENABLE_TELEMETRY": "false", "VIBE_ENABLE_CONNECTORS": "false",
    "VIBE_DEFAULT_AGENT": "ask", "VIBE_DISABLED_TOOLS": '["*"]',
    "VIBE_TOKEN_STORE": "file", "VIBE_TEST_DISABLE_KEYRING": "1",
}


def run_main(argv, installed="3.2.8"):
    modules = {}
    for name in MODULE_NAMES:
        module = Mock()
        if any(other.startswith(name + ".") for other in MODULE_NAMES):
            module.__path__ = []
        modules[name] = module
    agent_class = modules["vibe.acp.agent"].VibeAcpAgent
    original_setter = agent_class.set_config_option
    install = Mock()
    run_path = Mock(return_value={"install": install})
    error = None
    with patch.dict(sys.modules, modules), \
            patch.dict(os.environ, START_ENV, clear=True), \
            patch.object(vibe_session_model, "version", return_value=installed), \
            patch("runpy.run_path", run_path), \
            patch.object(sys, "argv", ["vibe-acp", *argv]):
        try:
            vibe_session_model.main()
        except SystemExit as exc:
            error = exc
        return NS(error=error, argv=list(sys.argv), env=dict(os.environ), install=install, run_path=run_path,
                  original_setter=original_setter, agent_class=agent_class,
                  installed_setter=agent_class.set_config_option, modules=modules,
                  vibe_main=modules["vibe.acp.entrypoint"].main)


class NativeFlagTest(unittest.TestCase):
    def assert_setter_untouched(self, run):
        """Vibe 3.2.8 keeps a model choice to the session (brief F2): the r2 shim is gone, in every mode."""
        self.assertIs(run.installed_setter, run.original_setter)
        self.assertFalse(hasattr(vibe_session_model, "session_model_setter"))

    def test_flag_installs_native_patch(self):
        run = run_main(["--hermes-native"])
        self.assertIsNone(run.error)
        run.install.assert_called_once_with(run.agent_class)
        run.run_path.assert_called_once()
        self.assertEqual(Path(run.run_path.call_args.args[0]).name, "vibe_native_completion.py")
        self.assert_setter_untouched(run)
        self.assertEqual(run.env, SAFE_ENV)
        self.assertEqual(run.argv, ["vibe-acp"])
        run.vibe_main.assert_called_once_with()

    def test_without_flag_no_native_patch_but_same_safety(self):
        run = run_main([])
        self.assertIsNone(run.error)
        run.install.assert_not_called()
        self.assert_setter_untouched(run)
        self.assertEqual(run.env, SAFE_ENV)
        self.assertNotIn("MISTRAL_API_KEY", run.env)
        self.assertEqual(run.argv, ["vibe-acp"])
        run.vibe_main.assert_called_once_with()

    def test_every_flag_occurrence_is_removed(self):
        cases = (
            (["--hermes-native", "--hermes-native"], ["vibe-acp"]),
            (["--hermes-native", "--trace", "--hermes-native"], ["vibe-acp", "--trace"]),
        )
        for argv, expected in cases:
            with self.subTest(argv=argv):
                run = run_main(argv)
                self.assertIsNone(run.error)
                self.assertEqual(run.argv, expected)
                run.install.assert_called_once_with(run.agent_class)
                self.assert_setter_untouched(run)
                self.assertEqual(run.env, SAFE_ENV)

    def test_setup_and_info_flags_install_nothing(self):
        for flag in INFO_FLAGS:
            for native in (True, False):
                with self.subTest(flag=flag, native=native):
                    argv = ["--hermes-native", flag] if native else [flag]
                    run = run_main(argv)
                    self.assertIsNone(run.error)
                    run.install.assert_not_called()
                    run.run_path.assert_not_called()
                    self.assert_setter_untouched(run)
                    self.assertEqual(run.argv, ["vibe-acp", flag])
                    self.assertEqual(run.env, SAFE_ENV)
                    run.vibe_main.assert_called_once_with()

    def test_unsupported_version_fails_closed(self):
        run = run_main(["--hermes-native"], installed="2.24.5")
        self.assertIsInstance(run.error, SystemExit)
        self.assertIn("3.2.8", str(run.error))
        self.assertIn("2.24.5", str(run.error))
        run.install.assert_not_called()
        run.run_path.assert_not_called()
        self.assert_setter_untouched(run)
        run.vibe_main.assert_not_called()
        self.assertEqual(run.env, START_ENV)
        self.assertEqual(run.argv, ["vibe-acp", "--hermes-native"])

    def test_readme_fallback_paragraph(self):
        text = (Path(__file__).resolve().parent / "README.md").read_text(encoding="utf-8")
        blocks = [block for block in text.split("\n\n") if "To fall back" in block]
        self.assertEqual(len(blocks), 1)
        block = blocks[0].lower()
        for word in (
            "`vibetransport.default_args`",
            "`__init__.py`",
            "answers each turn",
            "one place",
            "not validated",
            "permission request",
            "prompt text",
            "structured tool calls",
            "streaming",
            "session-only",
        ):
            with self.subTest(word=word):
                self.assertIn(word, block)
        self.assertNotIn("launcher arguments", block)


if __name__ == "__main__":
    unittest.main()
