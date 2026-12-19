from contextlib import contextmanager
from contextlib import redirect_stderr
import importlib
from importlib.metadata import PackageNotFoundError
import io
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import vibe_session_model

KEY = "KEYMARK-not-a-real-provider-key"
ALLOW = "MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE"
INFO_FLAGS = ("--setup", "--help", "-h", "--version", "-v")
REQUIRED = (
    "acp:RequestError", "acp.schema:AgentMessageChunk", "acp.schema:AgentThoughtChunk",
    "acp.schema:TextContentBlock", "acp.schema:SetSessionConfigOptionResponse", "vibe.acp.entrypoint:main",
    "vibe.acp.agent:VibeAcpAgent.ext_method", "vibe.acp.agent:VibeAcpAgent.prompt",
    "vibe.acp.agent:VibeAcpAgent.set_config_option", "vibe.acp.agent:VibeAcpAgent._get_session",
    "vibe.acp.agent:VibeAcpAgent._config_options", "vibe.acp.exceptions:InvalidRequestError",
    "vibe.app_server._legacy_session_runtime:LegacySessionRuntimeController._open_runtime",
    "vibe.app_server.protocol:ConfigWriteOpWire", "vibe.core.config:DEFAULT_MISTRAL_API_ENV_KEY",
    "vibe.core.config.layers.overrides:OverridesLayer.NAME",
    "vibe.core.tools.mcp.registry:MCPRegistry.get_tools_async",
    "vibe.core.types:AvailableTool", "vibe.core.types:LLMMessage",
    "vibe.core.agent_loop._loop:AgentLoop._build_backend_metadata",
    "vibe.core.agent_loop._loop:AgentLoop._get_extra_headers",
    "vibe.core.agent_loop._loop:AgentLoop._update_stats",
    "vibe.core.llm.backend.mistral:MistralBackend.complete",
    "vibe.core.llm.backend.mistral:MistralBackend.complete_streaming",
)
REQUIRED_MODULES = (
    "acp", "acp.schema", "vibe.acp.entrypoint", "vibe.acp.agent", "vibe.acp.exceptions",
    "vibe.app_server._legacy_session_runtime", "vibe.app_server.protocol", "vibe.core.config",
    "vibe.core.config.layers.overrides", "vibe.core.tools.mcp.registry", "vibe.core.types",
    "vibe.core.agent_loop._loop", "vibe.core.llm.backend.mistral",
)
MODULE_NAMES = (
    "acp", "acp.schema", "vibe", "vibe.acp", "vibe.acp.entrypoint", "vibe.acp.agent", "vibe.acp.exceptions",
    "vibe.app_server", "vibe.app_server._legacy_session_runtime", "vibe.app_server.protocol", "vibe.core",
    "vibe.core.config", "vibe.core.config.layers", "vibe.core.config.layers.overrides", "vibe.core.tools",
    "vibe.core.tools.mcp", "vibe.core.tools.mcp.registry", "vibe.core.types", "vibe.core.agent_loop",
    "vibe.core.agent_loop._loop", "vibe.core.llm", "vibe.core.llm.backend", "vibe.core.llm.backend.mistral",
)
START_ENV = {
    "MISTRAL_API_KEY": KEY, "DEBUG_MODE": "1", "VIBE_ENABLE_TELEMETRY": "true",
    "VIBE_ENABLE_CONNECTORS": "true", "VIBE_DEFAULT_AGENT": "auto-approve", "VIBE_DISABLED_TOOLS": "[]",
}
SAFE_ENV = {
    "VIBE_ENABLE_TELEMETRY": "false", "VIBE_ENABLE_CONNECTORS": "false",
    "VIBE_DEFAULT_AGENT": "ask", "VIBE_DISABLED_TOOLS": '["*"]',
}
REFUSED_327 = (
    "Mistral Vibe 3.2.7 is not validated with this plugin (validated: 2.24.5). "
    "Install 2.24.5, or set MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE=1 to try it."
)
WARNING_327 = (
    "Warning: Mistral Vibe 3.2.7 is not validated with this plugin (validated: 2.24.5); "
    "running because MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE=1."
)


class FakeImport:
    """Stands for vibe_session_model.import_module: returns fake modules, records every call."""

    def __init__(self, modules, errors):
        self.modules = modules
        self.errors = errors
        self.calls = []

    def __call__(self, name, package=None):
        self.calls.append(name)
        if name in self.errors:
            raise self.errors[name]
        return self.modules[name]


def build_import(errors=None, drop=()):
    """Fake modules holding every entry of REQUIRED, except the entries in `drop` (their last attribute)."""
    modules = {}
    for entry in REQUIRED:
        module_name, path = entry.split(":")
        node = modules.setdefault(module_name, NS())
        parts = path.split(".")
        for part in parts[:-1]:
            if not hasattr(node, part):
                setattr(node, part, NS())
            node = getattr(node, part)
        if entry not in drop:
            setattr(node, parts[-1], object())
    return FakeImport(modules, dict(errors or {}))


class RaisingAttributes:
    """A module whose every attribute lookup raises something other than AttributeError."""

    def __getattr__(self, name):
        raise RuntimeError("attribute lookup failed")


class BlockVibeImports:
    """A meta path finder that records and refuses any import of `vibe` or `acp` modules."""

    def __init__(self):
        self.names = []

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("vibe", "acp"):
            self.names.append(name)
            raise ImportError(f"blocked {name}")
        return None


@contextmanager
def no_vibe_modules():
    saved = {name: module for name, module in sys.modules.items() if name.split(".")[0] in ("vibe", "acp")}
    for name in saved:
        del sys.modules[name]
    finder = BlockVibeImports()
    sys.meta_path.insert(0, finder)
    try:
        yield finder
    finally:
        sys.meta_path.remove(finder)
        sys.modules.update(saved)


def probe(fake):
    with patch.object(vibe_session_model, "import_module", fake):
        return vibe_session_model.probe_symbols()


def refuse(argv, env, fake, installed="2.24.5", version_error=None):
    """Run main() with no Vibe module importable; return what happened (main is expected to refuse)."""
    version = Mock(side_effect=version_error) if version_error else Mock(return_value=installed)
    stderr = io.StringIO()
    error = None
    with no_vibe_modules() as finder, \
            patch.dict(os.environ, env, clear=True), \
            patch.object(vibe_session_model, "version", version), \
            patch.object(vibe_session_model, "import_module", fake), \
            patch.object(sys, "argv", ["vibe-acp", *argv]), \
            redirect_stderr(stderr):
        try:
            vibe_session_model.main()
        except SystemExit as exc:
            error = exc
        return NS(error=error, env=dict(os.environ), argv=list(sys.argv), stderr=stderr.getvalue(),
                  blocked=list(finder.names), version=version)


def launch(argv, env, fake, installed="2.24.5"):
    """Run main() with every Vibe module mocked (as test_native_flag.run_main does); the launch should go on."""
    modules = {}
    for name in MODULE_NAMES:
        module = Mock()
        if any(other.startswith(name + ".") for other in MODULE_NAMES):
            module.__path__ = []
        modules[name] = module
    modules["vibe.core.config.layers.overrides"].OverridesLayer.NAME = "overrides"
    agent_class = modules["vibe.acp.agent"].VibeAcpAgent
    install = Mock()
    run_path = Mock(return_value={"install": install})
    stderr = io.StringIO()
    error = None
    with patch.dict(sys.modules, modules), \
            patch.dict(os.environ, env, clear=True), \
            patch.object(vibe_session_model, "version", return_value=installed), \
            patch.object(vibe_session_model, "import_module", fake), \
            patch("runpy.run_path", run_path), \
            patch.object(sys, "argv", ["vibe-acp", *argv]), \
            redirect_stderr(stderr):
        try:
            vibe_session_model.main()
        except SystemExit as exc:
            error = exc
        return NS(error=error, env=dict(os.environ), argv=list(sys.argv), stderr=stderr.getvalue(),
                  install=install, agent_class=agent_class, vibe_main=modules["vibe.acp.entrypoint"].main)


class CapabilityProbeTest(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(vibe_session_model.SUPPORTED_VERSION, "2.24.5")
        self.assertEqual(vibe_session_model.VALIDATED_VERSIONS, ("2.24.5",))
        self.assertIsInstance(vibe_session_model.VALIDATED_VERSIONS, tuple)
        self.assertEqual(vibe_session_model.REQUIRED_SYMBOLS, REQUIRED)
        self.assertIsInstance(vibe_session_model.REQUIRED_SYMBOLS, tuple)
        self.assertEqual(len(REQUIRED), 24)
        self.assertIs(vibe_session_model.import_module, importlib.import_module)

    def test_all_present(self):
        fake = build_import()
        self.assertEqual(probe(fake), [])
        self.assertEqual(sorted(set(fake.calls)), sorted(REQUIRED_MODULES))
        self.assertEqual(len(REQUIRED_MODULES), 13)

    def test_missing_module_lists_its_entries(self):
        fake = build_import(errors={"vibe.core.types": ImportError("gone")})
        self.assertEqual(probe(fake), ["vibe.core.types:AvailableTool", "vibe.core.types:LLMMessage"])

    def test_missing_modules_keep_required_order(self):
        fake = build_import(errors={
            "acp": ImportError("gone"),
            "acp.schema": ImportError("gone"),
            "vibe.core.llm.backend.mistral": ImportError("gone"),
        })
        self.assertEqual(probe(fake), [
            "acp:RequestError",
            "acp.schema:AgentMessageChunk",
            "acp.schema:AgentThoughtChunk",
            "acp.schema:TextContentBlock",
            "acp.schema:SetSessionConfigOptionResponse",
            "vibe.core.llm.backend.mistral:MistralBackend.complete",
            "vibe.core.llm.backend.mistral:MistralBackend.complete_streaming",
        ])

    def test_missing_attribute(self):
        fake = build_import(drop=("vibe.core.agent_loop._loop:AgentLoop._update_stats",))
        self.assertEqual(probe(fake), ["vibe.core.agent_loop._loop:AgentLoop._update_stats"])

    def test_missing_class_lists_its_methods(self):
        fake = build_import()
        fake.modules["vibe.acp.agent"] = NS()
        self.assertEqual(probe(fake), [
            "vibe.acp.agent:VibeAcpAgent.ext_method",
            "vibe.acp.agent:VibeAcpAgent.prompt",
            "vibe.acp.agent:VibeAcpAgent.set_config_option",
            "vibe.acp.agent:VibeAcpAgent._get_session",
            "vibe.acp.agent:VibeAcpAgent._config_options",
        ])

    def test_missing_attributes_in_two_modules(self):
        fake = build_import(drop=("vibe.acp.agent:VibeAcpAgent.prompt", "acp:RequestError"))
        self.assertEqual(probe(fake), ["acp:RequestError", "vibe.acp.agent:VibeAcpAgent.prompt"])

    def test_any_import_error_counts_and_never_escapes(self):
        fake = build_import(errors={"vibe.acp.agent": RuntimeError("boom")})
        self.assertEqual(probe(fake), [
            "vibe.acp.agent:VibeAcpAgent.ext_method",
            "vibe.acp.agent:VibeAcpAgent.prompt",
            "vibe.acp.agent:VibeAcpAgent.set_config_option",
            "vibe.acp.agent:VibeAcpAgent._get_session",
            "vibe.acp.agent:VibeAcpAgent._config_options",
        ])

    def test_attribute_lookup_error_counts_and_never_escapes(self):
        fake = build_import()
        fake.modules["vibe.core.types"] = RaisingAttributes()
        self.assertEqual(probe(fake), ["vibe.core.types:AvailableTool", "vibe.core.types:LLMMessage"])

    def test_unvalidated_version_refused_without_import(self):
        extras = ({}, {ALLOW: "0"}, {ALLOW: "true"}, {ALLOW: "yes"}, {ALLOW: " 1"}, {ALLOW: ""})
        for extra in extras:
            for argv in (["--hermes-native"], [], ["--setup"]):
                with self.subTest(extra=extra, argv=argv):
                    env = {**START_ENV, **extra}
                    fake = build_import()
                    run = refuse(argv, env, fake, installed="3.2.7")
                    self.assertIsInstance(run.error, SystemExit)
                    self.assertEqual(str(run.error), REFUSED_327)
                    self.assertEqual(fake.calls, [])
                    self.assertEqual(run.blocked, [])
                    self.assertEqual(run.env, env)
                    self.assertEqual(run.argv, ["vibe-acp", *argv])
                    self.assertEqual(run.stderr, "")
                    run.version.assert_called_once_with("mistral-vibe")

    def test_near_versions_refused(self):
        for installed in ("2.24.6", "2.24.50", "2.24.5.post1", "2.24", "2.24.5 ", "v2.24.5", "2.24.4"):
            with self.subTest(installed=installed):
                fake = build_import()
                run = refuse(["--hermes-native"], dict(START_ENV), fake, installed=installed)
                self.assertEqual(
                    str(run.error),
                    f"Mistral Vibe {installed} is not validated with this plugin (validated: 2.24.5). "
                    "Install 2.24.5, or set MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE=1 to try it.",
                )
                self.assertEqual(fake.calls, [])
                self.assertEqual(run.blocked, [])
                self.assertEqual(run.env, START_ENV)

    def test_unvalidated_allowed_when_complete(self):
        fake = build_import()
        run = launch(["--hermes-native"], {**START_ENV, ALLOW: "1"}, fake, installed="3.2.7")
        self.assertIsNone(run.error)
        self.assertEqual(run.stderr, WARNING_327 + "\n")
        self.assertEqual(sorted(set(fake.calls)), sorted(REQUIRED_MODULES))
        run.install.assert_called_once_with(run.agent_class)
        run.vibe_main.assert_called_once_with()
        self.assertEqual(run.env, {**SAFE_ENV, ALLOW: "1"})
        self.assertEqual(run.argv, ["vibe-acp"])

    def test_validated_version_probes_without_warning(self):
        for argv in (["--hermes-native"], []):
            with self.subTest(argv=argv):
                fake = build_import()
                run = launch(argv, dict(START_ENV), fake)
                self.assertIsNone(run.error)
                self.assertEqual(run.stderr, "")
                self.assertEqual(sorted(set(fake.calls)), sorted(REQUIRED_MODULES))
                run.vibe_main.assert_called_once_with()
                self.assertEqual(run.env, SAFE_ENV)

    def test_info_flags_skip_probe(self):
        for flag in INFO_FLAGS:
            with self.subTest(flag=flag):
                fake = build_import(errors={name: ImportError("gone") for name in REQUIRED_MODULES})
                run = launch([flag], dict(START_ENV), fake)
                self.assertIsNone(run.error)
                self.assertEqual(fake.calls, [])
                self.assertEqual(run.stderr, "")
                run.vibe_main.assert_called_once_with()
                self.assertEqual(run.argv, ["vibe-acp", flag])

    def test_validated_but_missing_symbol_refused(self):
        for argv in (["--hermes-native"], []):
            with self.subTest(argv=argv):
                fake = build_import(drop=("vibe.core.agent_loop._loop:AgentLoop._update_stats",))
                run = refuse(argv, dict(START_ENV), fake)
                self.assertEqual(
                    str(run.error),
                    "Mistral Vibe 2.24.5 lacks internals this plugin needs: "
                    "vibe.core.agent_loop._loop:AgentLoop._update_stats (validated: 2.24.5).",
                )
                self.assertEqual(run.blocked, [])
                self.assertEqual(run.env, START_ENV)
                self.assertEqual(run.argv, ["vibe-acp", *argv])
                self.assertEqual(run.stderr, "")

    def test_unvalidated_allowed_but_incomplete_refused(self):
        fake = build_import(errors={"vibe.core.types": ImportError("gone")})
        env = {**START_ENV, ALLOW: "1"}
        run = refuse(["--hermes-native"], env, fake, installed="3.2.7")
        self.assertEqual(
            str(run.error),
            "Mistral Vibe 3.2.7 lacks internals this plugin needs: "
            "vibe.core.types:AvailableTool, vibe.core.types:LLMMessage (validated: 2.24.5).",
        )
        self.assertEqual(run.stderr, "")
        self.assertEqual(run.blocked, [])
        self.assertEqual(run.env, env)

    def test_not_installed(self):
        fake = build_import()
        run = refuse(["--hermes-native"], dict(START_ENV), fake,
                     version_error=PackageNotFoundError("mistral-vibe"))
        self.assertTrue(str(run.error).startswith("Mistral Vibe is not installed for this Python"))
        self.assertEqual(
            str(run.error),
            f"Mistral Vibe is not installed for this Python ({sys.executable}). Validated: 2.24.5.",
        )
        self.assertEqual(fake.calls, [])
        self.assertEqual(run.blocked, [])
        self.assertEqual(run.env, START_ENV)
        self.assertEqual(run.stderr, "")


if __name__ == "__main__":
    unittest.main()
