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
    "acp.schema:TextContentBlock", "vibe.acp.entrypoint:main",
    "vibe.acp.agent:VibeAcpAgent.ext_method", "vibe.acp.agent:VibeAcpAgent.prompt",
    "vibe.acp.agent:VibeAcpAgent._get_session", "vibe.acp.exceptions:InvalidRequestError",
    "vibe.app_server._unified_harness_backend_adapter:UnifiedHarnessBackendAdapter.__init__",
    "vibe.app_server._unified_harness_backend_adapter:UnifiedHarnessBackendAdapter._start_mcp_discovery",
    "mistralai_vibe_local_harness.vibe:ProviderAuthRequired",
    "mistralai_vibe_local_harness.vibe.adapters.mistral:execute_mistral_completion",
    "mistralai_vibe_local_harness.vibe.adapters.mistral:ProviderStreamError",
    "mistralai_vibe_local_harness.protocol:RustMessage",
    "mistralai_vibe_local_harness.protocol:RustToolDefinition",
    "mistralai_vibe_local_harness.protocol:RustTextContentBlock",
    "mistralai_vibe_local_harness.protocol:RustImageContentBlock",
    "mistralai_vibe_local_harness.protocol:RustReasoningPart",
    "mistralai_vibe_local_harness.protocol:RustReasoningTextContent",
    "mistralai_vibe_local_harness.protocol:RustCompletionResultToolCallPart",
    "mistralai.client.errors:MistralError",
    "httpx2:TransportError",
    "mistralai.client:Mistral",
    "mistralai.client.utils.retries:BackoffStrategy",
    "mistralai.client.utils.retries:RetryConfig",
    "vibe.utils.http:VibeAsyncHTTPClient",
    "vibe.utils.http:build_ssl_context",
    "vibe.utils.http:get_user_agent",
    "vibe.app_server.web_tools._web_search:WEB_SEARCH_INSTRUCTIONS",
    "vibe.app_server.web_tools._web_search:WebSearchError",
    "vibe.app_server.web_tools._web_search:parse_web_search_response",
    "vibe.app_server._billing:SubscriptionResult",
    "vibe.app_server._billing:BudgetResult",
    "mistralai.client.chat:Chat.complete_async",
    "mistralai.client.chat:Chat.stream_async",
    "vibe.core.config._model_aliases:build_alias_index",
    "vibe.app_server.web_tools._web_fetch:WebFetchArgs",
    "vibe.app_server.web_tools._web_fetch:WebFetchError",
    "vibe.app_server.web_tools._web_fetch:resolved_web_fetch_config",
    "vibe.app_server.web_tools._web_fetch:run_web_fetch",
    "mistralai.extra.realtime:UnknownRealtimeEvent",
)
REQUIRED_MODULES = (
    "acp", "acp.schema", "vibe.acp.entrypoint", "vibe.acp.agent", "vibe.acp.exceptions",
    "vibe.app_server._unified_harness_backend_adapter", "mistralai_vibe_local_harness.vibe",
    "mistralai_vibe_local_harness.vibe.adapters.mistral", "mistralai_vibe_local_harness.protocol",
    "mistralai.client.errors", "httpx2", "mistralai.client", "mistralai.client.utils.retries",
    "vibe.utils.http", "vibe.app_server.web_tools._web_search", "vibe.app_server._billing",
    "mistralai.client.chat", "vibe.core.config._model_aliases",
    "vibe.app_server.web_tools._web_fetch", "mistralai.extra.realtime",
)
# The modules main() itself imports (no other Vibe module): mocked by launch().
MODULE_NAMES = ("vibe", "vibe.acp", "vibe.acp.entrypoint", "vibe.acp.agent")
START_ENV = {
    "MISTRAL_API_KEY": KEY, "DEBUG_MODE": "1", "VIBE_ENABLE_TELEMETRY": "true",
    "VIBE_ENABLE_CONNECTORS": "true", "VIBE_DEFAULT_AGENT": "auto-approve", "VIBE_DISABLED_TOOLS": "[]",
}
SAFE_ENV = {
    "VIBE_ENABLE_TELEMETRY": "false", "VIBE_ENABLE_CONNECTORS": "false",
    "VIBE_DEFAULT_AGENT": "ask", "VIBE_DISABLED_TOOLS": '["*"]',
    "VIBE_TOKEN_STORE": "file", "VIBE_TEST_DISABLE_KEYRING": "1",
}
REFUSED_2245 = (
    "Mistral Vibe 2.24.5 is not validated with this plugin (validated: 3.2.8, 3.2.9). "
    "Install 3.2.8, or set MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE=1 to try it."
)
WARNING_2245 = (
    "Warning: Mistral Vibe 2.24.5 is not validated with this plugin (validated: 3.2.8, 3.2.9); "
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


def refuse(argv, env, fake, installed="3.2.8", version_error=None):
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


def launch(argv, env, fake, installed="3.2.8"):
    """Run main() with every Vibe module mocked (as test_native_flag.run_main does); the launch should go on."""
    modules = {}
    for name in MODULE_NAMES:
        module = Mock()
        if any(other.startswith(name + ".") for other in MODULE_NAMES):
            module.__path__ = []
        modules[name] = module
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
        self.assertEqual(vibe_session_model.SUPPORTED_VERSION, "3.2.8")
        self.assertEqual(vibe_session_model.VALIDATED_VERSIONS, ("3.2.8", "3.2.9"))
        self.assertIsInstance(vibe_session_model.VALIDATED_VERSIONS, tuple)
        self.assertEqual(vibe_session_model.REQUIRED_SYMBOLS, REQUIRED)
        self.assertIsInstance(vibe_session_model.REQUIRED_SYMBOLS, tuple)
        self.assertEqual(len(REQUIRED), 42)
        self.assertIs(vibe_session_model.import_module, importlib.import_module)

    def test_all_present(self):
        fake = build_import()
        self.assertEqual(probe(fake), [])
        self.assertEqual(sorted(set(fake.calls)), sorted(REQUIRED_MODULES))
        self.assertEqual(len(REQUIRED_MODULES), 20)

    def test_missing_module_lists_its_entries(self):
        fake = build_import(errors={"acp.schema": ImportError("gone")})
        self.assertEqual(probe(fake), [
            "acp.schema:AgentMessageChunk", "acp.schema:AgentThoughtChunk", "acp.schema:TextContentBlock",
        ])

    def test_missing_modules_keep_required_order(self):
        fake = build_import(errors={
            "httpx2": ImportError("gone"),
            "acp": ImportError("gone"),
            "acp.schema": ImportError("gone"),
        })
        self.assertEqual(probe(fake), [
            "acp:RequestError",
            "acp.schema:AgentMessageChunk",
            "acp.schema:AgentThoughtChunk",
            "acp.schema:TextContentBlock",
            "httpx2:TransportError",
        ])

    def test_missing_attribute(self):
        fake = build_import(drop=(
            "vibe.app_server._unified_harness_backend_adapter:UnifiedHarnessBackendAdapter._start_mcp_discovery",))
        self.assertEqual(probe(fake), [
            "vibe.app_server._unified_harness_backend_adapter:UnifiedHarnessBackendAdapter._start_mcp_discovery"])

    def test_missing_class_lists_its_methods(self):
        fake = build_import()
        fake.modules["vibe.acp.agent"] = NS()
        self.assertEqual(probe(fake), [
            "vibe.acp.agent:VibeAcpAgent.ext_method",
            "vibe.acp.agent:VibeAcpAgent.prompt",
            "vibe.acp.agent:VibeAcpAgent._get_session",
        ])

    def test_missing_attributes_in_two_modules(self):
        fake = build_import(drop=("vibe.acp.agent:VibeAcpAgent.prompt", "acp:RequestError"))
        self.assertEqual(probe(fake), ["acp:RequestError", "vibe.acp.agent:VibeAcpAgent.prompt"])

    def test_any_import_error_counts_and_never_escapes(self):
        fake = build_import(errors={"vibe.acp.agent": RuntimeError("boom")})
        self.assertEqual(probe(fake), [
            "vibe.acp.agent:VibeAcpAgent.ext_method",
            "vibe.acp.agent:VibeAcpAgent.prompt",
            "vibe.acp.agent:VibeAcpAgent._get_session",
        ])

    def test_attribute_lookup_error_counts_and_never_escapes(self):
        fake = build_import()
        fake.modules["acp.schema"] = RaisingAttributes()
        self.assertEqual(probe(fake), [
            "acp.schema:AgentMessageChunk", "acp.schema:AgentThoughtChunk", "acp.schema:TextContentBlock",
        ])

    def test_unvalidated_version_refused_without_import(self):
        extras = ({}, {ALLOW: "0"}, {ALLOW: "true"}, {ALLOW: "yes"}, {ALLOW: " 1"}, {ALLOW: ""})
        for extra in extras:
            for argv in (["--hermes-native"], [], ["--setup"]):
                with self.subTest(extra=extra, argv=argv):
                    env = {**START_ENV, **extra}
                    fake = build_import()
                    run = refuse(argv, env, fake, installed="2.24.5")
                    self.assertIsInstance(run.error, SystemExit)
                    self.assertEqual(str(run.error), REFUSED_2245)
                    self.assertEqual(fake.calls, [])
                    self.assertEqual(run.blocked, [])
                    self.assertEqual(run.env, env)
                    self.assertEqual(run.argv, ["vibe-acp", *argv])
                    self.assertEqual(run.stderr, "")
                    run.version.assert_called_once_with("mistral-vibe")

    def test_near_versions_refused(self):
        for installed in ("3.2.6", "3.2.80", "3.2.8.post1", "3.2", "3.2.8 ", "v3.2.8", "3.2.7"):
            with self.subTest(installed=installed):
                fake = build_import()
                run = refuse(["--hermes-native"], dict(START_ENV), fake, installed=installed)
                self.assertEqual(
                    str(run.error),
                    f"Mistral Vibe {installed} is not validated with this plugin (validated: 3.2.8, 3.2.9). "
                    "Install 3.2.8, or set MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE=1 to try it.",
                )
                self.assertEqual(fake.calls, [])
                self.assertEqual(run.blocked, [])
                self.assertEqual(run.env, START_ENV)

    def test_unvalidated_allowed_when_complete(self):
        fake = build_import()
        run = launch(["--hermes-native"], {**START_ENV, ALLOW: "1"}, fake, installed="2.24.5")
        self.assertIsNone(run.error)
        self.assertEqual(run.stderr, WARNING_2245 + "\n")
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

    def test_vibe_329_validated_without_allow_env(self):
        for argv in (["--hermes-native"], []):
            with self.subTest(argv=argv):
                fake = build_import()
                run = launch(argv, dict(START_ENV), fake, installed="3.2.9")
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
                fake = build_import(drop=(
                    "vibe.app_server._unified_harness_backend_adapter:UnifiedHarnessBackendAdapter._start_mcp_discovery",))
                run = refuse(argv, dict(START_ENV), fake)
                self.assertEqual(
                    str(run.error),
                    "Mistral Vibe 3.2.8 lacks internals this plugin needs: "
                    "vibe.app_server._unified_harness_backend_adapter:UnifiedHarnessBackendAdapter._start_mcp_discovery "
                    "(validated: 3.2.8, 3.2.9).",
                )
                self.assertEqual(run.blocked, [])
                self.assertEqual(run.env, START_ENV)
                self.assertEqual(run.argv, ["vibe-acp", *argv])
                self.assertEqual(run.stderr, "")

    def test_unvalidated_allowed_but_incomplete_refused(self):
        fake = build_import(errors={"acp.schema": ImportError("gone")})
        env = {**START_ENV, ALLOW: "1"}
        run = refuse(["--hermes-native"], env, fake, installed="2.24.5")
        self.assertEqual(
            str(run.error),
            "Mistral Vibe 2.24.5 lacks internals this plugin needs: "
            "acp.schema:AgentMessageChunk, acp.schema:AgentThoughtChunk, acp.schema:TextContentBlock "
            "(validated: 3.2.8, 3.2.9).",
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
            f"Mistral Vibe is not installed for this Python ({sys.executable}). Validated: 3.2.8, 3.2.9.",
        )
        self.assertEqual(fake.calls, [])
        self.assertEqual(run.blocked, [])
        self.assertEqual(run.env, START_ENV)
        self.assertEqual(run.stderr, "")


if __name__ == "__main__":
    unittest.main()
