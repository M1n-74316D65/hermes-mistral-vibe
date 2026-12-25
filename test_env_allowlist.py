"""r7: the launcher keeps only an allowlist of the environment (brief criteria 1 to 4 and 10, tests V1 to V5)."""
from contextlib import contextmanager
from contextlib import redirect_stderr
from importlib.metadata import PackageNotFoundError
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import vibe_session_model

ROOT = Path(__file__).resolve().parent
LAUNCHER = ROOT / "vibe-acp-local"
KEY = "KEYMARK-not-a-real-provider-key"
ALLOW = "MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE"
INFO_FLAGS = ("--setup", "--help", "-h", "--version", "-v")
ALLOWLIST = (
    "HOME", "PATH", "USER", "LOGNAME", "LANG", "TMPDIR", "TZ", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR", "VIBE_HOME",
    "VIBE_TEST_DISABLE_KEYRING", "VIBE_CLI_OIDC_FLOW", "MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE",
)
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
# The allowlisted variables of the start environment, with values the launch must keep unchanged.
KEPT = {name: f"start value of {name}" for name in ALLOWLIST}
KEPT.update({
    "HOME": "/Users/someone", "PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8", ALLOW: "0", "TZ": "",
    "VIBE_CLI_OIDC_FLOW": "device",
    "no_proxy": " localhost, 127.0.0.1 ", "HTTPS_PROXY": "http://user:p=ss@proxy.test:3128",
    "SSL_CERT_DIR": "/certs/caf\u00e9", "TMPDIR": "/tmp/line1\nline2",
    "LC_ALL": "C", "LC_CTYPE": "UTF-8", "LC_MESSAGES": "caf\udce9", "LC_": "bare prefix",
})
# Variables Hermes passes today that must not reach Vibe (brief, V1).
DROPPED = {
    "OPENAI_API_KEY": "KEYMARK-openai", "ANTHROPIC_API_KEY": "KEYMARK-anthropic",
    "AWS_SECRET_ACCESS_KEY": "KEYMARK-aws", "MISTRAL_HERMES_API_KEY": "KEYMARK-hermes-mistral",
    "HERMES_HOME": "/hermes-home", "PYTHONPATH": "/python-path", "UV_TOOL_DIR": "/uv-tools",
    "XDG_DATA_HOME": "/xdg-data", "VIBE_ACTIVE_MODEL": "devstral-small", "SHELL": "/bin/zsh",
}
# Names close to an allowlisted name or to the prefix: compared exactly, so all of them are dropped.
NEAR_MISSES = (
    "home", "Home", "HOME_", "XHOME", "HOME ", " HOME", "PATHS", "vibe_home", "VIBE_HOME_EXTRA", "lc_all",
    "Lc_ALL", "LC", "LCALL", "XLC_ALL", "_LC_ALL", "LC-ALL", " LC_ALL", "Http_Proxy", "HTTP_PROXY_", "SSL_CERT",
    "TMP", "VIBE_TEST_DISABLE_KEYRING_", "MISTRAL_ACP_ALLOW_UNVALIDATED", "vibe_active_model", "VIBE_DEBUG",
)
START = {**START_ENV, **DROPPED, **KEPT}
EXPECTED = {**KEPT, **SAFE_ENV}
OLD_MESSAGE = "Install Vibe with: uv tool install mistral-vibe==2.24.5\n"
FAKE_PYTHON = "#!/bin/sh\nprintf '%s\\n' \"$@\"\n"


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


def launch(argv, env, fake, installed="3.2.8", plain=False):
    """Run main() with every Vibe module mocked; record os.environ when Vibe's entry point is called.

    plain=True replaces os.environ by a plain dict holding `env`, so it can hold a name putenv refuses ("").
    """
    modules = {}
    for name in MODULE_NAMES:
        module = Mock()
        if any(other.startswith(name + ".") for other in MODULE_NAMES):
            module.__path__ = []
        modules[name] = module
    agent_class = modules["vibe.acp.agent"].VibeAcpAgent
    install = Mock()
    run_path = Mock(return_value={"install": install})
    seen = []
    modules["vibe.acp.entrypoint"].main.side_effect = lambda: seen.append(dict(os.environ))
    environ = patch.object(os, "environ", dict(env)) if plain else patch.dict(os.environ, env, clear=True)
    stderr = io.StringIO()
    error = None
    with patch.dict(sys.modules, modules), \
            environ, \
            patch.object(vibe_session_model, "version", return_value=installed), \
            patch.object(vibe_session_model, "import_module", fake), \
            patch("runpy.run_path", run_path), \
            patch.object(sys, "argv", ["vibe-acp", *argv]), \
            redirect_stderr(stderr):
        try:
            vibe_session_model.main()
        except SystemExit as exc:
            error = exc
        return NS(error=error, env=dict(os.environ), seen=seen, argv=list(sys.argv), stderr=stderr.getvalue(),
                  install=install, agent_class=agent_class, vibe_main=modules["vibe.acp.entrypoint"].main)


def write_script(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


class EnvAllowlistTest(unittest.TestCase):
    def assert_no_marker(self, env):
        for name, value in env.items():
            with self.subTest(name=name):
                self.assertNotIn("KEYMARK", value)

    def test_constants(self):
        self.assertEqual(vibe_session_model.ENV_ALLOWLIST, frozenset(ALLOWLIST))
        self.assertIsInstance(vibe_session_model.ENV_ALLOWLIST, frozenset)
        self.assertEqual(len(vibe_session_model.ENV_ALLOWLIST), 21)
        self.assertEqual(len(set(ALLOWLIST)), 21)
        self.assertEqual(vibe_session_model.ENV_ALLOWED_PREFIXES, ("LC_",))
        self.assertIsInstance(vibe_session_model.ENV_ALLOWED_PREFIXES, tuple)

    def test_launch_keeps_only_the_allowlist(self):
        for argv in ([], ["--hermes-native"]):
            with self.subTest(argv=argv):
                run = launch(argv, START, build_import())
                self.assertIsNone(run.error)
                self.assertEqual(run.seen, [EXPECTED])
                self.assertEqual(run.env, EXPECTED)
                self.assert_no_marker(run.env)
                self.assertEqual(run.argv, ["vibe-acp"])
                self.assertEqual(run.stderr, "")
                run.vibe_main.assert_called_once_with()
                if argv == ["--hermes-native"]:
                    run.install.assert_called_once_with(run.agent_class)
                else:
                    run.install.assert_not_called()

    def test_info_flags_are_filtered_too(self):
        for flag in INFO_FLAGS:
            for argv in ([flag], ["--hermes-native", flag]):
                with self.subTest(flag=flag, argv=argv):
                    fake = build_import(errors={name: ImportError("gone") for name in REQUIRED_MODULES})
                    run = launch(argv, START, fake)
                    self.assertIsNone(run.error)
                    self.assertEqual(run.seen, [EXPECTED])
                    self.assertEqual(run.env, EXPECTED)
                    self.assertEqual(fake.calls, [])
                    self.assertEqual(run.argv, ["vibe-acp", flag])
                    self.assertEqual(run.stderr, "")
                    run.vibe_main.assert_called_once_with()

    def test_refusals_leave_the_environment(self):
        for argv in ([], ["--hermes-native"], ["--help"]):
            with self.subTest(case="not installed", argv=argv):
                run = refuse(argv, START, build_import(), version_error=PackageNotFoundError("mistral-vibe"))
                self.assertIsInstance(run.error, SystemExit)
                self.assertEqual(
                    str(run.error),
                    f"Mistral Vibe is not installed for this Python ({sys.executable}). Validated: 3.2.8, 3.2.9.",
                )
                self.assertEqual(run.env, START)
                self.assertEqual(run.stderr, "")
        for argv in ([], ["--hermes-native"], ["--help"]):
            with self.subTest(case="unvalidated", argv=argv):
                run = refuse(argv, START, build_import(), installed="2.24.5")
                self.assertIsInstance(run.error, SystemExit)
                self.assertEqual(str(run.error), REFUSED_2245)
                self.assertEqual(run.env, START)
                self.assertEqual(run.stderr, "")
        for argv in ([], ["--hermes-native"]):
            with self.subTest(case="lacking internals", argv=argv):
                run = refuse(argv, START, build_import(drop=("mistralai_vibe_local_harness.protocol:RustMessage",)))
                self.assertIsInstance(run.error, SystemExit)
                self.assertEqual(
                    str(run.error),
                    "Mistral Vibe 3.2.8 lacks internals this plugin needs: "
                    "mistralai_vibe_local_harness.protocol:RustMessage (validated: 3.2.8, 3.2.9).",
                )
                self.assertEqual(run.env, START)
                self.assertEqual(run.stderr, "")
        with self.subTest(case="unvalidated but allowed, lacking internals"):
            env = {**START, ALLOW: "1"}
            run = refuse(["--hermes-native"], env,
                         build_import(drop=("mistralai_vibe_local_harness.protocol:RustMessage",)),
                         installed="2.24.5")
            self.assertIsInstance(run.error, SystemExit)
            self.assertEqual(
                str(run.error),
                "Mistral Vibe 2.24.5 lacks internals this plugin needs: "
                "mistralai_vibe_local_harness.protocol:RustMessage (validated: 3.2.8, 3.2.9).",
            )
            self.assertEqual(run.env, env)
            self.assertEqual(run.stderr, "")

    def test_every_path_to_vibe_is_filtered(self):
        argvs = [[], ["--hermes-native"]] + [[flag] for flag in INFO_FLAGS] + [["--hermes-native", "--help"]]
        for installed in ("3.2.8", "2.24.5"):
            start = {**START, ALLOW: "1"} if installed == "2.24.5" else START
            expected = {**EXPECTED, ALLOW: "1"} if installed == "2.24.5" else EXPECTED
            for argv in argvs:
                with self.subTest(installed=installed, argv=argv):
                    run = launch(argv, start, build_import(), installed=installed)
                    self.assertIsNone(run.error)
                    self.assertEqual(run.seen, [expected])
                    self.assertEqual(run.env, expected)
                    run.vibe_main.assert_called_once_with()
                    self.assertEqual(run.stderr, WARNING_2245 + "\n" if installed == "2.24.5" else "")

    def test_names_compared_exactly(self):
        start = {**START, **{name: f"KEYMARK-near-{index}" for index, name in enumerate(NEAR_MISSES)}}
        with self.subTest(case="near misses"):
            run = launch([], start, build_import())
            self.assertEqual(run.seen, [EXPECTED])
            self.assertEqual(run.env, EXPECTED)
            self.assert_no_marker(run.env)
        with self.subTest(case="empty name"):
            odd = {"": "KEYMARK-empty-name", "HOME=": "KEYMARK-eq-1", "=HOME": "KEYMARK-eq-2",
                   "PATH=/usr/bin": "KEYMARK-eq-3", "=": "KEYMARK-eq-4"}
            run = launch([], {**start, **odd}, build_import(), plain=True)
            self.assertEqual(run.seen, [EXPECTED])
            self.assertEqual(run.env, EXPECTED)
            self.assertNotIn("", run.env)
            self.assert_no_marker(run.env)

    def test_overrides_still_win_over_a_wider_list(self):
        wider = vibe_session_model.ENV_ALLOWLIST | {
            "MISTRAL_API_KEY", "DEBUG_MODE", "VIBE_ENABLE_TELEMETRY", "VIBE_ENABLE_CONNECTORS",
            "VIBE_DEFAULT_AGENT", "VIBE_DISABLED_TOOLS", "VIBE_TOKEN_STORE", "VIBE_TEST_DISABLE_KEYRING",
        }
        with patch.object(vibe_session_model, "ENV_ALLOWLIST", wider):
            for argv in ([], ["--hermes-native"]):
                with self.subTest(argv=argv):
                    run = launch(argv, START, build_import())
                    self.assertIsNone(run.error)
                    self.assertEqual(run.seen, [EXPECTED])
                    self.assertEqual(run.env, EXPECTED)

    def test_readme_first_security_bullet(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("The process does not inherit a Hermes `MISTRAL_API_KEY`.", text)
        lines = text.splitlines()
        start = lines.index("## Security, privacy and compatibility")
        end = len(lines)
        for index in range(start + 1, len(lines)):
            if lines[index].startswith("## "):
                end = index
                break
        bullets = [line for line in lines[start:end] if line.startswith("- ")]
        self.assertEqual(len(bullets), 4)
        first = bullets[0]
        self.assertTrue(first.startswith("- Each request is sent over stdio to an installed Vibe subprocess."))
        needles = [f"`{name}`" for name in ALLOWLIST] + [
            "`LC_`", "`VIBE_*`", "proxy", "certificate", "`config.toml`", "`$VIBE_HOME/.env`",
        ]
        for needle in needles:
            with self.subTest(needle=needle):
                self.assertIn(needle, first)

    def test_mistral_acp_mode_stripped_and_oidc_flow_validated(self):
        self.assertNotIn("MISTRAL_ACP_MODE", vibe_session_model.ENV_ALLOWLIST)
        run = launch(["--hermes-native"], {**START, "MISTRAL_ACP_MODE": "native"}, build_import())
        self.assertIsNone(run.error)
        self.assertNotIn("MISTRAL_ACP_MODE", run.env)
        self.assertNotIn("MISTRAL_ACP_MODE", run.seen[0])
        self.assertEqual(run.stderr, "")

        for flow in ("auto", "browser", "device"):
            with self.subTest(valid_flow=flow):
                run = launch(["--hermes-native"], {**START, "VIBE_CLI_OIDC_FLOW": flow}, build_import())
                self.assertIsNone(run.error)
                self.assertEqual(run.seen[0]["VIBE_CLI_OIDC_FLOW"], flow)
                self.assertEqual(run.stderr, "")

        with self.subTest(invalid_flow="bogus-flow"):
            run = launch(["--hermes-native"], {**START, "VIBE_CLI_OIDC_FLOW": "bogus-flow"}, build_import())
            self.assertIsNone(run.error)
            self.assertNotIn("VIBE_CLI_OIDC_FLOW", run.seen[0])
            self.assertNotIn("VIBE_CLI_OIDC_FLOW", run.env)
            self.assertEqual(
                run.stderr,
                "Warning: ignoring invalid VIBE_CLI_OIDC_FLOW; expected auto, browser, or device.\n",
            )
            self.assertNotIn("bogus-flow", run.stderr)


class LauncherSignInTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.tool = self.tmp / "tools"
        self.tool.mkdir()

    def run_launcher(self, args, env):
        return subprocess.run(
            [str(LAUNCHER), *args],
            env=env,
            cwd=self.tmp,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_launcher_sign_in_exec_line(self):
        write_script(self.tool / "mistral-vibe" / "bin" / "python", FAKE_PYTHON)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.home), "MISTRAL_ACP_VIBE_TOOL_DIR": str(self.tool)}
        check = (f"check uv-tool-dir: {self.tool} (MISTRAL_ACP_VIBE_TOOL_DIR)\n"
                 f"check vibe-home: {self.home}/.local/share/hermes-mistral-acp/vibe-home (plugin default)\n")
        cases = [
            (["--sign-in"], check + f"-I\n{ROOT}/doctor.py\n--sign-in\n"),
            (["--sign-in", "--extra"], check + f"-I\n{ROOT}/doctor.py\n--sign-in\n"),
            (["--sign-in", "--doctor", "x"], check + f"-I\n{ROOT}/doctor.py\n--sign-in\n"),
            (["--doctor", "--sign-in"], check + f"-I\n{ROOT}/doctor.py\n"),
            (["--hermes-native", "--sign-in"], f"-I\n{ROOT}/vibe_session_model.py\n--hermes-native\n--sign-in\n"),
            ([], f"-I\n{ROOT}/vibe_session_model.py\n"),
        ]
        near = (["--sign-in=1"], ["--SIGN-IN"], ["-sign-in"], ["--sign-inx"], ["--sign-in "], [" --sign-in"])
        for args in near:
            cases.append((args, f"-I\n{ROOT}/vibe_session_model.py\n{args[0]}\n"))
        for args, expected in cases:
            with self.subTest(args=args):
                result = self.run_launcher(args, env)
                self.assertEqual(result.returncode, 0)
                self.assertEqual(result.stderr, "")
                self.assertEqual(result.stdout, expected)

    def test_launcher_sign_in_without_vibe_python(self):
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.home), "MISTRAL_ACP_VIBE_TOOL_DIR": str(self.tool)}
        check = (f"check uv-tool-dir: {self.tool} (MISTRAL_ACP_VIBE_TOOL_DIR)\n"
                 f"check vibe-home: {self.home}/.local/share/hermes-mistral-acp/vibe-home (plugin default)\n")
        for args in (["--sign-in"], ["--sign-in", "--extra"]):
            with self.subTest(args=args):
                result = self.run_launcher(args, env)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(
                    result.stdout,
                    check + f"FAIL vibe-python: not found at {self.tool}/mistral-vibe/bin/python\n",
                )
                self.assertEqual(result.stderr, "")
        for args in (["--sign-inx"], ["--SIGN-IN"], ["--hermes-native", "--sign-in"]):
            with self.subTest(args=args):
                result = self.run_launcher(args, env)
                self.assertEqual(result.returncode, 78)
                self.assertEqual(result.stdout, "")
                self.assertEqual(result.stderr,
                                 f"Vibe not found at {self.tool}/mistral-vibe/bin/python (MISTRAL_ACP_VIBE_TOOL_DIR)\n")


if __name__ == "__main__":
    unittest.main()
