"""r11: the launcher on Vibe 3.2.7 and the doctor's device code (brief N2, N3, N11; tests L1 to L5 and L1b).

Vibe is never imported for real, under either interpreter: run_main() puts a fake of every module main()
and probe_symbols() can touch into sys.modules, the way test_native_flag.py mocks the launcher. The doctor
tests copy doctor.py beside the fake agent of test_doctor_sign_in.py and run it through FRONT, as that
file does.
"""
import ast
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import vibe_session_model

ROOT = Path(__file__).resolve().parent
KEY = "KEYMARK-not-a-real-provider-key"

# --- the launcher (L1, L1b, L2, L3) ---

# The modules main() itself imports (no other Vibe module): faked by run_main().
MODULE_NAMES = ("vibe", "vibe.acp", "vibe.acp.entrypoint", "vibe.acp.agent")
# N2's tuple, literally: REQUIRED_SYMBOLS must equal it, in this order.
REQUIRED = (
    "acp:RequestError",
    "acp.schema:AgentMessageChunk",
    "acp.schema:AgentThoughtChunk",
    "acp.schema:TextContentBlock",
    "vibe.acp.entrypoint:main",
    "vibe.acp.agent:VibeAcpAgent.ext_method",
    "vibe.acp.agent:VibeAcpAgent.prompt",
    "vibe.acp.agent:VibeAcpAgent._get_session",
    "vibe.acp.exceptions:InvalidRequestError",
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
# The 20 allowlist names of e52a1b5 plus VIBE_CLI_OIDC_FLOW (N3), literally.
ALLOWLIST = (
    "HOME", "PATH", "USER", "LOGNAME", "LANG", "TMPDIR", "TZ", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR", "VIBE_HOME",
    "VIBE_TEST_DISABLE_KEYRING", "VIBE_CLI_OIDC_FLOW", "MISTRAL_ACP_ALLOW_UNVALIDATED_VIBE",
)
# The six child-only overrides, as SAFE_ENV in test_native_flag.py (N3).
SAFE_ENV = {
    "VIBE_ENABLE_TELEMETRY": "false", "VIBE_ENABLE_CONNECTORS": "false",
    "VIBE_DEFAULT_AGENT": "ask", "VIBE_DISABLED_TOOLS": '["*"]',
    "VIBE_TOKEN_STORE": "file", "VIBE_TEST_DISABLE_KEYRING": "1",
}
BASE_ENV = {"HOME": "/Users/test", "PATH": "/usr/bin:/bin", "VIBE_HOME": "/vibe-home"}
# L1's parent: the two keyring variables set to values the overrides must beat, plus HOME, PATH, VIBE_HOME.
PARENT_ENV = {**BASE_ENV, "VIBE_TOKEN_STORE": "keyring", "VIBE_TEST_DISABLE_KEYRING": "0"}
FLOW_VALUES = ("device", "browser", "auto", "KEYMARK-flow")
# The seven variables that must not reach Vibe with the flow variable (F15, N3).
DROPPED_VALUES = {
    "SSH_CONNECTION": "KEYMARK-ssh-connection",
    "SSH_CLIENT": "KEYMARK-ssh-client",
    "SSH_TTY": "KEYMARK-ssh-tty",
    "VIBE_CLI_OIDC_ISSUER": "KEYMARK-oidc-issuer",
    "VIBE_CLI_OIDC_CLIENT_ID": "KEYMARK-oidc-client-id",
    "VIBE_CLI_OIDC_REDIRECT_URI": "KEYMARK-oidc-redirect-uri",
    "DISPLAY": "KEYMARK-display",
}


def _fake_module_names():
    """Every module main() or probe_symbols() can import: MODULE_NAMES, the REQUIRED modules, their parents."""
    names = set()
    for name in MODULE_NAMES + tuple(entry.partition(":")[0] for entry in REQUIRED):
        parts = name.split(".")
        for end in range(1, len(parts) + 1):
            names.add(".".join(parts[:end]))
    return tuple(sorted(names))


FAKE_MODULE_NAMES = _fake_module_names()


def run_main(argv, env, installed="3.2.8"):
    """Run vibe_session_model.main() with every Vibe module faked in sys.modules; return what main() left."""
    modules = {}
    for name in FAKE_MODULE_NAMES:
        module = Mock()
        module.__path__ = []  # a package with no children: an unexpected import fails cleanly
        modules[name] = module
    agent_class = modules["vibe.acp.agent"].VibeAcpAgent
    original_setter = agent_class.set_config_option
    install = Mock()
    run_path = Mock(return_value={"install": install})
    error = None
    with patch.dict(sys.modules, modules), \
            patch.dict(os.environ, env, clear=True), \
            patch.object(vibe_session_model, "version", return_value=installed), \
            patch("runpy.run_path", run_path), \
            patch.object(sys, "argv", ["vibe-acp", *argv]):
        try:
            vibe_session_model.main()
        except SystemExit as exc:
            error = exc
        return NS(error=error, env=dict(os.environ), argv=list(sys.argv), install=install, run_path=run_path,
                  agent_class=agent_class, original_setter=original_setter,
                  installed_setter=agent_class.set_config_option,
                  vibe_main=modules["vibe.acp.entrypoint"].main)


# --- the doctor's --sign-in against a fake child (L4, L5): helpers copied from test_doctor_sign_in.py ---

DELEGATED = "browser-auth-delegated"
URL = "https://auth.example.test/vibe/sign-in/attempt-7?challenge=abc&x=%41"
EXPIRES = "2026-12-19T14:15:47.556727Z"
ATTEMPT = "att-91c2e5"
INIT_OK = {"result": {"protocolVersion": 1, "authMethods": [{"id": "browser-auth"}, {"id": DELEGATED}]}}
START_OK = {"result": {"_meta": {DELEGATED: {"attemptId": ATTEMPT, "expiresAt": EXPIRES, "signInUrl": URL}}}}
COMPLETED = {"result": {"_meta": {DELEGATED: {"attemptId": ATTEMPT, "persistResult": KEY, "status": "completed"}}}}
STATUS_OK = {"result": {"authenticated": True, "authState": "vibe_home_env_file", "signOutAvailable": True,
                        "customDomain": None}}
SIGNED_IN = "OK   sign-in: authenticated (vibe_home_env_file)"
FLOW = {"initialize": INIT_OK, "start": START_OK, "complete": COMPLETED, "status": STATUS_OK}
FAKE_AGENT = r'''import atexit
import json
import logging
import os
import signal
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
MARK = "KEYMARK-not-a-real-provider-key"
SUPPORTED_VERSION = "2.24.5"
VALIDATED_VERSIONS = (SUPPORTED_VERSION,)
REQUIRED_SYMBOLS = ("fake.one:A", "fake.two:B.c", "fake.three:D")
WRONG = {"_meta": {"browser-auth-delegated": {"attemptId": "wrong", "expiresAt": "2000-01-01T00:00:00Z",
                                              "signInUrl": "https://wrong.example.test/"}}}


def shout(where):
    if not PLAN.get("noisy_module"):
        return
    print(f"{MARK} print stdout {where}")
    print(f"{MARK} print stderr {where}", file=sys.stderr)
    sys.stdout.flush()
    sys.stderr.flush()
    os.write(1, f"{MARK} fd 1 {where}\n".encode())
    os.write(2, f"{MARK} fd 2 {where}\n".encode())
    warnings.warn(f"{MARK} warning {where}")
    logging.getLogger("fake.vibe").error("%s logging %s", MARK, where)


def probe_symbols():
    shout("probe")
    return ["fake.two:B.c"] if PLAN.get("missing") else []


def save(record):
    temp = HERE / "record.json.tmp"
    temp.write_text(json.dumps(record), encoding="utf-8")
    os.replace(temp, HERE / "record.json")


def send(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def noise(request_id):
    sys.stdout.write(f"Vibe banner, not JSON {MARK}\n")
    sys.stdout.write("[1, 2]\n")
    send({"jsonrpc": "2.0", "method": "session/update", "params": {"text": MARK}})
    send({"jsonrpc": "2.0", "id": 99, "result": WRONG})
    send({"jsonrpc": "2.0", "id": str(request_id), "result": WRONG})
    send({"jsonrpc": "2.0", "id": float(request_id), "result": WRONG})
    send({"jsonrpc": "2.0", "id": request_id})


def report_ready():
    target = PLAN.get("wait_for")
    if not target:
        return True
    end = time.monotonic() + 20
    while time.monotonic() < end:
        path = Path(target["path"])
        if path.exists() and target["text"] in path.read_text(encoding="utf-8", errors="replace"):
            return True
        time.sleep(0.05)
    return False


def record_sigterm(signum, frame):
    (HERE / "terminated").write_text("SIGTERM\n", encoding="utf-8")
    os._exit(0)


def key_of(message):
    method = message.get("method")
    if method == "authenticate":
        return ((message.get("params") or {}).get("_meta") or {}).get("action")
    return {"initialize": "initialize", "_auth/status": "status"}.get(method)


def linger(parent):
    """Stay alive once stdin is closed, so that only the doctor's _end() ends this process at once.

    Once orphaned (the doctor gone without ending it), exit 5 seconds later; never stay longer than 120 seconds.
    """
    end = time.monotonic() + 120
    orphaned = None
    while time.monotonic() < end:
        if os.getppid() != parent:
            if orphaned is None:
                orphaned = time.monotonic()
            elif time.monotonic() - orphaned > 5:
                return
        time.sleep(0.1)


def serve():
    parent = os.getppid()
    record = {"argv": sys.argv[1:], "isolated": sys.flags.isolated, "executable": sys.executable,
              "marker": os.environ.get("FAKE_MARKER"), "pid": os.getpid(), "requests": [], "late": False}
    save(record)
    signal.signal(signal.SIGTERM, signal.SIG_IGN if PLAN.get("stubborn") else record_sigterm)
    sys.stderr.write(f"{MARK} in the child's stderr\n")
    sys.stderr.flush()
    for line in sys.stdin:
        message = json.loads(line)
        record["requests"].append(message)
        save(record)
        key = key_of(message)
        answer = PLAN["answers"].get(key, "none")
        if answer == "exit":
            os._exit(0)
        if answer == "none":
            continue
        if key == "complete" and not report_ready():
            record["late"] = True
            save(record)
            answer = {"error": {"code": -32603, "message": "late"}}
        if PLAN.get("noise"):
            noise(message["id"])
        send({"jsonrpc": "2.0", "id": message["id"], **answer})
    if PLAN.get("linger"):
        linger(parent)


shout("load")
atexit.register(shout, "exit")
if __name__ == "__main__":
    serve()
'''
FRONT = r'''import importlib.metadata
import importlib.util
import runpy
import sys


def version(name):
    if name == "mistral-vibe":
        return "2.24.5"
    raise importlib.metadata.PackageNotFoundError(name)


importlib.metadata.version = version
mode, doctor, wait, timeout = sys.argv[1:5]
sys.argv = [doctor] + sys.argv[5:]
if mode == "main":
    runpy.run_path(doctor, run_name="__main__")
else:
    spec = importlib.util.spec_from_file_location("doctor_front", doctor)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SIGN_IN_WAIT = float(wait)
    module.SIGN_IN_TIMEOUT = float(timeout)
    sys.exit(module.main())
'''
# The fields every start answer of L4 and L5 carries; userCode is added per case.
START_FIELDS = {"attemptId": ATTEMPT, "expiresAt": EXPIRES, "signInUrl": URL}


def start_answer(fields):
    """A start answer whose result._meta["browser-auth-delegated"] holds these fields."""
    return {"result": {"_meta": {DELEGATED: fields}}}


class SignInCase(unittest.TestCase):
    """A copy of doctor.py beside the fake agent, started through FRONT. No tests here."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.plugin = self.tmp / "plugin"
        self.plugin.mkdir()
        shutil.copyfile(ROOT / "doctor.py", self.plugin / "doctor.py")
        (self.plugin / "vibe_session_model.py").write_text(FAKE_AGENT, encoding="utf-8")
        (self.tmp / "front.py").write_text(FRONT, encoding="utf-8")
        for name in ("home", "vibe-home", "cwd"):
            (self.tmp / name).mkdir()
        self.report = self.tmp / "report.txt"
        self.errors = self.tmp / "stderr.txt"
        self.addCleanup(self.kill_child)

    def plan(self, answers, **options):
        (self.plugin / "plan.json").write_text(json.dumps({"answers": answers, **options}), encoding="utf-8")

    def command(self, args, mode, wait, timeout):
        return [sys.executable, "-I", str(self.tmp / "front.py"), mode, str(self.plugin / "doctor.py"), str(wait),
                str(timeout), *args]

    def env(self):
        return {"PATH": "/usr/bin:/bin", "HOME": str(self.tmp / "home"), "VIBE_HOME": str(self.tmp / "vibe-home"),
                "VIBE_TEST_DISABLE_KEYRING": "1", "FAKE_MARKER": "doctor-env-marker"}

    def run_doctor(self, args, mode="main", wait=900.0, timeout=30.0, limit=60.0):
        """Run the doctor to its end within `limit` seconds; return (returncode, stdout text, stderr text)."""
        with open(self.report, "wb") as out, open(self.errors, "wb") as err:
            result = subprocess.run(self.command(args, mode, wait, timeout), stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=err, cwd=self.tmp / "cwd", env=self.env(), timeout=limit)
        return (result.returncode, self.report.read_text(encoding="utf-8"),
                self.errors.read_text(encoding="utf-8"))

    def record(self):
        path = self.plugin / "record.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def kill_child(self):
        record = self.record()
        if record:
            try:
                os.kill(record["pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass


class Launcher3Test(SignInCase):
    """L1 to L5 and L1b: the 3.2.7 launcher (N2, N3) and the doctor's sign-in code line (N11)."""

    def test_overrides_forced(self):
        cases = (["--hermes-native"], [], ["--version"])
        self.assertEqual(len(cases), 3)
        self.assertEqual(len(SAFE_ENV), 6)
        for argv in cases:
            with self.subTest(argv=argv):
                run = run_main(argv, PARENT_ENV)
                self.assertIsNone(run.error)
                for name, value in SAFE_ENV.items():
                    self.assertEqual(run.env.get(name), value)

    def test_sign_in_flow_variable_passes(self):
        self.assertEqual(len(ALLOWLIST), 21)
        self.assertEqual(len(set(ALLOWLIST)), 21)
        self.assertEqual(set(vibe_session_model.ENV_ALLOWLIST), set(ALLOWLIST))
        self.assertEqual(len(vibe_session_model.ENV_ALLOWLIST), 21)
        cases = [(flow, argv) for flow in FLOW_VALUES for argv in (["--hermes-native"], [])]
        self.assertEqual(len(FLOW_VALUES), 4)
        self.assertEqual(len(DROPPED_VALUES), 7)
        self.assertEqual(len(cases), 8)
        for flow, argv in cases:
            with self.subTest(flow=flow, argv=argv):
                run = run_main(argv, {"VIBE_CLI_OIDC_FLOW": flow, **DROPPED_VALUES})
                self.assertIsNone(run.error)
                expected = flow if flow in vibe_session_model.VALID_OIDC_FLOWS else None
                self.assertEqual(run.env.get("VIBE_CLI_OIDC_FLOW"), expected)
                for name in DROPPED_VALUES:
                    self.assertNotIn(name, run.env)

    def test_no_model_shim(self):
        cases = (["--hermes-native"], [])
        self.assertEqual(len(cases), 2)
        for argv in cases:
            with self.subTest(argv=argv):
                run = run_main(argv, BASE_ENV)
                self.assertIsNone(run.error)
                self.assertIs(run.installed_setter, run.original_setter)
                self.assertFalse(hasattr(vibe_session_model, "session_model_setter"))

    def test_required_symbols_exact(self):
        self.assertEqual(len(REQUIRED), 42)
        self.assertEqual(len(set(REQUIRED)), 42)
        self.assertEqual(vibe_session_model.REQUIRED_SYMBOLS, REQUIRED)
        self.assertEqual(len(set(vibe_session_model.REQUIRED_SYMBOLS)), 42)

    def test_sign_in_code_line(self):
        url_line = f"INFO sign-in-url: {URL}"
        expires_line = f"INFO sign-in-expires: {EXPIRES}"
        cases = [
            ("code", start_answer({**START_FIELDS, "userCode": "WDJB-MJHT"}),
             [url_line, "INFO sign-in-code: WDJB-MJHT", expires_line], True),
            ("absent", start_answer(START_FIELDS), [url_line, expires_line], False),
            ("null", start_answer({**START_FIELDS, "userCode": None}), [url_line, expires_line], False),
            ("64 characters", start_answer({**START_FIELDS, "userCode": "A" * 64}),
             [url_line, f"INFO sign-in-code: {'A' * 64}", expires_line], True),
        ]
        self.assertEqual(len(cases), 4)
        for name, answer, info, coded in cases:
            with self.subTest(name):
                self.plan({**FLOW, "start": answer})
                code, out, err = self.run_doctor(["--sign-in"])
                self.assertEqual(code, 0)
                self.assertEqual(err, "")
                self.assertEqual(out.splitlines()[-1], SIGNED_IN)
                # The INFO lines hold consecutively, in this order.
                self.assertIn("\n".join(info), out)
                if coded:
                    self.assertIn("INFO sign-in-code:", out)
                else:
                    self.assertNotIn("INFO sign-in-code:", out)

    def test_sign_in_code_unreadable(self):
        # (name, userCode, text to search for in the output; None when the value has no text to search for)
        cases = [
            ("empty", "", None),
            ("space", "A B", "A B"),
            ("escape", "\x1b[31m", "\x1b[31m"),
            ("too long", "A" * 65, "A" * 65),
            ("integer", 123, "123"),
            ("list", [], None),
            ("non ascii", "caf\u00e9", "caf\u00e9"),
        ]
        self.assertEqual(len(cases), 7)
        for name, value, text in cases:
            with self.subTest(name):
                self.plan({**FLOW, "start": start_answer({**START_FIELDS, "userCode": value})})
                code, out, err = self.run_doctor(["--sign-in"])
                self.assertEqual(code, 1)
                self.assertEqual(out.splitlines()[-1], "FAIL sign-in: unreadable answer")
                self.assertNotIn("INFO sign-in-code:", out)
                if text is not None:
                    self.assertNotIn(text, out)
                    self.assertNotIn(text, err)

    def test_hint_and_ci_step_names(self):
        """L6 (N13, N14): verify the install hint of __init__.py and semantic CI workflow invariants."""
        tree = ast.parse((ROOT / "__init__.py").read_text(encoding="utf-8"))
        hints = [node.value.value for cls in tree.body
                 if isinstance(cls, ast.ClassDef) and cls.name == "VibeTransport"
                 for node in cls.body
                 if isinstance(node, ast.Assign) and len(node.targets) == 1
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "missing_command_hint"
                 and isinstance(node.value, ast.Constant)]
        self.assertEqual(hints, ["The plugin's launcher vibe-acp-local is missing: reinstall the plugin."])
        workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertNotIn("2.24.5", workflow)
        self.assertIn("permissions:\n  contents: read", workflow)
        self.assertIn("--require-hashes -r ci/requirements-vibe.txt", workflow)
        self.assertIn("plugins validate", workflow)
        self.assertNotIn("secrets.", workflow)


if __name__ == "__main__":
    unittest.main()
