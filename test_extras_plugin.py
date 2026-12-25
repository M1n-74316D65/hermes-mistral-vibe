"""Unit tests for the standalone mistral-acp-extras plugin (manifest + ACP transport)."""
import argparse
import ast
import base64
import importlib.util
import io
import json
import os
from pathlib import Path
import select
import selectors
import shutil
import stat
import sys
import tempfile
from time import monotonic
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
EXTRAS_DIR = ROOT / "extras"
MANIFEST_PATH = EXTRAS_DIR / "plugin.yaml"
ACP_EXTRAS_PATH = EXTRAS_DIR / "acp_extras.py"
EXTRAS_INIT_PATH = EXTRAS_DIR / "__init__.py"


def _install_hermes_stubs():
    """Install minimal stubs for Hermes WebSearchProvider only when absent."""
    injected = {}

    def ensure(name, attrs):
        if name in sys.modules:
            return
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        sys.modules[name] = mod
        injected[name] = mod

    try:
        import agent.web_search_provider  # noqa: F401
        return injected
    except ImportError:
        pass

    class _WebSearchProvider:
        @property
        def name(self):
            raise NotImplementedError

        @property
        def display_name(self):
            return self.name

        def is_available(self):
            raise NotImplementedError

        def supports_search(self):
            return True

        def is_keyless_available(self):
            return False

        def supports_extract(self):
            return False

        def search(self, query, limit=5):
            raise NotImplementedError

    ensure("agent", {"__path__": []})
    ensure("agent.web_search_provider", {"WebSearchProvider": _WebSearchProvider})
    return injected


def _load_extras_package():
    injected = _install_hermes_stubs()
    pkg_name = "_extras_under_test"
    for name in list(sys.modules):
        if name == pkg_name or name.startswith(pkg_name + "."):
            del sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        EXTRAS_INIT_PATH,
        submodule_search_locations=[str(EXTRAS_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {EXTRAS_INIT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    spec.loader.exec_module(module)
    return module, injected


def _load_acp_extras():
    mod_name = "_acp_extras_under_test"
    sys.modules.pop(mod_name, None)
    spec = importlib.util.spec_from_file_location(mod_name, ACP_EXTRAS_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {ACP_EXTRAS_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _make_fake_scope_modules(
    *,
    home="/home/local",
    launch="/home/local",
    is_local=True,
    scope_home="/home/local",
    has_scope=True,
    secret_profile_home="/home/local",
    has_secrets=True,
    multiplex=False,
):
    scope_obj = (
        types.SimpleNamespace(is_local=is_local, home=lambda: scope_home)
        if has_scope
        else None
    )
    secrets_obj = (
        types.SimpleNamespace(profile_home=secret_profile_home)
        if has_secrets
        else None
    )
    fake_agent = types.ModuleType("agent")
    fake_agent.__path__ = []
    fake_secret_scope = types.ModuleType("agent.secret_scope")
    fake_secret_scope.is_multiplex_active = lambda: multiplex
    fake_hc = types.ModuleType("hermes_constants")
    fake_hc.get_hermes_home = lambda: home
    fake_hc.get_routing_process_hermes_home = lambda: launch
    fake_hc.hermes_home_key = lambda path: os.path.normpath(str(path))
    fake_scope = types.ModuleType("hermes_scope")
    fake_scope.current_state = lambda: types.SimpleNamespace(scope=scope_obj, secrets=secrets_obj)
    return {
        "agent": fake_agent,
        "agent.secret_scope": fake_secret_scope,
        "hermes_constants": fake_hc,
        "hermes_scope": fake_scope,
    }


class FakeProc:
    def __init__(self, exit_code=None, *, has_pipes=False):
        self._exit_code = exit_code
        self.terminated = False
        self.killed = False
        self.waited = 0
        self.pid = 99999
        if has_pipes:
            self.stdin = self._Pipe(fd=42)
            self.stdout = self._Pipe(fd=43)
            self.stderr = self._Pipe(fd=44)

    class _Pipe:
        def __init__(self, fd):
            self._fd = fd
            self.closed = False

        def fileno(self):
            return self._fd

        def close(self):
            self.closed = True

    def poll(self):
        return self._exit_code

    def terminate(self):
        self.terminated = True
        if self._exit_code is None:
            self._exit_code = -15

    def kill(self):
        self.killed = True
        if self._exit_code is None:
            self._exit_code = -9

    def wait(self, timeout=None):
        self.waited += 1
        return self._exit_code


class FakeWorker:
    def __init__(self, *, session_id="s-1", fail_on=None, fail_exc=None, handler=None):
        self.proc = FakeProc()
        self.initialized = False
        self.session = None
        self.calls = []
        self.seen_params = []
        self.close_calls = 0
        self.session_id = session_id
        self.fail_on = fail_on
        self.fail_exc = fail_exc
        self.handler = handler

    @property
    def closed(self):
        return self.close_calls > 0

    def request(self, method, params, *, deadline):
        self.calls.append(method)
        self.seen_params.append((method, params))
        if method == self.fail_on:
            raise self.fail_exc
        if self.handler is not None:
            handled = self.handler(method, params, deadline)
            if handled is not None:
                return handled
        if method == "initialize":
            return {"protocolVersion": 1}
        if method == "session/new":
            return {"sessionId": self.session_id}
        if method == "session/close":
            return {}
        return {}

    def close(self):
        self.close_calls += 1
        self.proc.terminate()


class ExtrasPluginTransportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _make_exec(self, path, body="#!/bin/sh\nexit 0\n"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return str(path)

    def _make_py_launcher(self, name, code):
        return self._make_exec(self.tmp / name, f"#!{sys.executable}\n{code}\n")

    def test_manifest_yaml_contents(self):
        self.assertTrue(MANIFEST_PATH.is_file(), "extras/plugin.yaml is missing")
        text = MANIFEST_PATH.read_text(encoding="utf-8")
        lines = [line.rstrip() for line in text.splitlines()]
        expected_lines = [
            "name: mistral-acp-extras",
            "kind: standalone",
            'version: "1.3.0"',
            "description: Local Mistral Vibe ACP extras (web search, OCR, and Vibe status/quota) using Vibe's own sign-in.",
            'requires_hermes: ">=1.0.0"',
            "provides_web_providers:",
            "  - mistral-acp",
            "provides_tools:",
            "  - mistral_ocr",
            "config_schema:",
            "  enable_web_search:",
            "    type: boolean",
            "    default: true",
            "    description: Register the mistral-acp web search provider.",
            "  enable_ocr:",
            "    type: boolean",
            "    default: true",
            "    description: Register the mistral_ocr document and image OCR tool.",
            "  enable_status:",
            "    type: boolean",
            "    default: true",
            "    description: Register the /vibe-status slash command and hermes vibe-status CLI command.",
            "  enable_web_extract:",
            "    type: boolean",
            "    default: true",
            "    description: Enable web URL extraction (web_extract) via Mistral Vibe's SSRF-safe web_fetch.",
        ]
        self.assertEqual([line for line in lines if line], expected_lines)

    def test_extras_import_hygiene_ast(self):
        self.assertTrue(ACP_EXTRAS_PATH.is_file(), "extras/acp_extras.py is missing")
        self.assertTrue(EXTRAS_INIT_PATH.is_file(), "extras/__init__.py is missing")
        allowed_hermes_roots = {"agent", "hermes_constants", "hermes_scope", "providers"}
        parent_modules = {p.stem for p in ROOT.glob("*.py")}
        for target in (ACP_EXTRAS_PATH, EXTRAS_INIT_PATH):
            with self.subTest(file=target.name):
                tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            self.assertNotIn(top, parent_modules, f"{target.name} imports parent module {alias.name}")
                            self.assertTrue(
                                top in sys.stdlib_module_names or top in allowed_hermes_roots,
                                f"{target.name} imports disallowed module {alias.name}",
                            )
                    elif isinstance(node, ast.ImportFrom):
                        self.assertEqual(node.level, 0, f"{target.name} uses relative import")
                        if node.module:
                            top = node.module.split(".")[0]
                            self.assertNotIn(top, parent_modules, f"{target.name} imports parent module {node.module}")
                            self.assertTrue(
                                top in sys.stdlib_module_names or top in allowed_hermes_roots,
                                f"{target.name} imports disallowed module {node.module}",
                            )
                if target == ACP_EXTRAS_PATH:
                    # Hermes core imports in acp_extras.py must remain lazy (not at module top level).
                    for node in tree.body:
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                self.assertIn(alias.name.split(".")[0], sys.stdlib_module_names)
                        elif isinstance(node, ast.ImportFrom) and node.module:
                            self.assertIn(node.module.split(".")[0], sys.stdlib_module_names)
                else:
                    # extras/__init__.py may only import stdlib + agent.web_search_provider at top level.
                    for node in tree.body:
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                self.assertIn(alias.name.split(".")[0], sys.stdlib_module_names)
                        elif isinstance(node, ast.ImportFrom) and node.module:
                            if node.module.split(".")[0] not in sys.stdlib_module_names:
                                self.assertEqual(node.module, "agent.web_search_provider")

    def test_extras_no_select_import_and_uses_default_selector(self):
        tree = ast.parse(ACP_EXTRAS_PATH.read_text(encoding="utf-8"), filename=str(ACP_EXTRAS_PATH))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module.split(".")[0])
        self.assertNotIn("select", imported)
        self.assertIn("selectors", imported)
        extras = _load_acp_extras()
        rfd, wfd = os.pipe()
        self.addCleanup(os.close, rfd)
        self.addCleanup(os.close, wfd)
        os.set_blocking(wfd, False)
        worker = extras.ExtrasWorker.__new__(extras.ExtrasWorker)
        worker.fd = wfd
        ok_launcher = self._make_py_launcher("ok_doctor", "print('doctor-ok')")
        with patch.object(select, "select", side_effect=ValueError("fd out of range")):
            self.assertFalse(extras._wait_fd(wfd, selectors.EVENT_WRITE, 0))
            self.assertTrue(extras._wait_fd(wfd, selectors.EVENT_WRITE, 1.0))
            worker._write({"ping": True}, monotonic() + 2.0)
            self.assertEqual(json.loads(os.read(rfd, 1024).decode("utf-8")), {"ping": True})
            with patch.object(extras, "pool_home", return_value=str(self.tmp)), \
                    patch.object(extras, "resolve_launcher", return_value=ok_launcher):
                code, out = extras.run_doctor(timeout=5)
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "doctor-ok")

    def test_pool_home_fail_closed_on_foreign_or_unscoped_multiplex(self):
        extras = _load_acp_extras()
        cases = [
            ("local_ok", dict(home="/home/local", launch="/home/local"), "/home/local"),
            ("home_mismatch", dict(home="/home/other", launch="/home/local"), None),
            ("non_local_scope", dict(is_local=False), None),
            ("scope_home_mismatch", dict(scope_home="/home/foreign"), None),
            ("secret_profile_mismatch", dict(secret_profile_home="/home/foreign"), None),
            ("multiplex_missing_scope", dict(multiplex=True, has_scope=False), None),
            ("multiplex_missing_secrets", dict(multiplex=True, has_secrets=False), None),
            ("multiplex_fully_scoped_local", dict(multiplex=True, has_scope=True, has_secrets=True), "/home/local"),
            ("unscoped_non_multiplex", dict(multiplex=False, has_scope=False, has_secrets=False), "/home/local"),
        ]
        for label, kwargs, expected in cases:
            with self.subTest(case=label):
                with patch.dict(sys.modules, _make_fake_scope_modules(**kwargs)):
                    self.assertEqual(extras.pool_home(), expected)

    def test_resolve_launcher_priority_and_non_executable_rejection(self):
        extras = _load_acp_extras()
        env_exec = self._make_exec(self.tmp / "env" / "vibe-acp-local")
        non_exec = self.tmp / "env" / "not-exec"
        non_exec.write_text("#!/bin/sh\n", encoding="utf-8")
        non_exec.chmod(0o644)
        subdir = self.tmp / "env" / "dir-exec"
        subdir.mkdir(parents=True)
        prof_exec = self._make_exec(self.tmp / "prof" / "vibe-acp-local")
        hermes_home = self.tmp / "hermes-home"
        mp_exec = self._make_exec(
            hermes_home / "plugins" / "model-providers" / "mistral-acp" / "vibe-acp-local"
        )
        plugin_exec = self._make_exec(hermes_home / "plugins" / "mistral-acp" / "vibe-acp-local")

        fake_providers = types.ModuleType("providers")
        fake_providers.get_provider_profile = lambda name: types.SimpleNamespace(
            process_command=prof_exec if name == "mistral-acp" else None
        )
        fake_hc = types.ModuleType("hermes_constants")
        fake_hc.get_hermes_home = lambda: str(hermes_home)

        with patch.dict(sys.modules, {"providers": fake_providers, "hermes_constants": fake_hc}):
            with patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": env_exec}, clear=False):
                self.assertEqual(extras.resolve_launcher(), env_exec)
            for bad in ("relative/vibe-acp-local", str(non_exec), str(subdir)):
                with patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": bad}, clear=False):
                    self.assertEqual(extras.resolve_launcher(), prof_exec)
            fake_providers.get_provider_profile = lambda name: (_ for _ in ()).throw(RuntimeError("missing"))
            with patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": ""}, clear=False):
                self.assertEqual(extras.resolve_launcher(), mp_exec)
            os.unlink(mp_exec)
            with patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": ""}, clear=False):
                self.assertEqual(extras.resolve_launcher(), plugin_exec)
            os.unlink(plugin_exec)
            with patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": ""}, clear=False):
                self.assertEqual(extras.resolve_launcher(), str(ROOT / "vibe-acp-local"))

    def test_worker_exit_78_raises_extras_not_started_and_replies_32601_to_server_requests(self):
        extras = _load_acp_extras()
        refused_launcher = self._make_py_launcher("refuse", "import sys\nsys.exit(78)")
        w_refused = extras.ExtrasWorker(refused_launcher, cwd=str(self.tmp))
        self.addCleanup(w_refused.close)
        with self.assertRaises(extras.ExtrasNotStarted):
            w_refused.request("initialize", {}, deadline=monotonic() + 10.0)

        echo_launcher = self._make_py_launcher(
            "echo_rpc",
            """
import json, sys
req = json.loads(sys.stdin.readline())
# Emit non-JSON line and notification before server->client tool request.
sys.stdout.write("not json\\n")
sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {}}) + "\\n")
sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": 99, "method": "fs/read_text_file", "params": {}}) + "\\n")
sys.stdout.flush()
reply = json.loads(sys.stdin.readline())
sys.stdout.write(json.dumps({
    "jsonrpc": "2.0",
    "id": req["id"],
    "result": {"replyId": reply.get("id"), "replyCode": reply.get("error", {}).get("code")},
}) + "\\n")
sys.stdout.flush()
""",
        )
        worker = extras.ExtrasWorker(echo_launcher, cwd=str(self.tmp))
        self.addCleanup(worker.close)
        result = worker.request("initialize", {"protocolVersion": 1}, deadline=monotonic() + 10.0)
        self.assertEqual(result, {"replyId": 99, "replyCode": -32601})

        # Verify server->client id:true is ignored while waiting for id:1.
        bool_id_launcher = self._make_py_launcher(
            "bool_id_rpc",
            """
import json, sys
req = json.loads(sys.stdin.readline())
sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": True, "result": {"wrong": True}}) + "\\n")
sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": {"right": True}}) + "\\n")
sys.stdout.flush()
""",
        )
        bool_worker = extras.ExtrasWorker(bool_id_launcher, cwd=str(self.tmp))
        self.addCleanup(bool_worker.close)
        self.assertEqual(bool_worker.request("initialize", {}, deadline=monotonic() + 10.0), {"right": True})

    def test_worker_closes_proc_if_set_blocking_raises(self):
        extras = _load_acp_extras()
        proc = FakeProc(has_pipes=True)
        with patch.object(extras.subprocess, "Popen", return_value=proc), \
                patch.object(extras.os, "set_blocking", side_effect=OSError("set_blocking failed")):
            with self.assertRaises(OSError):
                extras.ExtrasWorker("/usr/bin/true", cwd=str(self.tmp))
        self.assertTrue(proc.terminated)
        self.assertGreaterEqual(proc.waited, 1)
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        self.assertTrue(proc.stderr.closed)

    def test_pool_reuses_initialized_worker_recovers_once_without_double_close_and_never_retries_exit_78(self):
        extras = _load_acp_extras()
        pool = extras.ExtrasPool(limit=1, idle_seconds=300, max_leases=10)
        self.addCleanup(pool.close)

        w1 = FakeWorker(session_id="s-1")
        created = [w1]
        with pool.lease(("h", "l"), lambda: created.pop(0), deadline=1e12) as leased:
            self.assertIs(leased, w1)
        with pool.lease(("h", "l"), lambda: FakeWorker(session_id="unexpected"), deadline=1e12) as leased:
            self.assertIs(leased, w1)
        self.assertEqual(w1.calls, ["initialize", "session/new", "session/close", "session/new", "session/close"])
        self.assertEqual(w1.close_calls, 0)

        # Stale worker fails session/new -> closed once, replaced by w2.
        w1.fail_on = "session/new"
        w1.fail_exc = RuntimeError("broken pipe")
        w2 = FakeWorker(session_id="s-2")
        spawns = [w2]
        with pool.lease(("h", "l"), lambda: spawns.pop(0), deadline=1e12) as leased:
            self.assertIs(leased, w2)
        self.assertEqual(w1.close_calls, 1)
        self.assertEqual(w2.calls, ["initialize", "session/new", "session/close"])

        # Stale worker fails session/new AND create() raises -> old worker closed EXACTLY ONCE.
        w2.fail_on = "session/new"
        w2.fail_exc = RuntimeError("stale boom")

        def failing_create():
            raise OSError("cannot spawn")

        with self.assertRaises(OSError):
            with pool.lease(("h", "l"), failing_create, deadline=1e12):
                pass
        self.assertEqual(w2.close_calls, 1)

        # Semaphore must have been released after the failed spawn.
        w3 = FakeWorker(session_id="s-3")
        with pool.lease(("h", "l"), lambda: w3, deadline=1e12) as leased:
            self.assertIs(leased, w3)

        # ExtrasNotStarted on reused worker is NEVER retried.
        w3.fail_on = "session/new"
        w3.fail_exc = extras.ExtrasNotStarted("exit 78")
        retry_spawns = 0

        def count_create():
            nonlocal retry_spawns
            retry_spawns += 1
            return FakeWorker()

        with self.assertRaises(extras.ExtrasNotStarted):
            with pool.lease(("h", "l"), count_create, deadline=1e12):
                pass
        self.assertEqual(retry_spawns, 0)
        self.assertEqual(w3.close_calls, 1)

        # Cold worker failure is NOT retried and closed once.
        cold = FakeWorker(fail_on="session/new", fail_exc=RuntimeError("cold crash"))
        cold_spawns = 0

        def cold_create():
            nonlocal cold_spawns
            cold_spawns += 1
            return cold

        with self.assertRaises(RuntimeError):
            with pool.lease(("h", "l"), cold_create, deadline=1e12):
                pass
        self.assertEqual(cold_spawns, 1)
        self.assertEqual(cold.close_calls, 1)

    def test_call_web_search_ocr_status_models_and_doctor_validation_and_error_mapping(self):
        extras = _load_acp_extras()
        self.assertEqual(extras.MAX_DOCTOR_OUTPUT_BYTES, 16 * 1024)
        self.assertEqual(extras.MAX_WEB_SEARCH_LIMIT, 20)
        self.assertEqual(extras.MAX_OCR_DOCUMENT_BYTES, 25 * 1024 * 1024)
        self.assertEqual(extras.MAX_OCR_DOCUMENT_B64_BYTES, 34 * 1024 * 1024)

        secret_query = "QUERYSECRET-9876"
        secret_url = "https://user:pass@secret.example/private.pdf?tok=XYZ"
        secret_bytes = b"SECRET-DOC-BYTES-123"
        seen = {}
        custom_resp = {}

        def rpc_handler(method, params, deadline):
            seen[method] = dict(params)
            if method in custom_resp:
                return custom_resp[method]
            if method == extras.WEB_SEARCH_RPC:
                return {
                    "query": params["query"],
                    "answer": "Mistral answer",
                    "sources": [{"title": "Doc", "url": "https://mistral.ai/docs"}],
                    "model": "mistral-medium-latest",
                }
            if method == extras.OCR_RPC:
                return {
                    "model": "mistral-ocr-latest",
                    "pageCount": 1,
                    "pages": [{"index": 0, "markdown": "# Hello", "header": None, "footer": None}],
                    "markdown": "# Hello",
                    "pagesProcessed": 1,
                }
            if method == extras.STATUS_RPC:
                return {
                    "vibeVersion": "3.2.7",
                    "backend": "mistral",
                    "activeModel": "mistral-medium-latest",
                    "modelsCount": 5,
                    "endpointHost": "https://api.mistral.ai",
                    "signedIn": True,
                    "authReason": None,
                    "billingAvailable": True,
                    "subscription": {"planName": "Pro", "vibePaygEnabled": False},
                    "budget": {
                        "hasAllowance": True,
                        "usagePercentage": 12.5,
                        "resetAt": "2027-01-01T00:00:00Z",
                        "paygEnabled": False,
                        "windows": [{"name": "monthly", "usagePercentage": 12.5, "resetsAt": "2027-01-01T00:00:00Z"}],
                    },
                }
            if method == extras.MODELS_RPC:
                return {
                    "models": [
                        {"id": "mistral-medium-latest", "contextLength": 131072, "supportsImages": True},
                    ]
                }
            return None

        tmp_pool = extras.ExtrasPool()
        self.addCleanup(tmp_pool.close)
        fake_w = FakeWorker(session_id="s-ok", handler=rpc_handler)

        # Fail closed when profile or launcher is missing.
        with patch.object(extras, "pool_home", return_value=None), \
                patch.object(extras, "resolve_launcher", return_value="/usr/bin/true"):
            with self.assertRaises(RuntimeError):
                extras.call_web_search("hello")
            with self.assertRaises(RuntimeError):
                extras.call_ocr(document_url="https://example.com/a.pdf")
            with self.assertRaises(RuntimeError):
                extras.call_status()
            with self.assertRaises(RuntimeError):
                extras.call_models()
            code, msg = extras.run_doctor()
            self.assertEqual(code, 1)
            self.assertTrue(msg)

        with patch.object(extras, "pool_home", return_value="/home/local"), \
                patch.object(extras, "resolve_launcher", return_value=None):
            with self.assertRaises(RuntimeError):
                extras.call_web_search("hello")
            code, msg = extras.run_doctor()
            self.assertEqual(code, 1)
            self.assertTrue(msg)

        with patch.object(extras, "pool_home", return_value="/home/local"), \
                patch.object(extras, "resolve_launcher", return_value="/usr/bin/true"), \
                patch.object(extras, "POOL", tmp_pool), \
                patch.object(extras, "ExtrasWorker", return_value=fake_w):
            # Web search clamps limit=50 -> 20.
            ws = extras.call_web_search("mistral news", limit=50)
            self.assertEqual(seen[extras.WEB_SEARCH_RPC]["limit"], 20)
            self.assertEqual(ws["answer"], "Mistral answer")
            self.assertEqual(ws["sources"], [{"title": "Doc", "url": "https://mistral.ai/docs"}])

            # Invalid source URLs (non-http(s) or control/Cf chars) are rejected without echo.
            for bad_src_url in (
                "javascript:alert(1)",
                "file:///etc/passwd",
                "https://example.com/\x00bad",
                "https://example.com/\u200bbad",
                "https://example.com/\nbad",
            ):
                custom_resp[extras.WEB_SEARCH_RPC] = {
                    "query": "q",
                    "answer": "a",
                    "sources": [{"title": "Bad", "url": bad_src_url}],
                    "model": "mistral-medium-latest",
                }
                with self.assertRaises(RuntimeError) as ctx:
                    extras.call_web_search("q")
                self.assertNotIn(bad_src_url, str(ctx.exception))
            custom_resp.pop(extras.WEB_SEARCH_RPC, None)

            # Invalid web search args never echo query.
            for bad_args in (
                ("", {}),
                ("   ", {}),
                (f"{secret_query}\x00x", {}),
                (secret_query + "x" * 2000, {}),
                (secret_query, {"limit": 0}),
                (secret_query, {"limit": 101}),
                (secret_query, {"limit": True}),
                (secret_query, {"limit": 2.5}),
                (secret_query, {"model": "bad model!"}),
            ):
                with self.assertRaises(ValueError) as ctx:
                    extras.call_web_search(bad_args[0], **bad_args[1])
                self.assertNotIn(secret_query, str(ctx.exception))

            # OCR bytes with image/jpg -> image/jpeg.
            ocr_img = extras.call_ocr(document_bytes=secret_bytes, mime_type="image/jpg", file_name="../pic.jpg")
            self.assertEqual(seen[extras.OCR_RPC]["mimeType"], "image/jpeg")
            self.assertTrue(seen[extras.OCR_RPC]["isImage"])
            self.assertEqual(seen[extras.OCR_RPC]["documentBase64"], base64.b64encode(secret_bytes).decode("ascii"))
            self.assertEqual(seen[extras.OCR_RPC]["fileName"], "pic.jpg")
            self.assertEqual(ocr_img["pageCount"], 1)

            # Negative pagesProcessed becomes None.
            custom_resp[extras.OCR_RPC] = {
                "model": "mistral-ocr-latest",
                "pageCount": 1,
                "pages": [{"index": 0, "markdown": "ok", "header": None, "footer": None}],
                "markdown": "ok",
                "pagesProcessed": -3,
            }
            ocr_neg = extras.call_ocr(document_url="https://example.com/report.pdf")
            self.assertIsNone(ocr_neg["pagesProcessed"])
            custom_resp.pop(extras.OCR_RPC, None)

            # OCR https URL happy path.
            extras.call_ocr(
                document_url="https://example.com/report.pdf",
                pages="1-3",
                table_format="MARKDOWN",
                extract_header=True,
                extract_footer=False,
            )
            self.assertEqual(seen[extras.OCR_RPC]["documentUrl"], "https://example.com/report.pdf")
            self.assertEqual(seen[extras.OCR_RPC]["tableFormat"], "markdown")
            self.assertEqual(seen[extras.OCR_RPC]["pages"], "1-3")
            self.assertTrue(seen[extras.OCR_RPC]["extractHeader"])

            # Invalid OCR args never echo url/bytes/base64.
            for bad_kwargs in (
                {},
                {"document_bytes": secret_bytes, "mime_type": "application/pdf", "document_url": "https://example.com/a.pdf"},
                {"document_bytes": b"", "mime_type": "application/pdf"},
                {"document_bytes": secret_bytes, "mime_type": "text/plain"},
                {"document_url": "http://example.com/doc.pdf"},
                {"document_url": secret_url},
                {"document_url": "https://example.com/has space.pdf"},
                {"document_url": "https://example.com/ctrl\n.pdf"},
                {"document_url": "https://127.0.0.1/doc.pdf"},
                {"document_url": "https://example.com/doc.pdf", "table_format": "csv"},
                {"document_url": "https://example.com/doc.pdf", "extract_header": "yes"},
                {"document_url": "https://example.com/doc.pdf", "pages": "bad"},
            ):
                with self.assertRaises(ValueError) as ctx:
                    extras.call_ocr(**bad_kwargs)
                err_text = str(ctx.exception)
                self.assertNotIn(secret_url, err_text)
                self.assertNotIn(secret_bytes.decode("ascii"), err_text)
                self.assertNotIn(base64.b64encode(secret_bytes).decode("ascii"), err_text)

            for allowed_url in (
                "https://s3.eu-west-1.amazonaws.com/a.pdf",
                "https://93.184.216.34/a.pdf",
            ):
                with self.subTest(allowed_url=allowed_url):
                    extras.call_ocr(document_url=allowed_url)
                    self.assertEqual(seen[extras.OCR_RPC]["documentUrl"], allowed_url)

            for numeric_url in (
                "https://2130706433/a.pdf",
                "https://0x7f000001/a.pdf",
                "https://0177.0.0.1/a.pdf",
                "https://127.1/a.pdf",
                "https://0x7f.1/a.pdf",
            ):
                with self.subTest(numeric_url=numeric_url):
                    with self.assertRaises(ValueError) as ctx:
                        extras.call_ocr(document_url=numeric_url)
                    self.assertEqual(str(ctx.exception), "OCR document URL host is not allowed")

            with patch.object(extras, "MAX_OCR_DOCUMENT_BYTES", 8):
                with self.assertRaises(ValueError):
                    extras.call_ocr(document_bytes=secret_bytes, mime_type="application/pdf")

            # Status + validation.
            st = extras.call_status(include_billing=False, timeout=15)
            self.assertTrue(st["signedIn"])
            self.assertFalse(seen[extras.STATUS_RPC]["includeBilling"])
            for bad_kw in (
                {"include_billing": "yes"},
                {"timeout": True},
                {"timeout": 0},
                {"timeout": 121},
                {"timeout": float("nan")},
            ):
                with self.assertRaises(ValueError):
                    extras.call_status(**bad_kw)

            # Models + strict boolean supportsImages.
            models = extras.call_models()
            self.assertEqual(models, [{"id": "mistral-medium-latest", "contextLength": 131072, "supportsImages": True}])
            custom_resp[extras.MODELS_RPC] = {
                "models": [
                    {"id": "m-str", "contextLength": 4096, "supportsImages": "false"},
                ]
            }
            self.assertFalse(extras.call_models()[0]["supportsImages"])
            custom_resp.pop(extras.MODELS_RPC, None)

        # Worker error mapping: 401/402/429 -> ExtrasBackendError, None -> ExtrasConnectionError, timeout -> TimeoutError.
        worker = extras.ExtrasWorker.__new__(extras.ExtrasWorker)
        for status in (401, 402, 429):
            err = worker._error(
                extras.WEB_SEARCH_RPC,
                {"data": {"backend": {"status": status, "message": "Bearer sk-secret-123 failed", "type": "api_error", "code": "err"}}},
            )
            self.assertIsInstance(err, extras.ExtrasBackendError)
            self.assertEqual(err.status_code, status)
            self.assertNotIn("sk-secret-123", str(err))
            self.assertNotIn("sk-secret-123", str(err.body))
        conn_err = worker._error(
            extras.OCR_RPC,
            {"data": {"backend": {"status": None, "message": "network down"}}},
        )
        self.assertIsInstance(conn_err, extras.ExtrasConnectionError)
        to_err = worker._error(extras.STATUS_RPC, {"data": {"timeout": "total"}})
        self.assertIsInstance(to_err, TimeoutError)
        gen_err = worker._error(extras.MODELS_RPC, {"message": secret_query})
        self.assertIsInstance(gen_err, RuntimeError)
        self.assertNotIn(secret_query, str(gen_err))

        # run_doctor bounded read (must NOT call communicate), truncation strictly <= 16 KiB UTF-8,
        # invalid UTF-8 replacement, and timeout kill (124).
        loud_launcher = self._make_py_launcher(
            "loud_doctor",
            "import sys\nsys.stdout.buffer.write(b'A' * 200000 + b'\\xff')\nsys.stdout.buffer.flush()\n",
        )
        utf8_boundary_launcher = self._make_py_launcher(
            "utf8_doctor",
            "import sys\nsys.stdout.buffer.write(b'B' * 16383 + b'\\xff\\xfe')\nsys.stdout.buffer.flush()\n",
        )
        utf8_mid_launcher = self._make_py_launcher(
            "utf8_mid_doctor",
            "import sys\nsys.stdout.buffer.write(b'B' * 100 + b'\\xff' + b'B' * 20000)\nsys.stdout.buffer.flush()\n",
        )
        utf8_flood_launcher = self._make_py_launcher(
            "utf8_flood_doctor",
            "import sys\nsys.stdout.buffer.write(b'\\xff' * 20000)\nsys.stdout.buffer.flush()\n",
        )
        hang_launcher = self._make_py_launcher(
            "hang_doctor",
            "import time\ntime.sleep(30)\n",
        )
        with patch.object(extras, "pool_home", return_value=str(self.tmp)):
            with patch.object(extras, "resolve_launcher", return_value=loud_launcher), \
                    patch.object(extras.subprocess.Popen, "communicate", side_effect=AssertionError("unbounded communicate")):
                code, out = extras.run_doctor(timeout=5)
                self.assertEqual(code, 0)
                self.assertEqual(len(out.encode("utf-8")), extras.MAX_DOCTOR_OUTPUT_BYTES)
            with patch.object(extras, "resolve_launcher", return_value=utf8_boundary_launcher):
                code, out = extras.run_doctor(timeout=5)
                self.assertEqual(code, 0)
                self.assertLessEqual(len(out.encode("utf-8")), extras.MAX_DOCTOR_OUTPUT_BYTES)
            with patch.object(extras, "resolve_launcher", return_value=utf8_mid_launcher):
                code, out = extras.run_doctor(timeout=5)
                self.assertEqual(code, 0)
                self.assertIn("\ufffd", out)
                self.assertLessEqual(len(out.encode("utf-8")), extras.MAX_DOCTOR_OUTPUT_BYTES)
            with patch.object(extras, "resolve_launcher", return_value=utf8_flood_launcher):
                code, out = extras.run_doctor(timeout=5)
                self.assertEqual(code, 0)
                self.assertLessEqual(len(out.encode("utf-8")), extras.MAX_DOCTOR_OUTPUT_BYTES)
            with patch.object(extras, "resolve_launcher", return_value=hang_launcher):
                code, out = extras.run_doctor(timeout=0.3)
                self.assertEqual(code, 124)
                self.assertIn("timed out", out.lower())


class ExtrasPluginRegistrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.plugin, self._stubs = _load_extras_package()
        self.extras = self.plugin._extras
        self.addCleanup(self._cleanup_stubs)

    def _cleanup_stubs(self):
        for name in self._stubs:
            sys.modules.pop(name, None)

    def test_web_search_provider_contract_clamping_and_error_dict(self):
        from agent.web_search_provider import WebSearchProvider

        provider = self.plugin.MistralACPWebSearchProvider()
        self.assertIsInstance(provider, WebSearchProvider)
        self.assertEqual(provider.name, "mistral-acp")
        self.assertEqual(provider.display_name, "Mistral Vibe ACP (Web Search)")
        self.assertTrue(provider.supports_search())
        self.assertTrue(provider.supports_extract())
        self.assertFalse(provider.is_keyless_available())

        # is_available() reflects both pool_home and resolve_launcher, and swallows exceptions.
        with patch.object(self.extras, "pool_home", return_value=None), \
                patch.object(self.extras, "resolve_launcher", return_value="/usr/bin/true"):
            self.assertFalse(provider.is_available())
        with patch.object(self.extras, "pool_home", return_value="/home/local"), \
                patch.object(self.extras, "resolve_launcher", return_value=None):
            self.assertFalse(provider.is_available())
        with patch.object(self.extras, "pool_home", side_effect=RuntimeError("boom")):
            self.assertFalse(provider.is_available())
        with patch.object(self.extras, "pool_home", return_value="/home/local"), \
                patch.object(self.extras, "resolve_launcher", return_value="/usr/bin/true"):
            self.assertTrue(provider.is_available())

        # Foreign profile fails closed without calling RPC.
        with patch.object(self.extras, "pool_home", return_value=None), \
                patch.object(self.extras, "call_web_search", side_effect=AssertionError("must not call")):
            res = provider.search("secret query xyz", limit=5)
        self.assertFalse(res["success"])
        self.assertNotIn("secret query xyz", res["error"])

        # Happy path: limit=50 clamps to 20, shapes data["web"] and data["answer"].
        seen = {}

        def fake_search(query, *, limit=5, model=None, timeout=120.0):
            seen.update(query=query, limit=limit)
            return {
                "query": query,
                "answer": "Mistral summary",
                "sources": [
                    {"title": "First", "url": "https://mistral.ai/1"},
                    {"title": "Second", "url": "https://mistral.ai/2"},
                ],
                "model": "mistral-medium-latest",
            }

        with patch.object(self.extras, "pool_home", return_value="/home/local"), \
                patch.object(self.extras, "call_web_search", side_effect=fake_search):
            res = provider.search("mistral updates", limit=50)
        self.assertEqual(seen, {"query": "mistral updates", "limit": 20})
        self.assertEqual(
            res,
            {
                "success": True,
                "data": {
                    "web": [
                        {"title": "First", "url": "https://mistral.ai/1", "description": "", "position": 1},
                        {"title": "Second", "url": "https://mistral.ai/2", "description": "", "position": 2},
                    ],
                    "answer": "Mistral summary",
                },
            },
        )

        # Invalid queries/limits return error dicts without echoing query.
        secret_query = "SECRET-SEARCH-TOKEN-99"
        with patch.object(self.extras, "pool_home", return_value="/home/local"), \
                patch.object(self.extras, "call_web_search", side_effect=AssertionError("must not call")):
            for bad_q, bad_lim in (
                ("", 5),
                ("   ", 5),
                (None, 5),
                (f"{secret_query}\x00", 5),
                (secret_query, 0),
                (secret_query, 101),
                (secret_query, True),
                (secret_query, 3.5),
            ):
                with self.subTest(bad_q=bad_q, bad_lim=bad_lim):
                    res = provider.search(bad_q, limit=bad_lim)
                    self.assertFalse(res["success"])
                    self.assertNotIn(secret_query, str(res))

        # Error mapping never raises and never leaks secret query/payload.
        with patch.object(self.extras, "pool_home", return_value="/home/local"):
            for exc, expected_frag in (
                (self.extras.ExtrasNotStarted("refused"), "--doctor"),
                (self.extras.ExtrasBackendError(secret_query, 401, {}), "401"),
                (self.extras.ExtrasBackendError(secret_query, 402, {}), "402"),
                (self.extras.ExtrasBackendError(secret_query, 429, {}), "429"),
                (self.extras.ExtrasBackendError(secret_query, 503, {}), "503"),
                (self.extras.ExtrasConnectionError(secret_query), "network"),
                (TimeoutError(secret_query), "timed out"),
                (ValueError(secret_query), "ValueError"),
                (OSError(secret_query), "OSError"),
            ):
                with self.subTest(exc=repr(exc)):
                    with patch.object(self.extras, "call_web_search", side_effect=exc):
                        res = provider.search(secret_query, limit=5)
                    self.assertFalse(res["success"])
                    self.assertIn(expected_frag, res["error"])
                    self.assertNotIn(secret_query, str(res))

    def test_mistral_ocr_tool_local_pdf_image_magic_bytes_url_and_rejections(self):
        schema = self.plugin.MISTRAL_OCR_SCHEMA
        self.assertEqual(schema["name"], "mistral_ocr")
        self.assertIn("headers, and footers", schema["description"])
        self.assertNotIn("equations", schema["description"])
        self.assertIs(schema["parameters"]["additionalProperties"], False)
        self.assertEqual(schema["parameters"]["properties"]["table_format"]["enum"], ["markdown", "html"])

        def run_ocr(args):
            raw = self.plugin._handle_mistral_ocr(args)
            self.assertIsInstance(raw, str)
            return json.loads(raw)

        # Foreign profile fails closed.
        secret_path = self.tmp / "secret_invoice.pdf"
        secret_path.write_bytes(b"%PDF-1.7\nsecret-bytes")
        with patch.object(self.extras, "pool_home", return_value=None), \
                patch.object(self.extras, "call_ocr", side_effect=AssertionError("must not call")):
            res = run_ocr({"file_path": str(secret_path)})
        self.assertFalse(res["success"])
        self.assertNotIn(str(secret_path), json.dumps(res))

        seen_calls = []

        def fake_call_ocr(**kwargs):
            seen_calls.append(kwargs)
            return {
                "model": "mistral-ocr-latest",
                "pageCount": 2,
                "pagesProcessed": 2,
                "pages": [
                    {"index": 0, "markdown": "# Page 1", "header": "H1", "footer": None},
                    {"index": 1, "markdown": "Page 2", "header": None, "footer": "F2"},
                ],
                "markdown": "# Page 1\n\nPage 2",
            }

        from contextlib import nullcontext

        try:
            import terminal_backends.hosted_scope  # noqa: F401
            safety_ctx = nullcontext()
        except ImportError:
            stub_safety = types.ModuleType("agent.file_safety")
            stub_safety.get_read_block_error = lambda _path: None
            safety_ctx = patch.dict(sys.modules, {"agent.file_safety": stub_safety})

        with safety_ctx, \
                patch.object(self.extras, "pool_home", return_value="/home/local"), \
                patch.object(self.extras, "call_ocr", side_effect=fake_call_ocr):
            # Local PDF
            res = run_ocr({
                "file_path": str(secret_path),
                "pages": "0,1",
                "table_format": "markdown",
                "extract_header": True,
                "extract_footer": False,
                "model": "mistral-ocr-latest",
            })
            self.assertTrue(res["success"])
            self.assertEqual(res["model"], "mistral-ocr-latest")
            self.assertEqual(res["page_count"], 2)
            self.assertEqual(res["pages_processed"], 2)
            self.assertEqual(len(res["pages"]), 2)
            self.assertEqual(res["markdown"], "# Page 1\n\nPage 2")
            self.assertEqual(seen_calls[-1]["mime_type"], "application/pdf")
            self.assertEqual(seen_calls[-1]["file_name"], "secret_invoice.pdf")
            self.assertEqual(seen_calls[-1]["pages"], "0,1")
            self.assertEqual(seen_calls[-1]["table_format"], "markdown")
            self.assertTrue(seen_calls[-1]["extract_header"])

            # Magic-byte detection overrides .bin extension for PNG, JPEG, WEBP, GIF, PDF.
            magic_samples = [
                ("scan_png.bin", b"\x89PNG\r\n\x1a\npng-payload", "image/png"),
                ("scan_jpg.bin", b"\xff\xd8\xff\xe0jpeg-payload", "image/jpeg"),
                ("scan_webp.bin", b"RIFF\x12\x34\x56\x78WEBPvp8-payload", "image/webp"),
                ("scan_gif87.bin", b"GIF87agif-payload", "image/gif"),
                ("scan_gif89.bin", b"GIF89agif-payload", "image/gif"),
                ("doc.bin", b"%PDF-1.4pdf-payload", "application/pdf"),
                # Safe extension fallback when magic bytes are absent.
                ("fallback.jpg", b"plain-bytes", "image/jpeg"),
                ("fallback.pdf", b"plain-bytes", "application/pdf"),
            ]
            for name, payload, expected_mime in magic_samples:
                sample = self.tmp / name
                sample.write_bytes(payload)
                with self.subTest(sample=name):
                    res = run_ocr({"file_path": str(sample)})
                    self.assertTrue(res["success"])
                    self.assertEqual(seen_calls[-1]["mime_type"], expected_mime)
                    self.assertEqual(seen_calls[-1]["document_bytes"], payload)

            # URL handling + is_image detection from URL path extension.
            res = run_ocr({"url": "https://example.com/assets/diagram.PNG?v=1"})
            self.assertTrue(res["success"])
            self.assertEqual(seen_calls[-1]["document_url"], "https://example.com/assets/diagram.PNG?v=1")
            self.assertTrue(seen_calls[-1]["is_image"])

            res = run_ocr({"url": "https://example.com/docs/paper.pdf"})
            self.assertTrue(res["success"])
            self.assertEqual(seen_calls[-1]["document_url"], "https://example.com/docs/paper.pdf")
            self.assertFalse(seen_calls[-1]["is_image"])

            # Both or neither rejected.
            for bad_args in (
                {},
                {"file_path": str(secret_path), "url": "https://example.com/a.pdf"},
                {"file_path": ""},
                {"url": "   "},
            ):
                with self.subTest(bad_args=bad_args):
                    res = run_ocr(bad_args)
                    self.assertFalse(res["success"])
                    self.assertNotIn(str(secret_path), json.dumps(res))

            # Missing, empty, >25 MiB (sparse), unsupported extension/magic.
            missing_path = self.tmp / "does_not_exist_secret.pdf"
            empty_path = self.tmp / "empty_secret.pdf"
            empty_path.write_bytes(b"")
            big_path = self.tmp / "huge_secret.pdf"
            with open(big_path, "wb") as handle:
                handle.truncate(self.extras.MAX_OCR_DOCUMENT_BYTES + 1)
            bad_ext = self.tmp / "notes_secret.txt"
            bad_ext.write_bytes(b"just plain text")

            for bad_file in (missing_path, empty_path, big_path, bad_ext):
                with self.subTest(bad_file=bad_file.name):
                    res = run_ocr({"file_path": str(bad_file)})
                    self.assertFalse(res["success"])
                    self.assertNotIn(str(bad_file), json.dumps(res))
                    self.assertNotIn(bad_file.name, json.dumps(res))

            # Backend/unexpected errors never echo path, URL, or raw bytes.
            secret_url = "https://user:pass@private.example/secret-doc.pdf?tok=TOPSECRET"
            secret_payload = b"SENSITIVE-BYTES-MARKER-77"
            secret_file = self.tmp / "confidential_file.pdf"
            secret_file.write_bytes(b"%PDF-1.4" + secret_payload)
            for exc in (
                self.extras.ExtrasNotStarted(secret_url),
                self.extras.ExtrasBackendError(secret_url, 401, {}),
                self.extras.ExtrasBackendError(secret_url, 402, {}),
                self.extras.ExtrasBackendError(secret_url, 429, {}),
                self.extras.ExtrasConnectionError(secret_url),
                TimeoutError(secret_url),
                ValueError(secret_url),
                OSError(f"{secret_file} {secret_payload!r}"),
            ):
                with self.subTest(exc=type(exc).__name__):
                    with patch.object(self.extras, "call_ocr", side_effect=exc):
                        res = run_ocr({"file_path": str(secret_file)})
                        self.assertFalse(res["success"])
                        blob = json.dumps(res)
                        self.assertNotIn(str(secret_file), blob)
                        self.assertNotIn(secret_url, blob)
                        self.assertNotIn("SENSITIVE-BYTES-MARKER-77", blob)
                        res_url = run_ocr({"url": secret_url})
                        self.assertFalse(res_url["success"])
                        self.assertNotIn(secret_url, json.dumps(res_url))

            # Static safe ValueErrors from acp_extras pass through cleanly.
            with patch.object(self.extras, "call_ocr", side_effect=ValueError("OCR document URL must use https")):
                res = run_ocr({"url": "http://private.example/leak.pdf"})
                self.assertFalse(res["success"])
                self.assertEqual(res["error"], "OCR document URL must use https")

    def test_vibe_status_slash_quota_models_doctor_signed_out_and_unknown_arg(self):
        status_payload = {
            "vibeVersion": "3.2.7",
            "backend": "mistral",
            "activeModel": "mistral-medium-latest",
            "modelsCount": 7,
            "endpointHost": "https://api.mistral.ai",
            "signedIn": True,
            "authReason": None,
            "billingAvailable": True,
            "subscription": {"planName": "Pro", "vibePaygEnabled": True},
            "budget": {
                "hasAllowance": True,
                "usagePercentage": 42.5,
                "resetAt": "2027-01-01T00:00:00Z",
                "paygEnabled": True,
                "windows": [
                    {"name": "week", "usagePercentage": 15.0, "resetsAt": "2026-12-28T00:00:00Z"},
                ],
            },
            # Must never appear in formatted output even if unexpectedly present.
            "api_key": {"preview": "sk-...LEAK", "token": "SECRET_TOKEN_XYZ"},
        }
        signed_out_payload = {
            "vibeVersion": "3.2.7",
            "backend": "mistral",
            "activeModel": None,
            "modelsCount": 0,
            "endpointHost": "https://api.mistral.ai",
            "signedIn": False,
            "authReason": "missing_credentials",
            "billingAvailable": False,
            "subscription": None,
            "budget": None,
        }
        no_billing_payload = dict(
            status_payload,
            billingAvailable=False,
            budget=None,
        )
        no_allowance_payload = dict(
            status_payload,
            budget={
                "hasAllowance": False,
                "usagePercentage": None,
                "resetAt": None,
                "paygEnabled": False,
                "windows": [],
            },
        )
        models_payload = [
            {"id": "mistral-medium-latest", "contextLength": 131072, "supportsImages": True},
            {"id": "devstral-small-latest", "contextLength": 65536, "supportsImages": False},
        ]

        # Foreign profile fails closed.
        with patch.object(self.extras, "pool_home", return_value=None), \
                patch.object(self.extras, "call_status", side_effect=AssertionError("must not call")):
            for arg in ("", "quota", "models", "doctor"):
                out = self.plugin._handle_vibe_status_slash(arg)
                self.assertIn("local launch profile", out)

        with patch.object(self.extras, "pool_home", return_value="/home/local"):
            # Quota / status / empty / None
            with patch.object(self.extras, "call_status", return_value=status_payload) as mock_status:
                for arg in ("", "  QUOTA  ", "status", None):
                    out = self.plugin._handle_vibe_status_slash(arg)
                    self.assertIn("Mistral Vibe status", out)
                    self.assertIn("3.2.7", out)
                    self.assertIn("mistral-medium-latest", out)
                    self.assertIn("7", out)
                    self.assertIn("https://api.mistral.ai", out)
                    self.assertIn("Signed in", out)
                    self.assertIn("Pro", out)
                    self.assertIn("42.5%", out)
                    self.assertIn("2027-01-01T00:00:00Z", out)
                    self.assertIn("PAYG", out)
                    self.assertIn("week", out)
                    self.assertIn("15.0%", out)
                    self.assertIn("2026-12-28T00:00:00Z", out)
                    self.assertNotIn("api_key", out)
                    self.assertNotIn("sk-...LEAK", out)
                    self.assertNotIn("SECRET_TOKEN_XYZ", out)
                self.assertEqual(mock_status.call_count, 4)
                mock_status.assert_called_with(include_billing=True)

            # Signed out
            with patch.object(self.extras, "call_status", return_value=signed_out_payload):
                out = self.plugin._handle_vibe_status_slash("")
                self.assertIn("Not signed in", out)
                self.assertIn("missing_credentials", out)
                self.assertIn("vibe-acp-local --sign-in", out)

            # Billing unavailable / no allowance
            with patch.object(self.extras, "call_status", return_value=no_billing_payload):
                out = self.plugin._handle_vibe_status_slash("quota")
                self.assertIn("unavailable", out.lower())
            with patch.object(self.extras, "call_status", return_value=no_allowance_payload):
                out = self.plugin._handle_vibe_status_slash("quota")
                self.assertIn("No allowance", out)

            usage_missing_payload = dict(
                status_payload,
                budget={
                    "hasAllowance": True,
                    "usagePercentage": None,
                    "resetAt": None,
                    "paygEnabled": False,
                    "windows": [],
                },
            )
            allowance_unknown_payload = dict(
                status_payload,
                budget={
                    "hasAllowance": None,
                    "usagePercentage": None,
                    "resetAt": None,
                    "paygEnabled": True,
                    "windows": [],
                },
            )
            self.assertIn(
                "- Budget: No usage reported (PAYG: disabled)",
                self.plugin.format_status_report(usage_missing_payload),
            )
            self.assertIn(
                "- Budget: No allowance reported (PAYG: enabled)",
                self.plugin.format_status_report(allowance_unknown_payload),
            )

            ansi_status = dict(
                status_payload,
                activeModel="\x1b[31mmodel\u202ename\x1b[0m",
                subscription={"planName": "Pro\x1b[31m\u202ePlan", "vibePaygEnabled": True},
                budget={
                    "hasAllowance": True,
                    "usagePercentage": 10.0,
                    "resetAt": "2027-01-01\x1b[0m",
                    "paygEnabled": True,
                    "windows": [{"name": "week\u202e1\x1b[31m", "usagePercentage": 5.0, "resetsAt": None}],
                },
            )
            rendered_ansi_status = self.plugin.format_status_report(ansi_status)
            self.assertNotIn("\x1b", rendered_ansi_status)
            self.assertNotIn("\u202e", rendered_ansi_status)

            ansi_models = [
                {"id": "\x1b[31mmistral\u202e-test\x1b[0m", "contextLength": 4096, "supportsImages": False},
                {"id": "\x1b\u202e   ", "contextLength": 4096, "supportsImages": False},
            ]
            rendered_ansi_models = self.plugin.format_models_report(ansi_models)
            self.assertNotIn("\x1b", rendered_ansi_models)
            self.assertNotIn("\u202e", rendered_ansi_models)
            self.assertEqual(len(self.plugin._sanitize_models_payload(ansi_models)), 1)

            # Models
            with patch.object(self.extras, "call_models", return_value=models_payload):
                out = self.plugin._handle_vibe_status_slash("models")
                self.assertIn("mistral-medium-latest", out)
                self.assertIn("131072", out)
                self.assertIn("images", out)
                self.assertIn("devstral-small-latest", out)
                self.assertIn("No models reported.", self.plugin.format_models_report([]))

            # Doctor
            with patch.object(self.extras, "run_doctor", return_value=(0, "all good")):
                out = self.plugin._handle_vibe_status_slash("doctor")
                self.assertIn("0", out)
                self.assertIn("all good", out)

            # Unknown subcommand (and non-str) MUST NOT echo argument.
            bad_secret = "SECRET-UNKNOWN-SUBCMD-555"
            out = self.plugin._handle_vibe_status_slash(bad_secret)
            self.assertEqual(out, "Usage: /vibe-status [quota|models|doctor]")
            self.assertNotIn(bad_secret, out)
            out_nonstr = self.plugin._handle_vibe_status_slash([bad_secret])
            self.assertEqual(out_nonstr, "Usage: /vibe-status [quota|models|doctor]")
            self.assertNotIn(bad_secret, out_nonstr)

            # Exceptions never raise.
            with patch.object(self.extras, "call_status", side_effect=self.extras.ExtrasNotStarted("boom")):
                out = self.plugin._handle_vibe_status_slash("quota")
                self.assertIn("--doctor", out)

    def test_vibe_status_cli_flags_json_no_billing_models_doctor(self):
        parser = argparse.ArgumentParser(prog="vibe-status")
        self.plugin._setup_vibe_status_cli(parser)

        status_payload = {
            "vibeVersion": "3.2.7",
            "backend": "mistral",
            "activeModel": "mistral-medium-latest",
            "modelsCount": 3,
            "endpointHost": "https://api.mistral.ai",
            "signedIn": True,
            "authReason": None,
            "billingAvailable": False,
            "subscription": None,
            "budget": None,
            "api_key": {"preview": "sk-...NOPE"},
        }
        models_payload = [{"id": "mistral-medium-latest", "contextLength": 131072, "supportsImages": True}]

        def run_cli(argv):
            args = parser.parse_args(argv)
            stdout, stderr = io.StringIO(), io.StringIO()
            with patch.object(sys, "stdout", stdout), patch.object(sys, "stderr", stderr):
                code = self.plugin._run_vibe_status_cli(args)
            return code, stdout.getvalue(), stderr.getvalue()

        # Foreign profile -> exit 1, error on stderr.
        with patch.object(self.extras, "pool_home", return_value=None):
            code, out, err = run_cli([])
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertIn("local launch profile", err)

        with patch.object(self.extras, "pool_home", return_value="/home/local"):
            # Default status + --json + --no-billing (strips unexpected api_key field)
            with patch.object(self.extras, "call_status", return_value=status_payload) as mock_status:
                code, out, err = run_cli(["--json", "--no-billing"])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            mock_status.assert_called_once_with(include_billing=False)
            parsed = json.loads(out)
            self.assertEqual(parsed["vibeVersion"], "3.2.7")
            self.assertNotIn("api_key", parsed)
            self.assertNotIn("sk-...NOPE", out)

            # Formatted text status
            with patch.object(self.extras, "call_status", return_value=status_payload):
                code, out, err = run_cli([])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertIn("Mistral Vibe status", out)

            # --models text and JSON
            with patch.object(self.extras, "call_models", return_value=models_payload):
                code, out, err = run_cli(["--models"])
                self.assertEqual(code, 0)
                self.assertEqual(err, "")
                self.assertIn("mistral-medium-latest", out)
                code, out_json, err = run_cli(["--models", "--json"])
                self.assertEqual(code, 0)
                self.assertEqual(json.loads(out_json), {"models": models_payload})

            # --doctor returns doctor's exit code (text and JSON)
            with patch.object(self.extras, "run_doctor", return_value=(78, "check failed")):
                code, out, err = run_cli(["--doctor"])
                self.assertEqual(code, 78)
                self.assertEqual(err, "")
                self.assertIn("check failed", out)
                code, out_json, err = run_cli(["--doctor", "--json"])
                self.assertEqual(code, 78)
                self.assertEqual(json.loads(out_json), {"exitCode": 78, "output": "check failed"})

            # Error path writes to stderr and exits 1 without leaking secrets.
            secret = "SECRET-CLI-BOOM"
            with patch.object(self.extras, "call_status", side_effect=RuntimeError(secret)):
                code, out, err = run_cli([])
                self.assertEqual(code, 1)
                self.assertEqual(out, "")
                self.assertIn("RuntimeError", err)
                self.assertNotIn(secret, err)

    def test_register_honors_config_toggles(self):
        def collect(config):
            recorded = {"web": [], "tools": [], "commands": [], "cli": []}
            ctx = types.SimpleNamespace(
                get_config=lambda key, default=None: config.get(key, default),
                register_web_search_provider=lambda p: recorded["web"].append(p),
                register_tool=lambda **kw: recorded["tools"].append(kw),
                register_command=lambda name, **kw: recorded["commands"].append((name, kw)),
                register_cli_command=lambda **kw: recorded["cli"].append(kw),
            )
            self.plugin.register(ctx)
            return recorded

        # Default (empty config) -> all enabled.
        rec = collect({})
        self.assertEqual(len(rec["web"]), 1)
        self.assertIsInstance(rec["web"][0], self.plugin.MistralACPWebSearchProvider)
        self.assertEqual(len(rec["tools"]), 1)
        tool_kw = rec["tools"][0]
        self.assertEqual(tool_kw["name"], "mistral_ocr")
        self.assertEqual(tool_kw["toolset"], "mistral_ocr")
        self.assertIs(tool_kw["schema"], self.plugin.MISTRAL_OCR_SCHEMA)
        self.assertEqual(tool_kw["description"], self.plugin.MISTRAL_OCR_SCHEMA["description"])
        self.assertIs(tool_kw["handler"], self.plugin._handle_mistral_ocr)
        self.assertIs(tool_kw["check_fn"], self.plugin._is_available)
        self.assertEqual(tool_kw["requires_env"], [])
        self.assertFalse(tool_kw["is_async"])
        self.assertEqual(tool_kw["emoji"], "📄")
        self.assertEqual(len(rec["commands"]), 1)
        cmd_name, cmd_kw = rec["commands"][0]
        self.assertEqual(cmd_name, "vibe-status")
        self.assertIs(cmd_kw["handler"], self.plugin._handle_vibe_status_slash)
        self.assertEqual(cmd_kw["args_hint"], "[quota|models|doctor]")
        self.assertEqual(cmd_kw["argument_mode"], "options")
        self.assertEqual(cmd_kw["busy_policy"], "dispatch")
        self.assertEqual(len(rec["cli"]), 1)
        self.assertEqual(rec["cli"][0]["name"], "vibe-status")
        self.assertIs(rec["cli"][0]["setup_fn"], self.plugin._setup_vibe_status_cli)
        self.assertIs(rec["cli"][0]["handler_fn"], self.plugin._run_vibe_status_cli)

        # Explicit None stays enabled.
        rec_none = collect({
            "enable_web_search": None,
            "enable_web_extract": None,
            "enable_ocr": None,
            "enable_status": None,
        })
        self.assertEqual((len(rec_none["web"]), len(rec_none["tools"]), len(rec_none["commands"]), len(rec_none["cli"])), (1, 1, 1, 1))
        self.assertTrue(rec_none["web"][0].supports_search())
        self.assertTrue(rec_none["web"][0].supports_extract())

        # Disable each flag individually.
        rec_no_ws = collect({"enable_web_search": False})
        self.assertEqual((len(rec_no_ws["web"]), len(rec_no_ws["tools"]), len(rec_no_ws["commands"]), len(rec_no_ws["cli"])), (1, 1, 1, 1))
        self.assertFalse(rec_no_ws["web"][0].supports_search())
        self.assertTrue(rec_no_ws["web"][0].supports_extract())

        rec_no_extract = collect({"enable_web_extract": False})
        self.assertEqual((len(rec_no_extract["web"]), len(rec_no_extract["tools"]), len(rec_no_extract["commands"]), len(rec_no_extract["cli"])), (1, 1, 1, 1))
        self.assertTrue(rec_no_extract["web"][0].supports_search())
        self.assertFalse(rec_no_extract["web"][0].supports_extract())

        rec_no_web = collect({"enable_web_search": False, "enable_web_extract": False})
        self.assertEqual((len(rec_no_web["web"]), len(rec_no_web["tools"]), len(rec_no_web["commands"]), len(rec_no_web["cli"])), (0, 1, 1, 1))

        rec_no_ocr = collect({"enable_ocr": False})
        self.assertEqual((len(rec_no_ocr["web"]), len(rec_no_ocr["tools"]), len(rec_no_ocr["commands"]), len(rec_no_ocr["cli"])), (1, 0, 1, 1))

        rec_no_status = collect({"enable_status": False})
        self.assertEqual((len(rec_no_status["web"]), len(rec_no_status["tools"]), len(rec_no_status["commands"]), len(rec_no_status["cli"])), (1, 1, 0, 0))

    def test_ocr_file_safety_denies_without_opening_or_echoing(self):
        secret_path = self.tmp / "secret_creds.env"
        secret_path.write_bytes(b"%PDF-1.4\nSECRET\n")
        fake_safety = types.ModuleType("agent.file_safety")
        seen_paths = []

        def fake_block(path_str):
            seen_paths.append(path_str)
            return f"Access denied: {path_str} is a secret file"

        fake_safety.get_read_block_error = fake_block
        with patch.dict(sys.modules, {"agent.file_safety": fake_safety}), \
                patch.object(self.extras, "pool_home", return_value="/home/local"), \
                patch.object(self.extras, "call_ocr", side_effect=AssertionError("must not call")), \
                patch("builtins.open", side_effect=AssertionError("must not open")):
            raw = self.plugin._handle_mistral_ocr({"file_path": str(secret_path)})
        res = json.loads(raw)
        self.assertEqual(seen_paths, [str(secret_path)])
        self.assertFalse(res["success"])
        self.assertEqual(res["error"], "Access to OCR file path is denied")
        self.assertNotIn(str(secret_path), raw)
        self.assertNotIn("secret_creds.env", raw)

        # Transitive ImportError inside get_read_block_error must fail closed, never open file.
        def broken_block(path_str):
            raise ModuleNotFoundError("No module named 'ruamel'")

        fake_safety.get_read_block_error = broken_block
        with patch.dict(sys.modules, {"agent.file_safety": fake_safety}), \
                patch.object(self.extras, "pool_home", return_value="/home/local"), \
                patch.object(self.extras, "call_ocr", side_effect=AssertionError("must not call")), \
                patch("builtins.open", side_effect=AssertionError("must not open")):
            raw_err = self.plugin._handle_mistral_ocr({"file_path": str(secret_path)})
        res_err = json.loads(raw_err)
        self.assertFalse(res_err["success"])
        self.assertEqual(res_err["error"], "Mistral Vibe OCR failed (ModuleNotFoundError)")
        self.assertNotIn(str(secret_path), raw_err)
        self.assertNotIn("secret_creds.env", raw_err)
        self.assertNotIn("ruamel", raw_err)

    def test_web_fetch_url_validation_and_call_web_fetch(self):
        self.assertEqual(self.extras.WEB_FETCH_RPC, "_hermes/v1/web_fetch")
        self.assertEqual(self.extras.MAX_WEB_FETCH_URLS, 10)
        self.assertEqual(self.extras.DEFAULT_WEB_FETCH_MAX_CHARS, 100_000)
        self.assertEqual(self.extras.MAX_WEB_FETCH_MAX_CHARS, 500_000)
        self.assertEqual(self.extras.DEFAULT_WEB_FETCH_TIMEOUT, 30.0)

        self.assertEqual(self.extras.validate_web_fetch_url("https://example.com/a"), "https://example.com/a")
        self.assertEqual(self.extras.validate_web_fetch_url("http://example.com/b"), "http://example.com/b")
        for bad in (
            "file:///etc/passwd",
            "https://user:pass@example.com/",
            "http://localhost/",
            "http://127.0.0.1/",
            "http://10.0.0.1/",
            "http://169.254.169.254/",
            "http://100.64.0.1/",
            "http://0x7f000001/",
            "http://0177.0.0.1/",
            "http://2130706433/",
            "http://[::ffff:127.0.0.1]/",
            "https://example.com/\u200bx",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    self.extras.validate_web_fetch_url(bad)
                self.assertNotIn(bad, str(ctx.exception))

        # Fail closed when pool_home() is None.
        with patch.object(self.extras, "pool_home", return_value=None), \
                patch.object(self.extras, "resolve_launcher", return_value="/usr/bin/true"):
            with self.assertRaises(RuntimeError):
                self.extras.call_web_fetch(["https://example.com/"])

        seen_requests = []

        class _FetchWorker:
            def __init__(self):
                self.session = {"sessionId": "wf-sess"}

            def request(self, method, params, *, deadline):
                seen_requests.append((method, params))
                return {
                    "results": [
                        {"url": "https://example.com/1", "title": "One", "content": "Hello"},
                        {"url": "https://example.com/2", "title": "", "content": "", "error": "HTTP 404 from origin\u200b"},
                    ]
                }

        from contextlib import contextmanager

        @contextmanager
        def fake_lease(home, launcher, deadline):
            yield _FetchWorker()

        with patch.object(self.extras, "pool_home", return_value="/home/local"), \
                patch.object(self.extras, "resolve_launcher", return_value="/usr/bin/true"), \
                patch.object(self.extras, "_lease_worker", fake_lease):
            items = self.extras.call_web_fetch(
                ["https://example.com/1", "https://example.com/2"],
                max_chars=500,
                timeout=15.0,
            )
            with self.assertRaises(ValueError):
                self.extras.call_web_fetch(["https://example.com/1"], max_chars=True)
            with self.assertRaises(ValueError):
                self.extras.call_web_fetch([f"https://example.com/{i}" for i in range(11)])

        self.assertEqual(seen_requests, [(
            "_hermes/v1/web_fetch",
            {
                "sessionId": "wf-sess",
                "urls": ["https://example.com/1", "https://example.com/2"],
                "maxChars": 500,
                "timeout": 15.0,
            },
        )])
        self.assertEqual(items, [
            {"url": "https://example.com/1", "title": "One", "content": "Hello"},
            {"url": "https://example.com/2", "title": "", "content": "", "error": "HTTP 404 from origin"},
        ])

    def test_web_search_provider_extract_contract(self):
        provider = self.plugin.MistralACPWebSearchProvider()
        self.assertTrue(provider.supports_search())
        self.assertTrue(provider.supports_extract())
        search_only = self.plugin.MistralACPWebSearchProvider(search_enabled=True, extract_enabled=False)
        self.assertTrue(search_only.supports_search())
        self.assertFalse(search_only.supports_extract())
        extract_only = self.plugin.MistralACPWebSearchProvider(search_enabled=False, extract_enabled=True)
        self.assertFalse(extract_only.supports_search())
        self.assertTrue(extract_only.supports_extract())

        self.assertEqual(provider.extract([]), [])
        self.assertEqual(provider.extract("not-a-list"), [])

        # Fail closed when pool_home() is None.
        with patch.object(self.extras, "pool_home", return_value=None), \
                patch.object(self.extras, "call_web_fetch", side_effect=AssertionError("must not call")):
            denied = provider.extract(["https://example.com/a", 123])
        self.assertEqual(denied, [
            {"url": "https://example.com/a", "title": "", "content": "", "error": self.plugin._LOCAL_PROFILE_ERROR},
            {"url": "", "title": "", "content": "", "error": self.plugin._LOCAL_PROFILE_ERROR},
        ])

        # Mixed valid + SSRF-blocked + >10 valid URLs preserves order, chunks by 10, clamps max_chars.
        urls = ["http://127.0.0.1/secret"] + [f"https://example.com/p{i}" for i in range(12)] + ["file:///etc/passwd"]
        seen_chunks = []

        def fake_call_web_fetch(chunk, *, max_chars=100_000, timeout=30.0):
            seen_chunks.append((list(chunk), max_chars))
            out = []
            for u in chunk:
                if u.endswith("/p3"):
                    out.append({"url": u, "title": "", "content": "", "error": "HTTP 404 from origin"})
                else:
                    out.append({"url": u, "title": f"T-{u[-2:]}", "content": f"Body-{u}"})
            return out

        with patch.object(self.extras, "pool_home", return_value="/home/local"), \
                patch.object(self.extras, "call_web_fetch", side_effect=fake_call_web_fetch):
            results = provider.extract(urls, max_chars=999_999)

        self.assertEqual(len(seen_chunks), 2)
        self.assertEqual(len(seen_chunks[0][0]), 10)
        self.assertEqual(len(seen_chunks[1][0]), 2)
        self.assertEqual(seen_chunks[0][1], 500_000)
        self.assertEqual(seen_chunks[1][1], 500_000)
        self.assertEqual([r["url"] for r in results], urls)
        self.assertEqual(results[0], {
            "url": "http://127.0.0.1/secret",
            "title": "",
            "content": "",
            "error": "Web fetch URL host is not allowed",
        })
        self.assertEqual(results[-1], {
            "url": "file:///etc/passwd",
            "title": "",
            "content": "",
            "error": "Invalid web fetch URL",
        })
        self.assertEqual(results[1], {
            "url": "https://example.com/p0",
            "title": "T-p0",
            "content": "Body-https://example.com/p0",
            "raw_content": "Body-https://example.com/p0",
            "metadata": {"sourceURL": "https://example.com/p0", "title": "T-p0"},
        })
        self.assertEqual(results[4], {
            "url": "https://example.com/p3",
            "title": "",
            "content": "",
            "error": "HTTP 404 from origin",
        })

        # Batch RPC exception maps cleanly without crashing or leaking secret text.
        with patch.object(self.extras, "pool_home", return_value="/home/local"), \
                patch.object(self.extras, "call_web_fetch", side_effect=RuntimeError("SECRET-WF-BOOM")):
            failed = provider.extract(["https://example.com/only"])
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["url"], "https://example.com/only")
        self.assertNotIn("SECRET-WF-BOOM", failed[0]["error"])
        self.assertIn("RuntimeError", failed[0]["error"])


class ExtrasSharedWorkerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _make_exec(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return str(path)

    def test_lease_worker_borrows_shared_profile_sanitizes_and_falls_back(self):
        from contextlib import contextmanager

        extras = _load_acp_extras()
        launcher = self._make_exec(self.tmp / "vibe-acp-local")
        symlink_launcher = self.tmp / "vibe-acp-link"
        symlink_launcher.symlink_to(launcher)
        other_launcher = self._make_exec(self.tmp / "other-vibe")

        borrowed_calls = []
        enter_exc = None
        req_exc = None

        class SharedWorker:
            def __init__(self):
                self.session = {"sessionId": "shared-extras"}

            def request(self, method, params, *, deadline):
                if req_exc is not None:
                    raise req_exc
                if method == extras.WEB_SEARCH_RPC:
                    return {"query": params["query"], "answer": "ok", "sources": [], "model": "m"}
                if method == extras.OCR_RPC:
                    return {"model": "ocr", "pageCount": 0, "pages": [], "markdown": "", "pagesProcessed": 0}
                if method == extras.STATUS_RPC:
                    return {"signedIn": True}
                if method == extras.MODELS_RPC:
                    return {"models": [{"id": "m1", "contextLength": 4096, "supportsImages": True}]}
                return {}

        class VibeNotStarted(RuntimeError):
            pass

        class VibeBackendError(RuntimeError):
            def __init__(self, msg, status_code, body):
                super().__init__(msg)
                self.status_code = status_code
                self.body = body

        class VibeConnectionError(RuntimeError):
            pass

        @contextmanager
        def lease_shared_worker(*, deadline, requested_model=None, stream=None, cwd=None):
            borrowed_calls.append({"deadline": deadline, "cwd": cwd})
            if enter_exc is not None:
                raise enter_exc
            yield SharedWorker()

        profile = types.SimpleNamespace(
            process_command=str(symlink_launcher),
            lease_shared_worker=lease_shared_worker,
        )
        fake_providers = types.ModuleType("providers")
        fake_providers.get_provider_profile = lambda name: profile if name == "mistral-acp" else None

        with patch.dict(sys.modules, {"providers": fake_providers}), \
                patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": ""}, clear=False), \
                patch.object(extras, "pool_home", return_value=str(self.tmp)), \
                patch.object(extras, "resolve_launcher", return_value=launcher):
            self.assertEqual(extras.call_web_search("q")["answer"], "ok")
            self.assertEqual(extras.call_ocr(document_url="https://example.com/a.pdf")["model"], "ocr")
            self.assertTrue(extras.call_status()["signedIn"])
            self.assertEqual(extras.call_models()[0]["id"], "m1")
            self.assertEqual(len(borrowed_calls), 4)

            enter_exc = VibeNotStarted("secret raw path")
            with self.assertRaises(extras.ExtrasNotStarted) as ctx:
                extras.call_models()
            self.assertNotIn("secret raw path", str(ctx.exception))
            enter_exc = None

            req_exc = VibeBackendError(
                "HTTP 401: Bearer sk-secret-999\u200b\nbad",
                401,
                {"error": {
                    "message": "Bearer sk-secret-999\x00oops",
                    "type": "auth\u200berror",
                    "code": "401",
                    "extra_secret": "SHOULD_DROP",
                }},
            )
            with self.assertRaises(extras.ExtrasBackendError) as ctx:
                extras.call_status()
            self.assertEqual(ctx.exception.status_code, 401)
            self.assertNotIn("sk-secret-999", str(ctx.exception))
            self.assertNotIn("sk-secret-999", str(ctx.exception.body))
            self.assertNotIn("SHOULD_DROP", str(ctx.exception.body))
            self.assertNotIn("\u200b", str(ctx.exception))
            self.assertNotIn("\x00", str(ctx.exception.body))
            self.assertIn("Bearer [redacted]", str(ctx.exception))

            req_exc = VibeConnectionError("conn Bearer sk-conn-123\ndown")
            with self.assertRaises(extras.ExtrasConnectionError) as ctx:
                extras.call_web_search("q")
            self.assertNotIn("sk-conn-123", str(ctx.exception))
            self.assertIn("Bearer [redacted]", str(ctx.exception))
            req_exc = None

            calls_before = len(borrowed_calls)
            with patch.dict(os.environ, {"MISTRAL_ACP_LAUNCHER": launcher}, clear=False), \
                    patch.object(extras, "ExtrasWorker", return_value=FakeWorker(session_id="override-fb")):
                with extras._lease_worker(str(self.tmp), launcher, monotonic() + 5.0) as w:
                    self.assertEqual(w.session["sessionId"], "override-fb")
            extras.POOL.close()

            for alt_profile in (
                types.SimpleNamespace(process_command=other_launcher, lease_shared_worker=lease_shared_worker),
                types.SimpleNamespace(process_command=launcher),
            ):
                with patch.dict(fake_providers.__dict__, {"get_provider_profile": lambda name, p=alt_profile: p}), \
                        patch.object(extras, "ExtrasWorker", return_value=FakeWorker(session_id="alt-fb")):
                    with extras._lease_worker(str(self.tmp), launcher, monotonic() + 5.0) as w:
                        self.assertEqual(w.session["sessionId"], "alt-fb")
                extras.POOL.close()
            self.assertEqual(len(borrowed_calls), calls_before)


if __name__ == "__main__":
    unittest.main()

