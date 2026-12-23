"""Unit tests for the standalone mistral-acp-extras plugin (manifest + ACP transport)."""
import ast
import base64
import importlib.util
import os
from pathlib import Path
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
        ]
        self.assertEqual([line for line in lines if line], expected_lines)

    def test_extras_import_hygiene_ast(self):
        self.assertTrue(ACP_EXTRAS_PATH.is_file(), "extras/acp_extras.py is missing")
        allowed_hermes_roots = {"agent", "hermes_constants", "hermes_scope", "providers"}
        parent_modules = {p.stem for p in ROOT.glob("*.py")}
        tree = ast.parse(ACP_EXTRAS_PATH.read_text(encoding="utf-8"), filename=str(ACP_EXTRAS_PATH))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertNotIn(top, parent_modules, f"imports parent module {alias.name}")
                    self.assertTrue(
                        top in sys.stdlib_module_names or top in allowed_hermes_roots,
                        f"imports disallowed module {alias.name}",
                    )
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "uses relative import")
                if node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, parent_modules, f"imports parent module {node.module}")
                    self.assertTrue(
                        top in sys.stdlib_module_names or top in allowed_hermes_roots,
                        f"imports disallowed module {node.module}",
                    )
        # Hermes core imports must remain lazy (not at module top level).
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], sys.stdlib_module_names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertIn(node.module.split(".")[0], sys.stdlib_module_names)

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


if __name__ == "__main__":
    unittest.main()
