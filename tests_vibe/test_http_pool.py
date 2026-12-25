"""Tests for Vibe http_transport_pool reuse and isolated vibe_ext/ facade loading."""
import asyncio
import dataclasses
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent


def setUpModule():
    global VNC, VibeAcpAgent, Adapter, RequestError
    global LocalRuntimeAdapterConfig, ProviderCredentialSnapshot
    global UNUSED_SYNC_HTTP_CLIENT
    home = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, home, True)
    os.environ["VIBE_HOME"] = home
    os.environ["VIBE_TEST_DISABLE_KEYRING"] = "1"
    VNC = importlib.import_module("vibe_native_completion")
    VibeAcpAgent = importlib.import_module("vibe.acp.agent").VibeAcpAgent
    RequestError = importlib.import_module("acp").RequestError
    Adapter = importlib.import_module(
        "vibe.app_server._unified_harness_backend_adapter"
    ).UnifiedHarnessBackendAdapter
    runtime_cfg = importlib.import_module("mistralai_vibe_local_harness.vibe._runtime_config")
    creds = importlib.import_module("mistralai_vibe_local_harness.vibe._credentials")
    LocalRuntimeAdapterConfig = runtime_cfg.LocalRuntimeAdapterConfig
    ProviderCredentialSnapshot = creds.ProviderCredentialSnapshot
    mistral_mod = importlib.import_module("mistralai_vibe_local_harness.vibe.adapters.mistral")
    UNUSED_SYNC_HTTP_CLIENT = mistral_mod.UNUSED_SYNC_HTTP_CLIENT


class FakeCredentials:
    def __init__(self, snapshot):
        self._snapshot = snapshot

    async def resolve(self):
        return self._snapshot

    async def reject(self, **kwargs):
        pass


class FakePool:
    def __init__(self, yielded_client=None):
        self.calls = []
        self.exited = False
        self.yielded_client = yielded_client or SimpleNamespace(tag="pooled")

    @asynccontextmanager
    async def borrow_client(self, **kwargs):
        self.calls.append(kwargs)
        try:
            yield self.yielded_client
        finally:
            self.exited = True


class FakeFallbackClient:
    def __init__(self, instances):
        self.instances = instances

    def __call__(self, **kwargs):
        rec = SimpleNamespace(kwargs=kwargs, entered=False, exited=False, tag="fallback")
        self.instances.append(rec)

        class Ctx:
            async def __aenter__(self):
                rec.entered = True
                return rec

            async def __aexit__(self, *args):
                rec.exited = True
                return False

        return Ctx()


class FakeOcrMistral:
    def __init__(self, instances):
        self.instances = instances

    def __call__(self, **kwargs):
        rec = SimpleNamespace(kwargs=kwargs)
        self.instances.append(rec)

        async def process_async(**ckwargs):
            page = SimpleNamespace(index=0, markdown="ok", header=None, footer=None)
            return SimpleNamespace(
                model="mistral-ocr-latest",
                pages=[page],
                usage_info=SimpleNamespace(pages_processed=1),
            )

        return SimpleNamespace(ocr=SimpleNamespace(process_async=process_async))


def make_config(pool, *, enable_system_trust_store=True, client_certificate=None):
    snapshot = ProviderCredentialSnapshot(
        token="KEYMARK-test",
        headers={"authorization": "Bearer KEYMARK-test"},
        follow_redirects=False,
        revision="rev-1",
    )
    fields = {f.name: f for f in dataclasses.fields(LocalRuntimeAdapterConfig) if f.init}
    values = {}
    for name, field in fields.items():
        if field.default is not dataclasses.MISSING:
            values[name] = field.default
        elif field.default_factory is not dataclasses.MISSING:
            values[name] = field.default_factory()
        else:
            values[name] = None
    values.update(
        provider="mistral",
        backend="mistral",
        api_style="chat_completions",
        base_url="http://127.0.0.1:9/v1",
        credentials=FakeCredentials(snapshot),
        model="mistral-5-0-flash",
        temperature=0.0,
        thinking="none",
        active_model_alias="mistral-5-0-flash",
        retry_max_elapsed_time_s=60.0,
        timeout_s=120.0,
        http_transport_pool=pool,
    )
    if "enable_system_trust_store" in fields:
        values["enable_system_trust_store"] = enable_system_trust_store
    if "client_certificate" in fields:
        values["client_certificate"] = client_certificate
    return LocalRuntimeAdapterConfig(**values)


class HttpPoolReuseTest(unittest.TestCase):
    def setUp(self):
        self.orig_init = Adapter.__init__
        self.orig_mcp = Adapter._start_mcp_discovery
        self.addCleanup(setattr, Adapter, "__init__", self.orig_init)
        self.addCleanup(setattr, Adapter, "_start_mcp_discovery", self.orig_mcp)

    def _install_agent(self, session_id, config, *, mistral_cls=None, http_cls=None):
        class PatchedAgent:
            ext_method = None

            def _get_session(self, sid):
                if sid != session_id:
                    raise RequestError.invalid_params("unknown session")
                return SimpleNamespace(id=session_id, app_server=SimpleNamespace(resources=None))

        def fake_init(self_adapter, *args, **kwargs):
            self_adapter._session = SimpleNamespace(session_id=session_id)
            self_adapter._adapter_config = config

        Adapter.__init__ = fake_init
        if mistral_cls is not None and http_cls is not None:
            with patch("mistralai.client.Mistral", mistral_cls), \
                    patch("vibe.utils.http.VibeAsyncHTTPClient", http_cls):
                VNC.install(PatchedAgent)
        else:
            VNC.install(PatchedAgent)
        self._adapter = Adapter()
        return PatchedAgent()

    def test_borrow_http_client_uses_pool_when_present(self):
        httpx2 = importlib.import_module("httpx2")
        pool = FakePool()
        cert = object()
        cfg = SimpleNamespace(
            http_transport_pool=pool,
            enable_system_trust_store=True,
            client_certificate=cert,
        )
        fallback_calls = []

        async def run():
            async with VNC.borrow_http_client(
                cfg,
                timeout_s=12.5,
                follow_redirects=False,
                headers={"authorization": "Bearer KEYMARK-test"},
                httpx2_mod=httpx2,
                vibe_client_cls=FakeFallbackClient(fallback_calls),
                build_ssl_context_fn=lambda: "ssl",
                unused_sync_client=UNUSED_SYNC_HTTP_CLIENT,
            ) as (http_client, sync_client):
                self.assertIs(http_client, pool.yielded_client)
                self.assertIs(sync_client, UNUSED_SYNC_HTTP_CLIENT)

        asyncio.run(run())
        self.assertTrue(pool.exited)
        self.assertEqual(fallback_calls, [])
        self.assertEqual(len(pool.calls), 1)
        call = pool.calls[0]
        self.assertEqual(call["pool_class"], "completion")
        self.assertEqual(call["timeout"], httpx2.Timeout(12.5))
        self.assertTrue(call["use_system_trust_store"])
        self.assertIs(call["client_certificate"], cert)
        self.assertFalse(call["follow_redirects"])
        self.assertEqual(call["headers"], {"authorization": "Bearer KEYMARK-test"})

    def test_borrow_http_client_falls_back_when_pool_absent(self):
        httpx2 = importlib.import_module("httpx2")
        cfg = SimpleNamespace(http_transport_pool=None)
        fallback_calls = []

        async def run():
            async with VNC.borrow_http_client(
                cfg,
                timeout_s=7.0,
                follow_redirects=True,
                headers={"x-test": "1"},
                httpx2_mod=httpx2,
                vibe_client_cls=FakeFallbackClient(fallback_calls),
                build_ssl_context_fn=lambda: "fake-ssl-ctx",
                unused_sync_client=UNUSED_SYNC_HTTP_CLIENT,
            ) as (http_client, sync_client):
                self.assertEqual(http_client.tag, "fallback")
                self.assertIsNone(sync_client)

        asyncio.run(run())
        self.assertEqual(len(fallback_calls), 1)
        self.assertTrue(fallback_calls[0].entered)
        self.assertTrue(fallback_calls[0].exited)
        self.assertEqual(fallback_calls[0].kwargs["verify"], "fake-ssl-ctx")
        self.assertTrue(fallback_calls[0].kwargs["follow_redirects"])
        self.assertEqual(fallback_calls[0].kwargs["timeout"], httpx2.Timeout(7.0))

    def test_sdk_runner_passes_unused_sync_client_with_pool(self):
        pool = FakePool()
        cert = object()
        config = make_config(pool, enable_system_trust_store=True, client_certificate=cert)
        mistral_instances = []
        fallback_calls = []
        agent = self._install_agent(
            "sess-pool-1", config,
            mistral_cls=FakeOcrMistral(mistral_instances),
            http_cls=FakeFallbackClient(fallback_calls),
        )

        res = asyncio.run(agent.ext_method(VNC.OCR_METHOD, {
            "sessionId": "sess-pool-1",
            "documentUrl": "https://example.com/sample.pdf",
            "timeout": 15,
        }))

        self.assertEqual(res["pageCount"], 1)
        self.assertEqual(fallback_calls, [])
        self.assertEqual(len(pool.calls), 1)
        self.assertTrue(pool.exited)
        self.assertEqual(pool.calls[0]["pool_class"], "completion")
        self.assertEqual(pool.calls[0]["headers"]["authorization"], "Bearer KEYMARK-test")
        self.assertEqual(len(mistral_instances), 1)
        self.assertIs(mistral_instances[0].kwargs["async_client"], pool.yielded_client)
        self.assertIs(mistral_instances[0].kwargs["client"], UNUSED_SYNC_HTTP_CLIENT)

    def test_sdk_runner_omits_client_kwarg_without_pool(self):
        config = make_config(None)
        mistral_instances = []
        fallback_calls = []
        agent = self._install_agent(
            "sess-nopool-1", config,
            mistral_cls=FakeOcrMistral(mistral_instances),
            http_cls=FakeFallbackClient(fallback_calls),
        )

        res = asyncio.run(agent.ext_method(VNC.OCR_METHOD, {
            "sessionId": "sess-nopool-1",
            "documentUrl": "https://example.com/sample.pdf",
            "timeout": 15,
        }))

        self.assertEqual(res["pageCount"], 1)
        self.assertEqual(len(fallback_calls), 1)
        self.assertTrue(fallback_calls[0].exited)
        self.assertEqual(len(mistral_instances), 1)
        self.assertNotIn("client", mistral_instances[0].kwargs)

    def test_isolated_run_path_loads_install(self):
        script = (
            "import runpy, sys\n"
            "ns = runpy.run_path(sys.argv[1])\n"
            "assert callable(ns['install'])\n"
            "assert ns['METHOD'] == 'hermes/v1/complete'\n"
            "assert callable(ns['borrow_http_client'])\n"
            "print('ISOLATED_OK')\n"
        )
        with tempfile.TemporaryDirectory() as cwd:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", "-c", script, str(ROOT / "vibe_native_completion.py")],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=30,
                env={"PATH": "/usr/bin:/bin"},
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "ISOLATED_OK")

    def test_timeout_patch_is_dynamic_through_facade(self):
        pool = FakePool()
        config = make_config(pool)
        agent = self._install_agent("sess-timeout-1", config)
        seen = []

        class RecordingTimeout:
            def __init__(self, delay):
                seen.append(delay)
                self._cm = asyncio.timeout(delay)

            async def __aenter__(self):
                return await self._cm.__aenter__()

            async def __aexit__(self, *args):
                return await self._cm.__aexit__(*args)

        with patch.object(VNC, "_timeout", RecordingTimeout):
            res = asyncio.run(agent.ext_method(VNC.STATUS_METHOD, {
                "sessionId": "sess-timeout-1",
                "includeBilling": False,
                "timeout": 9,
            }))

        self.assertTrue(res["signedIn"])
        self.assertEqual(seen, [9.0])


if __name__ == "__main__":
    unittest.main()
