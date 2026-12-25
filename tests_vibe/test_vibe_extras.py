"""Tests for hermes/v1/web_search, hermes/v1/ocr, and hermes/v1/status on the real Vibe 3.2.8 wheel."""
import asyncio
import base64
import dataclasses
import importlib
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

SECRET_QUERY = "KEYMARK-secret-web-query-do-not-echo"
SECRET_URL = "https://example.test/KEYMARK-secret-document.pdf"
SECRET_B64 = "KEYMARKnotvalidbase64$$$"
SECRET_NAME = "KEYMARK-secret-file.pdf"
SECRET_HEADER = "KEYMARK-bearer-header-token-9876"
SECRET_PREVIEW = "sk-****9876"
SECRET_EXC = "KEYMARK-unexpected-exception-body"


def setUpModule():
    global VNC, VibeAcpAgent, Adapter, InvalidRequestError, RequestError
    global LocalRuntimeAdapterConfig, ProviderCredentialSnapshot, ProviderAuthRequired
    global MistralError, httpx2, WEB_SEARCH_INSTRUCTIONS, UNSET
    home = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, home, True)
    os.environ["VIBE_HOME"] = home
    os.environ["VIBE_TEST_DISABLE_KEYRING"] = "1"
    VNC = importlib.import_module("vibe_native_completion")
    VibeAcpAgent = importlib.import_module("vibe.acp.agent").VibeAcpAgent
    InvalidRequestError = importlib.import_module("vibe.acp.exceptions").InvalidRequestError
    RequestError = importlib.import_module("acp").RequestError
    Adapter = importlib.import_module(
        "vibe.app_server._unified_harness_backend_adapter"
    ).UnifiedHarnessBackendAdapter
    runtime_cfg = importlib.import_module("mistralai_vibe_local_harness.vibe._runtime_config")
    creds = importlib.import_module("mistralai_vibe_local_harness.vibe._credentials")
    LocalRuntimeAdapterConfig = runtime_cfg.LocalRuntimeAdapterConfig
    ProviderCredentialSnapshot = creds.ProviderCredentialSnapshot
    ProviderAuthRequired = creds.ProviderAuthRequired
    MistralError = importlib.import_module("mistralai.client.errors").MistralError
    httpx2 = importlib.import_module("httpx2")
    WEB_SEARCH_INSTRUCTIONS = importlib.import_module(
        "vibe.app_server.web_tools._web_search"
    ).WEB_SEARCH_INSTRUCTIONS
    UNSET = importlib.import_module("mistralai.client.types.basemodel").UNSET


class FakeCredentials:
    def __init__(self, responses):
        self._responses = list(responses)
        self.resolve_calls = 0
        self.reject_calls = []

    async def resolve(self):
        idx = min(self.resolve_calls, len(self._responses) - 1)
        self.resolve_calls += 1
        return self._responses[idx]

    async def reject(self, *, observed_revision, reason):
        self.reject_calls.append((observed_revision, reason))


def make_snapshot(token=SECRET_HEADER, revision="rev-1", follow_redirects=True):
    return ProviderCredentialSnapshot(
        token=token,
        headers={"Authorization": f"Bearer {token}"},
        revision=revision,
        follow_redirects=follow_redirects,
    )


def make_config(credentials, base_url="https://api.mistral.ai/v1", backend="mistral",
                active_model_alias="mistral-small-latest"):
    fields = {f.name: f for f in dataclasses.fields(LocalRuntimeAdapterConfig) if f.init}
    defaults = {}
    for name, field in fields.items():
        if field.default is not dataclasses.MISSING:
            defaults[name] = field.default
        elif field.default_factory is not dataclasses.MISSING:
            defaults[name] = field.default_factory()
        else:
            defaults[name] = None
    defaults.update(
        provider="mistral",
        backend=backend,
        api_style="chat_completions",
        base_url=base_url,
        credentials=credentials,
        model="mistral-small-latest",
        temperature=0.0,
        thinking="none",
        active_model_alias=active_model_alias,
        retry_max_elapsed_time_s=60.0,
        timeout_s=120.0,
    )
    return LocalRuntimeAdapterConfig(**defaults)


def make_session(
    session_id="sess-extras",
    speech_api_base="https://speech-override.example.test",
    web_search_model="mistral-session-search",
    models=None,
):
    if models is None:
        models = [
            SimpleNamespace(alias="mistral-small-latest", requires=None),
            SimpleNamespace(alias="mistral-medium-latest", requires=None),
            SimpleNamespace(alias="gated-model", requires="api_key"),
            SimpleNamespace(alias="", requires=None),
        ]
    current = SimpleNamespace(
        speech=SimpleNamespace(provider=SimpleNamespace(api_base=speech_api_base)),
        tools=SimpleNamespace(web_search=SimpleNamespace(model=web_search_model)),
        models=models,
    )
    return SimpleNamespace(
        id=session_id,
        app_server=SimpleNamespace(resources=SimpleNamespace(config=SimpleNamespace(current=current))),
    )


def make_http_response(status_code, json_body=None, text=None, method="POST",
                       url="https://api.mistral.ai/v1/conversations"):
    req = httpx2.Request(method, url)
    if text is not None:
        content = text.encode("utf-8")
    elif json_body is not None:
        content = json.dumps(json_body).encode("utf-8")
    else:
        content = b""
    return httpx2.Response(
        status_code=status_code,
        content=content,
        headers={"content-type": "application/json"},
        request=req,
    )


def make_mistral_error(status_code, body='{"message":"boom","type":"err","code":"123"}'):
    req = httpx2.Request("POST", "https://api.mistral.ai/v1/ocr")
    res = httpx2.Response(status_code=status_code, content=body.encode("utf-8"), request=req)
    return MistralError("mistral error " + SECRET_EXC, res, body)


class FakeHttpClient:
    def __init__(self, instances, post_fn=None, get_fn=None):
        self.instances = instances
        self.post_fn = post_fn
        self.get_fn = get_fn

    def __call__(self, **kwargs):
        outer = self
        recorder = SimpleNamespace(
            kwargs=kwargs, entered=False, exited=False, post_calls=[], get_calls=[]
        )
        outer.instances.append(recorder)

        class _CM:
            async def __aenter__(self):
                recorder.entered = True
                return self

            async def __aexit__(self, exc_type, exc, tb):
                recorder.exited = True
                return False

            async def post(self, url, **pkwargs):
                recorder.post_calls.append((url, pkwargs))
                return await outer.post_fn(url, **pkwargs)

            async def get(self, url, **gkwargs):
                recorder.get_calls.append((url, gkwargs))
                return await outer.get_fn(url, **gkwargs)

        return _CM()


class FakeOcrMistral:
    def __init__(self, ocr_fn=None, instances=None):
        self.ocr_fn = ocr_fn
        self.instances = instances if instances is not None else []

    def __call__(self, **kwargs):
        recorder = SimpleNamespace(kwargs=kwargs, ocr_calls=[])
        self.instances.append(recorder)

        async def process_async(**ckwargs):
            recorder.ocr_calls.append(ckwargs)
            return await self.ocr_fn(**ckwargs)

        return SimpleNamespace(ocr=SimpleNamespace(process_async=process_async))


class ShortWatchdog:
    def __init__(self, secs):
        self._cm = asyncio.timeout(0.02)

    async def __aenter__(self):
        return await self._cm.__aenter__()

    async def __aexit__(self, *args):
        return await self._cm.__aexit__(*args)


class VibeExtrasTest(unittest.TestCase):
    def setUp(self):
        self.orig_init = Adapter.__init__
        self.orig_mcp = Adapter._start_mcp_discovery
        self.addCleanup(self._restore_adapter)

    def _restore_adapter(self):
        Adapter.__init__ = self.orig_init
        Adapter._start_mcp_discovery = self.orig_mcp

    def _make_patched_agent(self, session, config, mistral_cls=None, http_cls=None,
                            user_agent="vibe-test-ua"):
        class PatchedAgent(VibeAcpAgent):
            async def ext_method(self, method, params):
                raise RequestError.method_not_found(f"_{method}")

            def _get_session(self, session_id):
                if session_id != self._session.id:
                    raise InvalidRequestError("Unknown session")
                return self._session

        def stub_init(adapter_self, session_id, cfg):
            adapter_self._session = SimpleNamespace(session_id=session_id)
            adapter_self._adapter_config = cfg

        Adapter.__init__ = stub_init
        mistral_target = mistral_cls if mistral_cls is not None else FakeOcrMistral()
        http_target = http_cls if http_cls is not None else FakeHttpClient([])
        with patch("mistralai.client.Mistral", mistral_target), \
                patch("vibe.utils.http.VibeAsyncHTTPClient", http_target), \
                patch("vibe.utils.http.get_user_agent", return_value=user_agent):
            VNC.install(PatchedAgent)
        agent = PatchedAgent.__new__(PatchedAgent)
        agent._session = session
        self._adapter = Adapter(session.id, config)
        return agent

    def test_platform_server_url_ignores_speech_override_and_strips_v_path(self):
        cfg = SimpleNamespace(base_url="http://127.0.0.1:8080/v1")
        self.assertEqual(VNC.platform_server_url(cfg), "http://127.0.0.1:8080")
        # audio_server_url honors speech override, platform_server_url ignores it (takes config only).
        sess = make_session(speech_api_base="https://speech-only.example.test")
        self.assertEqual(VNC.audio_server_url(cfg, sess), "https://speech-only.example.test")
        self.assertEqual(VNC.platform_server_url(cfg), "http://127.0.0.1:8080")

        cfg_v2 = SimpleNamespace(base_url="https://proxy.example.test/mistral/v2/chat/completions")
        self.assertEqual(VNC.platform_server_url(cfg_v2), "https://proxy.example.test/mistral")

        self.assertEqual(VNC.platform_server_url(SimpleNamespace(base_url="wss://api.mistral.ai")),
                         "https://api.mistral.ai")
        self.assertEqual(VNC.platform_server_url(SimpleNamespace()), "https://api.mistral.ai")
        self.assertEqual(VNC.platform_server_url(None), "https://api.mistral.ai")

    def test_validate_web_search_params_valid_clamp_and_rejections(self):
        self.assertEqual(
            VNC.validate_web_search_params({"query": "  latest mistral news  "}),
            {"query": "latest mistral news", "limit": 5, "model": None, "timeout": 120.0},
        )
        clamped = VNC.validate_web_search_params({
            "query": "q" * VNC.MAX_WEB_SEARCH_QUERY_CHARS,
            "limit": 50,
            "model": "mistral-medium-latest",
            "timeout": 45,
        })
        self.assertEqual(clamped["limit"], 20)
        self.assertEqual(clamped["model"], "mistral-medium-latest")
        self.assertEqual(clamped["timeout"], 45.0)
        self.assertEqual(
            VNC.validate_web_search_params({"query": "ok", "limit": 100})["limit"], 20
        )
        self.assertEqual(
            VNC.validate_web_search_params({"query": "ok", "limit": 1})["limit"], 1
        )

        bad_cases = [
            "not-a-dict",
            {},
            {"query": 123},
            {"query": "   \t\n  "},
            {"query": f"abc\x00{SECRET_QUERY}"},
            {"query": SECRET_QUERY * 100},
            {"query": "ok", "limit": 0},
            {"query": "ok", "limit": 101},
            {"query": "ok", "limit": True},
            {"query": "ok", "limit": False},
            {"query": "ok", "limit": 5.0},
            {"query": "ok", "limit": "5"},
            {"query": "ok", "model": f"bad {SECRET_QUERY}"},
            {"query": "ok", "model": ""},
            {"query": "ok", "timeout": True},
            {"query": "ok", "timeout": 0},
            {"query": "ok", "timeout": 3601},
            {"query": "ok", "timeout": float("nan")},
        ]
        for case in bad_cases:
            with self.subTest(case=list(case.keys()) if isinstance(case, dict) else case):
                with self.assertRaises(ValueError) as ctx:
                    VNC.validate_web_search_params(case)
                self.assertNotIn(SECRET_QUERY, str(ctx.exception))

    def test_validate_ocr_params_pdf_b64_image_b64_https_and_rejections(self):
        raw_pdf = b"%PDF-1.4 fake"
        pdf_b64 = base64.b64encode(raw_pdf).decode("ascii")
        res_pdf = VNC.validate_ocr_params({
            "documentBase64": f" {pdf_b64[:6]}\n\t{pdf_b64[6:]}\r\n",
            "mimeType": "APPLICATION/PDF",
            "fileName": r"C:\dir\..\report-1.pdf",
            "pages": "0,2-4",
            "tableFormat": "MARKDOWN",
            "extractHeader": True,
            "extractFooter": False,
            "model": "mistral-ocr-latest",
            "timeout": 60,
        })
        self.assertEqual(res_pdf["document_base64"], pdf_b64)
        self.assertIsNone(res_pdf["document_url"])
        self.assertEqual(res_pdf["mime_type"], "application/pdf")
        self.assertEqual(res_pdf["file_name"], "report-1.pdf")
        self.assertFalse(res_pdf["is_image"])
        self.assertEqual(res_pdf["pages"], "0,2-4")
        self.assertEqual(res_pdf["table_format"], "markdown")
        self.assertTrue(res_pdf["extract_header"])
        self.assertFalse(res_pdf["extract_footer"])
        self.assertEqual(res_pdf["model"], "mistral-ocr-latest")
        self.assertEqual(res_pdf["timeout"], 60.0)

        raw_img = b"\x89PNG\r\n\x1a\nfake"
        img_b64 = base64.b64encode(raw_img).decode("ascii")
        res_img = VNC.validate_ocr_params({
            "documentBase64": img_b64,
            "mimeType": "image/jpg",
            "fileName": "bad name\n.jpg",
            "pages": [0, 1, 10_000],
            "tableFormat": "html",
        })
        self.assertEqual(res_img["mime_type"], "image/jpeg")
        self.assertTrue(res_img["is_image"])
        self.assertEqual(res_img["file_name"], "document.jpg")
        self.assertEqual(res_img["pages"], [0, 1, 10_000])
        self.assertEqual(res_img["table_format"], "html")

        res_url = VNC.validate_ocr_params({
            "documentUrl": "  https://docs.example.test/paper.pdf  ",
            "isImage": False,
        })
        self.assertEqual(res_url["document_url"], "https://docs.example.test/paper.pdf")
        self.assertIsNone(res_url["document_base64"])
        self.assertFalse(res_url["is_image"])

        res_pub_ip = VNC.validate_ocr_params({"documentUrl": "https://93.184.216.34/doc.png", "isImage": True})
        self.assertEqual(res_pub_ip["document_url"], "https://93.184.216.34/doc.png")
        self.assertTrue(res_pub_ip["is_image"])

        # Raw base64 length MUST be checked BEFORE stripping ASCII whitespace.
        ws_padded_huge = (" " * (VNC.MAX_OCR_DOCUMENT_B64_BYTES + 1)) + pdf_b64
        decoded_too_big = base64.b64encode(b"\x00" * (VNC.MAX_OCR_DOCUMENT_BYTES + 1)).decode("ascii")
        self.assertLessEqual(len(decoded_too_big), VNC.MAX_OCR_DOCUMENT_B64_BYTES)

        bad_cases = [
            "not-a-dict",
            {},
            {"documentBase64": pdf_b64, "mimeType": "application/pdf", "documentUrl": SECRET_URL},
            {"mimeType": "application/pdf"},
            {"documentBase64": 123, "mimeType": "application/pdf"},
            {"documentBase64": "  \n\t ", "mimeType": "application/pdf"},
            {"documentBase64": SECRET_B64, "mimeType": "application/pdf"},
            {"documentBase64": ws_padded_huge, "mimeType": "application/pdf"},
            {"documentBase64": decoded_too_big, "mimeType": "application/pdf"},
            {"documentBase64": pdf_b64},
            {"documentBase64": pdf_b64, "mimeType": "text/plain"},
            {"documentBase64": pdf_b64, "mimeType": 42},
            {"documentUrl": 123},
            {"documentUrl": "   "},
            {"documentUrl": "https://example.test/" + "a" * 2048},
            {"documentUrl": "http://example.test/doc.pdf"},
            {"documentUrl": "file:///etc/passwd"},
            {"documentUrl": "data:application/pdf;base64," + pdf_b64},
            {"documentUrl": "https://user:pass@example.test/doc.pdf"},
            {"documentUrl": "https://@example.test/doc.pdf"},
            {"documentUrl": "https://localhost/doc.pdf"},
            {"documentUrl": "https://localhost./doc.pdf"},
            {"documentUrl": "https://sub.localhost/doc.pdf"},
            {"documentUrl": "https://127.0.0.1/doc.pdf"},
            {"documentUrl": "https://10.0.0.5/doc.pdf"},
            {"documentUrl": "https://172.16.0.1/doc.pdf"},
            {"documentUrl": "https://192.168.1.1/doc.pdf"},
            {"documentUrl": "https://100.64.0.1/doc.pdf"},
            {"documentUrl": "https://169.254.169.254/latest/meta-data"},
            {"documentUrl": "https://0.0.0.0/doc.pdf"},
            {"documentUrl": "https://224.0.0.1/doc.pdf"},
            {"documentUrl": "https://[::1]/doc.pdf"},
            {"documentUrl": "https://[::ffff:127.0.0.1]/doc.pdf"},
            {"documentUrl": "https://[::ffff:10.0.0.1]/doc.pdf"},
            {"documentUrl": "https://[fe80::1]/doc.pdf"},
            {"documentUrl": "https://[bad/doc.pdf"},
            {"documentUrl": "https://example.test/has space.pdf"},
            {"documentUrl": f"{SECRET_URL}\n"},
            {"documentUrl": f"{SECRET_URL}\x85"},
            {"documentUrl": "https://example.test/doc.pdf", "isImage": "yes"},
            {"documentUrl": "https://example.test/doc.pdf", "pages": ""},
            {"documentUrl": "https://example.test/doc.pdf", "pages": "0,abc"},
            {"documentUrl": "https://example.test/doc.pdf", "pages": "0,"},
            {"documentUrl": "https://example.test/doc.pdf", "pages": "1" * 101},
            {"documentUrl": "https://example.test/doc.pdf", "pages": []},
            {"documentUrl": "https://example.test/doc.pdf", "pages": [True]},
            {"documentUrl": "https://example.test/doc.pdf", "pages": [-1]},
            {"documentUrl": "https://example.test/doc.pdf", "pages": [10_001]},
            {"documentUrl": "https://example.test/doc.pdf", "pages": list(range(201))},
            {"documentUrl": "https://example.test/doc.pdf", "tableFormat": "csv"},
            {"documentUrl": "https://example.test/doc.pdf", "tableFormat": 12},
            {"documentUrl": "https://example.test/doc.pdf", "extractHeader": 1},
            {"documentUrl": "https://example.test/doc.pdf", "extractFooter": "true"},
            {"documentUrl": "https://example.test/doc.pdf", "model": f"bad {SECRET_NAME}"},
            {"documentUrl": "https://example.test/doc.pdf", "timeout": False},
        ]
        for case in bad_cases:
            with self.subTest(case=list(case.keys()) if isinstance(case, dict) else case):
                with self.assertRaises(ValueError) as ctx:
                    VNC.validate_ocr_params(case)
                msg = str(ctx.exception)
                for secret in (SECRET_URL, SECRET_B64, SECRET_NAME):
                    self.assertNotIn(secret, msg)

        with self.assertRaises(ValueError) as ctx:
            VNC.validate_web_search_params({"query": "ok", "timeout": 0})
        self.assertEqual(str(ctx.exception), "Invalid web search timeout")

        with self.assertRaises(ValueError) as ctx:
            VNC.validate_ocr_params({"documentUrl": "https://example.test/doc.pdf", "timeout": False})
        self.assertEqual(str(ctx.exception), "Invalid OCR timeout")

        for allowed_url in (
            "https://s3.eu-west-1.amazonaws.com/a.pdf",
            "https://93.184.216.34/a.pdf",
        ):
            with self.subTest(allowed_url=allowed_url):
                res = VNC.validate_ocr_params({"documentUrl": allowed_url})
                self.assertEqual(res["document_url"], allowed_url)

        for numeric_url in (
            "https://2130706433/a.pdf",
            "https://0x7f000001/a.pdf",
            "https://0177.0.0.1/a.pdf",
            "https://127.1/a.pdf",
            "https://0x7f.1/a.pdf",
        ):
            with self.subTest(numeric_url=numeric_url):
                with self.assertRaises(ValueError) as ctx:
                    VNC.validate_ocr_params({"documentUrl": numeric_url})
                self.assertEqual(str(ctx.exception), "OCR document URL host is not allowed")

    def test_validate_status_params_defaults_and_bounds(self):
        self.assertEqual(VNC.validate_status_params({}), {"include_billing": True, "timeout": 15.0})
        self.assertEqual(
            VNC.validate_status_params({"includeBilling": False, "timeout": 120}),
            {"include_billing": False, "timeout": 120.0},
        )
        self.assertEqual(
            VNC.validate_status_params({"timeout": 1})["timeout"], 1.0
        )
        for bad in (
            "not-a-dict",
            {"includeBilling": "true"},
            {"includeBilling": 1},
            {"timeout": True},
            {"timeout": 0},
            {"timeout": 121},
            {"timeout": float("nan")},
            {"timeout": float("inf")},
            {"timeout": "15"},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    VNC.validate_status_params(bad)

    def test_web_search_rpc_success_401_replay_memory_only_reject_and_errors(self):
        session = make_session(speech_api_base="https://speech-ignored.example.test")
        config = make_config(
            FakeCredentials([make_snapshot()]),
            base_url="http://127.0.0.1:9000/v1",
        )
        http_instances = []

        async def post_ok(url, **kwargs):
            return make_http_response(200, {
                "outputs": [
                    {"type": "tool.execution", "name": "web_search"},
                    {
                        "type": "message.output",
                        "content": [
                            {"type": "text", "text": "Answer text "},
                            {"type": "tool_reference", "title": "Ref 1", "url": "https://a.example/1"},
                            {"type": "tool_reference", "title": "Ref 2", "url": "https://b.example/2"},
                        ],
                    },
                ],
            })

        agent = self._make_patched_agent(
            session, config, http_cls=FakeHttpClient(http_instances, post_fn=post_ok)
        )
        res = asyncio.run(agent.ext_method(VNC.WEB_SEARCH_METHOD, {
            "sessionId": session.id,
            "query": "mistral vibe release",
            "limit": 1,
        }))
        self.assertEqual(res, {
            "query": "mistral vibe release",
            "answer": "Answer text",
            "sources": [{"title": "Ref 1", "url": "https://a.example/1"}],
            "model": "mistral-session-search",
        })
        self.assertEqual(len(http_instances), 1)
        self.assertTrue(http_instances[0].entered and http_instances[0].exited)
        self.assertFalse(http_instances[0].kwargs["follow_redirects"])
        url, pkwargs = http_instances[0].post_calls[0]
        self.assertEqual(url, "http://127.0.0.1:9000/v1/conversations")
        self.assertEqual(pkwargs["json"], {
            "model": "mistral-session-search",
            "instructions": WEB_SEARCH_INSTRUCTIONS,
            "tools": [{"type": "web_search"}],
            "inputs": "mistral vibe release",
            "store": False,
        })
        self.assertEqual(pkwargs["headers"]["user-agent"], "vibe-test-ua")
        self.assertEqual(pkwargs["headers"]["Authorization"], f"Bearer {SECRET_HEADER}")

        # Fallback model when session config has invalid/absent model.
        sess_default = make_session(web_search_model="bad model!")
        http_def = []
        agent_def = self._make_patched_agent(
            sess_default, make_config(FakeCredentials([make_snapshot()])),
            http_cls=FakeHttpClient(http_def, post_fn=post_ok),
        )
        res_def = asyncio.run(agent_def.ext_method(VNC.WEB_SEARCH_METHOD, {
            "sessionId": sess_default.id, "query": "fallback check",
        }))
        self.assertEqual(res_def["model"], VNC.DEFAULT_WEB_SEARCH_MODEL)

        # 401 replay succeeds once when revision changes.
        creds_changed = FakeCredentials([
            make_snapshot(token="tok-1", revision="rev-1"),
            make_snapshot(token="tok-2", revision="rev-2"),
        ])
        attempts = []

        async def post_retry(url, **kwargs):
            attempts.append(kwargs["headers"]["Authorization"])
            if len(attempts) == 1:
                return make_http_response(401, {"detail": "unauthorized " + SECRET_QUERY})
            return await post_ok(url, **kwargs)

        agent_retry = self._make_patched_agent(
            session, make_config(creds_changed),
            http_cls=FakeHttpClient([], post_fn=post_retry),
        )
        res_retry = asyncio.run(agent_retry.ext_method(VNC.WEB_SEARCH_METHOD, {
            "sessionId": session.id, "query": "retry ok",
        }))
        self.assertEqual(res_retry["answer"], "Answer text")
        self.assertEqual(attempts, ["Bearer tok-1", "Bearer tok-2"])
        self.assertEqual(creds_changed.reject_calls, [("rev-1", "http_unauthorized")])

        # 401 unchanged revision -> no replay, sanitized 401 error.
        creds_same = FakeCredentials([
            make_snapshot(token="tok-1", revision="rev-1"),
            make_snapshot(token="tok-1", revision="rev-1"),
        ])
        same_attempts = []

        async def post_401(url, **kwargs):
            same_attempts.append(1)
            return make_http_response(401, {"message": f"bad Bearer {SECRET_HEADER} for {SECRET_QUERY}"})

        agent_401 = self._make_patched_agent(
            session, make_config(creds_same),
            http_cls=FakeHttpClient([], post_fn=post_401),
        )
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_401.ext_method(VNC.WEB_SEARCH_METHOD, {
                "sessionId": session.id, "query": SECRET_QUERY,
            }))
        self.assertEqual(same_attempts, [1])
        self.assertEqual(ctx.exception.data, {
            "details": "Mistral API error",
            "backend": {
                "status": 401,
                "message": "Mistral API error (HTTP 401)",
                "type": None,
                "code": None,
            },
        })

        # Memory-only reply (missing tool.execution for web_search) is rejected.
        async def post_memory_only(url, **kwargs):
            return make_http_response(200, {
                "outputs": [{"type": "message.output", "content": "From memory"}],
            })

        agent_mem = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            http_cls=FakeHttpClient([], post_fn=post_memory_only),
        )
        with self.assertRaises(InvalidRequestError) as ctx:
            asyncio.run(agent_mem.ext_method(VNC.WEB_SEARCH_METHOD, {
                "sessionId": session.id, "query": "test",
            }))
        self.assertEqual(str(ctx.exception), "Mistral web search returned an unusable response")

        # Malformed JSON on 2xx.
        async def post_bad_json(url, **kwargs):
            return make_http_response(200, text="{not-json")

        agent_bad = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            http_cls=FakeHttpClient([], post_fn=post_bad_json),
        )
        with self.assertRaises(InvalidRequestError) as ctx:
            asyncio.run(agent_bad.ext_method(VNC.WEB_SEARCH_METHOD, {
                "sessionId": session.id, "query": "test",
            }))
        self.assertEqual(str(ctx.exception), "Mistral web search returned an unusable response")

        # Non-2xx sanitizes query and bearer tokens.
        async def post_429(url, **kwargs):
            return make_http_response(429, {
                "message": f"Rate limit on {SECRET_QUERY} Bearer {SECRET_HEADER}\nline2",
                "type": f"rate_limited {SECRET_QUERY}",
                "code": "1300",
            })

        agent_429 = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            http_cls=FakeHttpClient([], post_fn=post_429),
        )
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_429.ext_method(VNC.WEB_SEARCH_METHOD, {
                "sessionId": session.id, "query": SECRET_QUERY,
            }))
        self.assertEqual(ctx.exception.data["details"], "Mistral API error")
        self.assertEqual(ctx.exception.data["backend"]["status"], 429)
        self.assertEqual(ctx.exception.data["backend"]["code"], "1300")
        rendered = repr(ctx.exception.data)
        self.assertNotIn(SECRET_QUERY, rendered)
        self.assertNotIn(SECRET_HEADER, rendered)

        # Query spanning the 200-char truncation boundary and multi-space/control-normalized echo.
        spaced_query = "KEYMARK secret web query"
        async def post_boundary(url, **kwargs):
            return make_http_response(400, {
                "message": ("p" * 190) + "KEYMARK  secret\tweb\nquery tail",
                "type": ("t" * 190) + spaced_query,
                "code": ("c" * 190) + spaced_query,
            })

        agent_boundary = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            http_cls=FakeHttpClient([], post_fn=post_boundary),
        )
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_boundary.ext_method(VNC.WEB_SEARCH_METHOD, {
                "sessionId": session.id, "query": spaced_query,
            }))
        backend = ctx.exception.data["backend"]
        for field in ("message", "type", "code"):
            self.assertNotIn("KEYMARK", backend[field])
            self.assertLessEqual(len(backend[field]), 200)

        # ProviderAuthRequired, TransportError, watchdog timeout, unexpected exception.
        auth_req = ProviderAuthRequired(reason="missing_token", provider="mistral", message="sign in")
        agent_auth = self._make_patched_agent(
            session, make_config(FakeCredentials([auth_req])),
            http_cls=FakeHttpClient([]),
        )
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_auth.ext_method(VNC.WEB_SEARCH_METHOD, {
                "sessionId": session.id, "query": "hi",
            }))
        self.assertEqual(ctx.exception.data["backend"]["type"], "vibe_auth_required")

        async def post_net(url, **kwargs):
            raise httpx2.ConnectError(SECRET_EXC)

        agent_net = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            http_cls=FakeHttpClient([], post_fn=post_net),
        )
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_net.ext_method(VNC.WEB_SEARCH_METHOD, {
                "sessionId": session.id, "query": "hi",
            }))
        self.assertEqual(ctx.exception.data["details"], "Network error")
        self.assertNotIn(SECRET_EXC, repr(ctx.exception.data))

        async def post_hang(url, **kwargs):
            await asyncio.sleep(5)

        agent_hang = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            http_cls=FakeHttpClient([], post_fn=post_hang),
        )
        with patch.object(VNC, "_timeout", ShortWatchdog):
            with self.assertRaises(InvalidRequestError) as ctx:
                asyncio.run(agent_hang.ext_method(VNC.WEB_SEARCH_METHOD, {
                    "sessionId": session.id, "query": "slow", "timeout": 19,
                }))
        self.assertEqual(ctx.exception.data, {"timeout": "total", "seconds": 19.0})

        async def post_boom(url, **kwargs):
            raise RuntimeError(SECRET_EXC)

        agent_boom = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            http_cls=FakeHttpClient([], post_fn=post_boom),
        )
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_boom.ext_method(VNC.WEB_SEARCH_METHOD, {
                "sessionId": session.id, "query": "boom",
            }))
        self.assertEqual(ctx.exception.data, {"details": "Hermes web search failed (RuntimeError)"})
        self.assertNotIn(SECRET_EXC, repr(ctx.exception.data))

        agent_non_mistral = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()]), backend="other"),
            http_cls=FakeHttpClient([]),
        )
        with self.assertRaises(InvalidRequestError):
            asyncio.run(agent_non_mistral.ext_method(VNC.WEB_SEARCH_METHOD, {
                "sessionId": session.id, "query": "hi",
            }))

    def test_ocr_rpc_pdf_image_options_401_replay_and_errors(self):
        session = make_session(speech_api_base="https://speech-ignored.example.test")
        config = make_config(
            FakeCredentials([make_snapshot(follow_redirects=False)]),
            base_url="http://127.0.0.1:9091/v1",
        )
        pdf_b64 = base64.b64encode(b"%PDF-1.4").decode("ascii")
        img_b64 = base64.b64encode(b"\x89PNG").decode("ascii")
        mistral_instances = []

        async def ocr_multi(**kwargs):
            return SimpleNamespace(
                model="mistral-ocr-2505",
                pages=[
                    SimpleNamespace(index=0, markdown="Page zero", header="Hdr 0", footer=UNSET),
                    SimpleNamespace(index=2, markdown="Page two", header=None, footer="Ftr 2"),
                ],
                usage_info=SimpleNamespace(pages_processed=2),
            )

        agent = self._make_patched_agent(
            session, config, mistral_cls=FakeOcrMistral(ocr_fn=ocr_multi, instances=mistral_instances),
        )
        res_pdf = asyncio.run(agent.ext_method(VNC.OCR_METHOD, {
            "sessionId": session.id,
            "documentBase64": pdf_b64,
            "mimeType": "application/pdf",
            "fileName": "../../invoice.pdf",
            "pages": "0,2",
            "tableFormat": "markdown",
            "extractHeader": True,
            "extractFooter": True,
        }))
        self.assertEqual(res_pdf, {
            "model": "mistral-ocr-2505",
            "pageCount": 2,
            "pages": [
                {"index": 0, "markdown": "Page zero", "header": "Hdr 0", "footer": None},
                {"index": 2, "markdown": "Page two", "header": None, "footer": "Ftr 2"},
            ],
            "markdown": "<!-- page 0 -->\n\nPage zero\n\n<!-- page 2 -->\n\nPage two",
            "pagesProcessed": 2,
        })
        self.assertEqual(mistral_instances[0].kwargs["server_url"], "http://127.0.0.1:9091")
        call = mistral_instances[0].ocr_calls[0]
        self.assertEqual(call["model"], VNC.DEFAULT_OCR_MODEL)
        self.assertEqual(call["document"], {
            "type": "document_url",
            "document_url": f"data:application/pdf;base64,{pdf_b64}",
            "document_name": "invoice.pdf",
        })
        self.assertFalse(call["include_image_base64"])
        self.assertEqual(call["pages"], "0,2")
        self.assertEqual(call["table_format"], "markdown")
        self.assertTrue(call["extract_header"])
        self.assertTrue(call["extract_footer"])
        self.assertEqual(call["http_headers"]["user-agent"], "vibe-test-ua")
        self.assertEqual(call["http_headers"]["Authorization"], f"Bearer {SECRET_HEADER}")

        # Single-page base64 image has no <!-- page N --> prefix and no document_name.
        async def ocr_single(**kwargs):
            return SimpleNamespace(
                model="mistral-ocr-latest",
                pages=[SimpleNamespace(index=0, markdown="Only page", header=None, footer=None)],
                usage_info=SimpleNamespace(pages_processed=True),
            )

        mistral_img = []
        agent_img = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            mistral_cls=FakeOcrMistral(ocr_fn=ocr_single, instances=mistral_img),
        )
        res_img = asyncio.run(agent_img.ext_method(VNC.OCR_METHOD, {
            "sessionId": session.id,
            "documentBase64": img_b64,
            "mimeType": "image/png",
            "model": "mistral-ocr-custom",
        }))
        self.assertEqual(res_img["markdown"], "Only page")
        self.assertEqual(res_img["pageCount"], 1)
        self.assertIsNone(res_img["pagesProcessed"])
        self.assertEqual(mistral_img[0].ocr_calls[0]["document"], {
            "type": "image_url",
            "image_url": f"data:image/png;base64,{img_b64}",
        })
        self.assertEqual(mistral_img[0].ocr_calls[0]["model"], "mistral-ocr-custom")

        # HTTPS URL (document & image).
        mistral_url = []
        agent_url = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            mistral_cls=FakeOcrMistral(ocr_fn=ocr_single, instances=mistral_url),
        )
        asyncio.run(agent_url.ext_method(VNC.OCR_METHOD, {
            "sessionId": session.id,
            "documentUrl": "https://docs.example.test/a.pdf",
        }))
        asyncio.run(agent_url.ext_method(VNC.OCR_METHOD, {
            "sessionId": session.id,
            "documentUrl": "https://docs.example.test/a.png",
            "isImage": True,
        }))
        self.assertEqual(mistral_url[0].ocr_calls[0]["document"], {
            "type": "document_url", "document_url": "https://docs.example.test/a.pdf",
        })
        self.assertEqual(mistral_url[1].ocr_calls[0]["document"], {
            "type": "image_url", "image_url": "https://docs.example.test/a.png",
        })

        # 401 replay once on revision change.
        creds_changed = FakeCredentials([
            make_snapshot(token="tok-1", revision="rev-1"),
            make_snapshot(token="tok-2", revision="rev-2"),
        ])
        attempts = []

        async def ocr_retry(**kwargs):
            attempts.append(kwargs["http_headers"]["Authorization"])
            if len(attempts) == 1:
                raise make_mistral_error(401, '{"detail":"Unauthorized"}')
            return await ocr_single(**kwargs)

        agent_retry = self._make_patched_agent(
            session, make_config(creds_changed),
            mistral_cls=FakeOcrMistral(ocr_fn=ocr_retry),
        )
        res_retry = asyncio.run(agent_retry.ext_method(VNC.OCR_METHOD, {
            "sessionId": session.id,
            "documentUrl": "https://docs.example.test/a.pdf",
        }))
        self.assertEqual(res_retry["markdown"], "Only page")
        self.assertEqual(attempts, ["Bearer tok-1", "Bearer tok-2"])
        self.assertEqual(creds_changed.reject_calls, [("rev-1", "http_unauthorized")])

        # 401 unchanged revision -> no replay.
        creds_same = FakeCredentials([
            make_snapshot(token="tok-1", revision="rev-1"),
            make_snapshot(token="tok-1", revision="rev-1"),
        ])
        same_attempts = []

        async def ocr_401(**kwargs):
            same_attempts.append(1)
            raise make_mistral_error(401, '{"detail":"Unauthorized"}')

        agent_same = self._make_patched_agent(
            session, make_config(creds_same),
            mistral_cls=FakeOcrMistral(ocr_fn=ocr_401),
        )
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_same.ext_method(VNC.OCR_METHOD, {
                "sessionId": session.id,
                "documentUrl": "https://docs.example.test/a.pdf",
            }))
        self.assertEqual(same_attempts, [1])
        self.assertEqual(ctx.exception.data, {
            "details": "Mistral API error",
            "backend": {
                "status": 401,
                "message": "Mistral API error (HTTP 401)",
                "type": None,
                "code": None,
            },
        })

        # 401 revision change -> 2nd consecutive 401 returns static HTTP 401.
        creds_two_401 = FakeCredentials([
            make_snapshot(token="tok-1", revision="rev-1"),
            make_snapshot(token="tok-2", revision="rev-2"),
        ])
        two_attempts = []

        async def ocr_two_401(**kwargs):
            two_attempts.append(kwargs["http_headers"]["Authorization"])
            raise make_mistral_error(401, f'{{"message":"bad Bearer {SECRET_HEADER} {SECRET_URL}"}}')

        agent_two_401 = self._make_patched_agent(
            session, make_config(creds_two_401),
            mistral_cls=FakeOcrMistral(ocr_fn=ocr_two_401),
        )
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_two_401.ext_method(VNC.OCR_METHOD, {
                "sessionId": session.id, "documentUrl": SECRET_URL,
            }))
        self.assertEqual(two_attempts, ["Bearer tok-1", "Bearer tok-2"])
        self.assertEqual(ctx.exception.data, {
            "details": "Mistral API error",
            "backend": {
                "status": 401,
                "message": "Mistral API error (HTTP 401)",
                "type": None,
                "code": None,
            },
        })

        # 401 -> ProviderAuthRequired on refresh returns static HTTP 401.
        auth_refresh = ProviderAuthRequired(reason="expired", provider="mistral", message="re-login")
        creds_401_auth = FakeCredentials([make_snapshot(token="tok-1", revision="rev-1"), auth_refresh])
        agent_401_auth = self._make_patched_agent(
            session, make_config(creds_401_auth),
            mistral_cls=FakeOcrMistral(ocr_fn=ocr_401),
        )
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_401_auth.ext_method(VNC.OCR_METHOD, {
                "sessionId": session.id, "documentUrl": SECRET_URL,
            }))
        self.assertEqual(ctx.exception.data, {
            "details": "Mistral API error",
            "backend": {
                "status": 401,
                "message": "Mistral API error (HTTP 401)",
                "type": None,
                "code": None,
            },
        })

        # Errors: 429 (redacts documentUrl, fileName, Bearer), TransportError, ProviderAuthRequired, RuntimeError.
        async def ocr_429(**kwargs):
            body = json.dumps({
                "message": ("x" * 185) + f" {SECRET_URL} {SECRET_NAME} Bearer {SECRET_HEADER}\nline2",
                "type": f"rate_limited {SECRET_URL}",
                "code": "1300",
            })
            raise make_mistral_error(429, body)

        agent_429 = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            mistral_cls=FakeOcrMistral(ocr_fn=ocr_429),
        )
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_429.ext_method(VNC.OCR_METHOD, {
                "sessionId": session.id, "documentUrl": SECRET_URL,
            }))
        self.assertEqual(ctx.exception.data["backend"]["status"], 429)
        rendered_429 = repr(ctx.exception.data)
        for secret in (SECRET_EXC, SECRET_URL, SECRET_HEADER, "KEYMARK-secret-document"):
            self.assertNotIn(secret, rendered_429)

        async def ocr_429_b64(**kwargs):
            body = json.dumps({
                "message": ("x" * 185) + f" {SECRET_NAME} Bearer {SECRET_HEADER}",
                "type": f"bad {SECRET_NAME}",
                "code": "1301",
            })
            raise make_mistral_error(429, body)

        agent_429_b64 = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            mistral_cls=FakeOcrMistral(ocr_fn=ocr_429_b64),
        )
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_429_b64.ext_method(VNC.OCR_METHOD, {
                "sessionId": session.id, "documentBase64": pdf_b64,
                "mimeType": "application/pdf", "fileName": SECRET_NAME,
            }))
        rendered_b64 = repr(ctx.exception.data)
        for secret in (SECRET_NAME, SECRET_HEADER, "KEYMARK-secret-file"):
            self.assertNotIn(secret, rendered_b64)

        async def ocr_net(**kwargs):
            raise httpx2.ConnectError(SECRET_EXC)

        agent_net = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            mistral_cls=FakeOcrMistral(ocr_fn=ocr_net),
        )
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_net.ext_method(VNC.OCR_METHOD, {
                "sessionId": session.id, "documentUrl": "https://docs.example.test/a.pdf",
            }))
        self.assertEqual(ctx.exception.data["details"], "Network error")
        self.assertNotIn(SECRET_EXC, repr(ctx.exception.data))

        auth_req = ProviderAuthRequired(reason="missing_token", provider="mistral", message="sign in")
        agent_auth = self._make_patched_agent(
            session, make_config(FakeCredentials([auth_req])),
            mistral_cls=FakeOcrMistral(),
        )
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_auth.ext_method(VNC.OCR_METHOD, {
                "sessionId": session.id, "documentUrl": "https://docs.example.test/a.pdf",
            }))
        self.assertEqual(ctx.exception.data["backend"]["type"], "vibe_auth_required")

        async def ocr_boom(**kwargs):
            raise RuntimeError(SECRET_EXC)

        agent_boom = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            mistral_cls=FakeOcrMistral(ocr_fn=ocr_boom),
        )
        with self.assertRaises(RequestError) as ctx:
            asyncio.run(agent_boom.ext_method(VNC.OCR_METHOD, {
                "sessionId": session.id, "documentUrl": "https://docs.example.test/a.pdf",
            }))
        self.assertEqual(ctx.exception.data, {"details": "Hermes OCR failed (RuntimeError)"})
        self.assertNotIn(SECRET_EXC, repr(ctx.exception.data))

    def test_status_rpc_signed_in_partial_403_404_signed_out_and_no_key_preview(self):
        session = make_session()
        sub_ok = {"plan_name": "Pro", "vibe_payg_enabled": True, "api_key": {"preview": SECRET_PREVIEW}}
        bud_ok = {
            "vibe_budget": {
                "usage_percentage": 42.5,
                "included": True,
                "reset_at": "2027-01-01T00:00:00Z",
                "payg_enabled": False,
                "windows": [{"name": "month", "usage_percentage": 42.5, "resets_at": "2027-01-01T00:00:00Z"}],
            },
            "preview": SECRET_PREVIEW,
        }

        async def get_both_ok(url, **kwargs):
            if url.endswith("/v1/billing/subscription"):
                return make_http_response(200, sub_ok, method="GET", url=url)
            if url.endswith("/v1/billing/budget"):
                return make_http_response(200, bud_ok, method="GET", url=url)
            raise AssertionError(f"unexpected url: {url}")

        cfg = make_config(
            FakeCredentials([make_snapshot()]),
            base_url="https://user:pass@proxy.example.test:8443/v1?secret=1",
        )
        http_instances = []
        agent = self._make_patched_agent(
            session, cfg, http_cls=FakeHttpClient(http_instances, get_fn=get_both_ok)
        )
        res = asyncio.run(agent.ext_method(VNC.STATUS_METHOD, {"sessionId": session.id}))
        self.assertEqual(res["backend"], "mistral")
        self.assertEqual(res["activeModel"], "mistral-small-latest")
        self.assertEqual(res["modelsCount"], 2)
        self.assertEqual(res["endpointHost"], "https://proxy.example.test:8443")
        from importlib.metadata import version as pkg_version
        import vibe_session_model

        vibe_ver = pkg_version("mistral-vibe")
        self.assertIn(vibe_ver, vibe_session_model.VALIDATED_VERSIONS)
        self.assertEqual(res["vibeVersion"], vibe_ver)
        self.assertTrue(res["signedIn"])
        self.assertIsNone(res["authReason"])
        self.assertTrue(res["billingAvailable"])
        self.assertEqual(res["subscription"], {"planName": "Pro", "vibePaygEnabled": True})
        self.assertEqual(res["budget"], {
            "hasAllowance": True,
            "usagePercentage": 42.5,
            "resetAt": "2027-01-01T00:00:00Z",
            "paygEnabled": False,
            "windows": [{"name": "month", "usagePercentage": 42.5, "resetsAt": "2027-01-01T00:00:00Z"}],
        })
        self.assertFalse(http_instances[0].kwargs["follow_redirects"])
        rendered = json.dumps(res)
        for forbidden in ("api_key", "preview", "token", "9876", "user:pass", "secret=1", SECRET_HEADER):
            self.assertNotIn(forbidden, rendered)

        # Partial 403 on budget degrades budget alone.
        async def get_403_budget(url, **kwargs):
            if url.endswith("/v1/billing/subscription"):
                return make_http_response(200, sub_ok, method="GET", url=url)
            return make_http_response(403, {"detail": "forbidden"}, method="GET", url=url)

        agent_403 = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            http_cls=FakeHttpClient([], get_fn=get_403_budget),
        )
        res_403 = asyncio.run(agent_403.ext_method(VNC.STATUS_METHOD, {"sessionId": session.id}))
        self.assertTrue(res_403["signedIn"])
        self.assertTrue(res_403["billingAvailable"])
        self.assertEqual(res_403["subscription"], {"planName": "Pro", "vibePaygEnabled": True})
        self.assertIsNone(res_403["budget"])

        # Partial 404 on subscription degrades subscription alone.
        async def get_404_sub(url, **kwargs):
            if url.endswith("/v1/billing/subscription"):
                return make_http_response(404, {"detail": "not found"}, method="GET", url=url)
            return make_http_response(200, bud_ok, method="GET", url=url)

        agent_404 = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            http_cls=FakeHttpClient([], get_fn=get_404_sub),
        )
        res_404 = asyncio.run(agent_404.ext_method(VNC.STATUS_METHOD, {"sessionId": session.id}))
        self.assertTrue(res_404["signedIn"])
        self.assertTrue(res_404["billingAvailable"])
        self.assertIsNone(res_404["subscription"])
        self.assertIsNotNone(res_404["budget"])

        # Both invalid JSON / validation error / network error degrade gracefully.
        async def get_bad(url, **kwargs):
            if url.endswith("/v1/billing/subscription"):
                return make_http_response(200, {"wrong": "shape"}, method="GET", url=url)
            raise httpx2.ConnectError(SECRET_EXC)

        agent_bad = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            http_cls=FakeHttpClient([], get_fn=get_bad),
        )
        res_bad = asyncio.run(agent_bad.ext_method(VNC.STATUS_METHOD, {"sessionId": session.id}))
        self.assertTrue(res_bad["signedIn"])
        self.assertFalse(res_bad["billingAvailable"])
        self.assertIsNone(res_bad["subscription"])
        self.assertIsNone(res_bad["budget"])
        self.assertNotIn(SECRET_EXC, json.dumps(res_bad))

        # 401 on one endpoint retries BOTH once on revision change.
        creds_changed = FakeCredentials([
            make_snapshot(token="tok-1", revision="rev-1"),
            make_snapshot(token="tok-2", revision="rev-2"),
        ])
        seen_calls = []

        async def get_401_then_ok(url, **kwargs):
            seen_calls.append((url.rsplit("/", 1)[-1], kwargs["headers"]["Authorization"]))
            if kwargs["headers"]["Authorization"] == "Bearer tok-1" and url.endswith("/budget"):
                return make_http_response(401, {"detail": "expired"}, method="GET", url=url)
            return await get_both_ok(url, **kwargs)

        agent_retry = self._make_patched_agent(
            session, make_config(creds_changed),
            http_cls=FakeHttpClient([], get_fn=get_401_then_ok),
        )
        res_retry = asyncio.run(agent_retry.ext_method(VNC.STATUS_METHOD, {"sessionId": session.id}))
        self.assertTrue(res_retry["signedIn"])
        self.assertTrue(res_retry["billingAvailable"])
        self.assertEqual(creds_changed.reject_calls, [("rev-1", "http_unauthorized")])
        self.assertEqual(len(seen_calls), 4)

        # Persistent 401 -> signedIn=False, authReason="http_unauthorized".
        creds_same = FakeCredentials([
            make_snapshot(token="tok-1", revision="rev-1"),
            make_snapshot(token="tok-1", revision="rev-1"),
        ])

        async def get_401(url, **kwargs):
            return make_http_response(401, {"detail": "expired"}, method="GET", url=url)

        agent_401 = self._make_patched_agent(
            session, make_config(creds_same),
            http_cls=FakeHttpClient([], get_fn=get_401),
        )
        res_401 = asyncio.run(agent_401.ext_method(VNC.STATUS_METHOD, {"sessionId": session.id}))
        self.assertFalse(res_401["signedIn"])
        self.assertEqual(res_401["authReason"], "http_unauthorized")
        self.assertFalse(res_401["billingAvailable"])
        self.assertIsNone(res_401["subscription"])
        self.assertIsNone(res_401["budget"])

        # Signed out (ProviderAuthRequired) -> no HTTP calls.
        auth_req = ProviderAuthRequired(reason="missing_token", provider="mistral", message="sign in")
        http_out = []
        agent_out = self._make_patched_agent(
            session, make_config(FakeCredentials([auth_req])),
            http_cls=FakeHttpClient(http_out),
        )
        res_out = asyncio.run(agent_out.ext_method(VNC.STATUS_METHOD, {"sessionId": session.id}))
        self.assertEqual(http_out, [])
        self.assertFalse(res_out["signedIn"])
        self.assertEqual(res_out["authReason"], "missing_token")
        self.assertFalse(res_out["billingAvailable"])
        self.assertIsNone(res_out["subscription"])
        self.assertIsNone(res_out["budget"])

        # includeBilling=False and non-mistral backend skip HTTP calls.
        http_skip = []
        agent_skip = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            http_cls=FakeHttpClient(http_skip),
        )
        res_skip = asyncio.run(agent_skip.ext_method(VNC.STATUS_METHOD, {
            "sessionId": session.id, "includeBilling": False,
        }))
        self.assertEqual(http_skip, [])
        self.assertTrue(res_skip["signedIn"])
        self.assertFalse(res_skip["billingAvailable"])
        self.assertIsNone(res_skip["subscription"])
        self.assertIsNone(res_skip["budget"])

        http_other = []
        agent_other = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()]), backend="other"),
            http_cls=FakeHttpClient(http_other),
        )
        res_other = asyncio.run(agent_other.ext_method(VNC.STATUS_METHOD, {"sessionId": session.id}))
        self.assertEqual(http_other, [])
        self.assertTrue(res_other["signedIn"])
        self.assertEqual(res_other["backend"], "other")
        self.assertFalse(res_other["billingAvailable"])

        # includeBilling=False still enforces req["timeout"] around credentials.resolve().
        class HangingCredentials:
            async def resolve(self):
                await asyncio.sleep(5)

            async def reject(self, *, observed_revision, reason):
                pass

        agent_hang = self._make_patched_agent(
            session, make_config(HangingCredentials()),
            http_cls=FakeHttpClient([]),
        )
        with patch.object(VNC, "_timeout", ShortWatchdog):
            with self.assertRaises(InvalidRequestError) as ctx:
                asyncio.run(agent_hang.ext_method(VNC.STATUS_METHOD, {
                    "sessionId": session.id, "includeBilling": False, "timeout": 12,
                }))
        self.assertEqual(ctx.exception.data, {"timeout": "total", "seconds": 12.0})

        # Non-finite usage_percentage: drops non-finite window alone, or drops budget when main pct is non-finite.
        async def get_non_finite_window(url, **kwargs):
            if url.endswith("/v1/billing/subscription"):
                return make_http_response(404, {"detail": "none"}, method="GET", url=url)
            return make_http_response(200, text=(
                '{"vibe_budget":{"usage_percentage":10.0,"included":true,"windows":['
                '{"name":"month","usage_percentage":10.0,"resets_at":null},'
                '{"name":"bad","usage_percentage":NaN,"resets_at":null}]}}'
            ), method="GET", url=url)

        agent_nf_win = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            http_cls=FakeHttpClient([], get_fn=get_non_finite_window),
        )
        res_nf_win = asyncio.run(agent_nf_win.ext_method(VNC.STATUS_METHOD, {"sessionId": session.id}))
        self.assertTrue(res_nf_win["billingAvailable"])
        self.assertEqual(len(res_nf_win["budget"]["windows"]), 1)
        self.assertEqual(res_nf_win["budget"]["windows"][0]["name"], "month")

        async def get_non_finite_main(url, **kwargs):
            if url.endswith("/v1/billing/subscription"):
                return make_http_response(404, {"detail": "none"}, method="GET", url=url)
            return make_http_response(200, text=(
                '{"vibe_budget":{"usage_percentage":Infinity,"included":true,"windows":[]}}'
            ), method="GET", url=url)

        agent_nf_main = self._make_patched_agent(
            session, make_config(FakeCredentials([make_snapshot()])),
            http_cls=FakeHttpClient([], get_fn=get_non_finite_main),
        )
        res_nf_main = asyncio.run(agent_nf_main.ext_method(VNC.STATUS_METHOD, {"sessionId": session.id}))
        self.assertFalse(res_nf_main["billingAvailable"])
        self.assertIsNone(res_nf_main["budget"])


class VibeWebFetchTest(unittest.TestCase):
    def setUp(self):
        self.orig_init = Adapter.__init__
        self.orig_mcp = Adapter._start_mcp_discovery
        self.addCleanup(self._restore_adapter)

    def _restore_adapter(self):
        Adapter.__init__ = self.orig_init
        Adapter._start_mcp_discovery = self.orig_mcp

    def _make_patched_agent(self, session, *, run_web_fetch_fn=None, resolved_cfg_fn=None, ssl_ctx_fn=None):
        web_fetch_mod = importlib.import_module("vibe.app_server.web_tools._web_fetch")
        http_mod = importlib.import_module("vibe.utils.http")

        class PatchedAgent(VibeAcpAgent):
            async def ext_method(self, method, params):
                raise RequestError.method_not_found(f"_{method}")

            def _get_session(self, session_id):
                if session_id != self._session.id:
                    raise InvalidRequestError("Unknown session")
                return self._session

        def stub_init(adapter_self, session_id, cfg):
            adapter_self._session = SimpleNamespace(session_id=session_id)
            adapter_self._adapter_config = cfg

        Adapter.__init__ = stub_init
        patches = []
        if run_web_fetch_fn is not None:
            patches.append(patch.object(web_fetch_mod, "run_web_fetch", run_web_fetch_fn))
        if resolved_cfg_fn is not None:
            patches.append(patch.object(web_fetch_mod, "resolved_web_fetch_config", resolved_cfg_fn))
        if ssl_ctx_fn is not None:
            patches.append(patch.object(http_mod, "build_ssl_context", ssl_ctx_fn))
        for p in patches:
            p.start()
        try:
            VNC.install(PatchedAgent)
        finally:
            for p in reversed(patches):
                p.stop()
        agent = PatchedAgent.__new__(PatchedAgent)
        agent._session = session
        return agent

    def test_validate_web_fetch_url_and_params(self):
        self.assertEqual(VNC.WEB_FETCH_METHOD, "hermes/v1/web_fetch")
        self.assertEqual(VNC.MAX_WEB_FETCH_URLS, 10)
        self.assertEqual(VNC.DEFAULT_WEB_FETCH_MAX_CHARS, 100_000)
        self.assertEqual(VNC.MAX_WEB_FETCH_MAX_CHARS, 500_000)
        self.assertEqual(VNC.DEFAULT_WEB_FETCH_TIMEOUT, 30.0)

        self.assertEqual(VNC.validate_web_fetch_url(" https://example.com/a "), "https://example.com/a")
        self.assertEqual(VNC.validate_web_fetch_url("http://example.com/page"), "http://example.com/page")

        bad_urls = [
            None,
            123,
            "",
            "   ",
            "https://example.com/" + "a" * 2048,
            "https://example.com/\u200bpage",
            "https://example.com/a\nb",
            "https://example.com/with space",
            "file:///etc/passwd",
            "ftp://example.com/file",
            "https://user:pass@example.com/secret",
            "https://@example.com/secret",
            "https://example.com:99999/secret",
            "https://[fe80::1%25eth0]/secret",
            "http://localhost/admin",
            "https://sub.localhost./admin",
            "http://127.0.0.1/secret",
            "http://[::1]/secret",
            "http://[::ffff:127.0.0.1]/secret",
            "http://10.0.0.1/internal",
            "http://172.16.0.1/internal",
            "http://192.168.1.1/internal",
            "http://169.254.169.254/latest/meta-data",
            "http://100.64.0.1/cgnat",
            "http://0.0.0.0/",
            "http://0x7f000001/",
            "http://0177.0.0.1/",
            "http://2130706433/",
            "http://127.1/",
        ]
        for bad in bad_urls:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    VNC.validate_web_fetch_url(bad)
                if isinstance(bad, str) and len(bad) > 3:
                    self.assertNotIn(bad.strip(), str(ctx.exception))

        parsed = VNC.validate_web_fetch_params({"urls": ["https://example.com/1"]})
        self.assertEqual(parsed, {
            "urls": ["https://example.com/1"],
            "max_chars": 100_000,
            "timeout": 30.0,
        })
        parsed_custom = VNC.validate_web_fetch_params({
            "urls": ["http://example.com/1", "https://example.org/2"],
            "maxChars": 500,
            "timeout": 12,
        })
        self.assertEqual(parsed_custom, {
            "urls": ["http://example.com/1", "https://example.org/2"],
            "max_chars": 500,
            "timeout": 12.0,
        })

        for bad_params in (
            None,
            [],
            {},
            {"urls": []},
            {"urls": "https://example.com"},
            {"urls": [f"https://example.com/{i}" for i in range(11)]},
            {"urls": ["https://example.com"], "maxChars": True},
            {"urls": ["https://example.com"], "maxChars": 99},
            {"urls": ["https://example.com"], "maxChars": 500_001},
            {"urls": ["https://example.com"], "maxChars": "500"},
            {"urls": ["https://example.com"], "timeout": True},
            {"urls": ["https://example.com"], "timeout": 0},
            {"urls": ["https://example.com"], "timeout": 121},
            {"urls": ["https://example.com"], "timeout": float("nan")},
        ):
            with self.subTest(bad_params=bad_params):
                with self.assertRaises(ValueError):
                    VNC.validate_web_fetch_params(bad_params)

    def test_run_web_fetch_rpc_titles_errors_concurrency_and_strict_config(self):
        web_fetch_mod = importlib.import_module("vibe.app_server.web_tools._web_fetch")
        web_fetch_types = importlib.import_module("vibe.core.tools.builtins.web_fetch")
        http_mod = importlib.import_module("vibe.utils.http")
        WebFetchError = web_fetch_mod.WebFetchError
        WebFetchResult = web_fetch_types.WebFetchResult
        real_resolve_cfg = web_fetch_mod.resolved_web_fetch_config
        real_ssl_ctx = http_mod.build_ssl_context

        session = make_session()
        seen_overrides = []
        seen_ssl_calls = []
        seen_args = []
        active = 0
        max_active = 0

        def spy_resolve_cfg(overrides):
            seen_overrides.append(dict(overrides))
            return real_resolve_cfg(overrides)

        def spy_ssl_ctx(*args, **kwargs):
            seen_ssl_calls.append((args, kwargs))
            return real_ssl_ctx(*args, **kwargs)

        async def fake_fetch(args, *, config, dns_resolver=None, ssl_context=None, http_transport=None):
            nonlocal active, max_active
            seen_args.append((args.url, args.timeout, config.allow_loopback, config.private_hosts,
                              config.allowed_ports, ssl_context is not None))
            active += 1
            max_active = max(max_active, active)
            try:
                await asyncio.sleep(0.02)
                if args.url.endswith("/html"):
                    return WebFetchResult(
                        url=args.url,
                        content="#  Example\u200b   Title  \n\nBody text here.",
                        content_type="text/html; charset=utf-8",
                        was_truncated=False,
                    )
                if args.url.endswith("/wrapped"):
                    return WebFetchResult(
                        url=args.url,
                        content=(
                            f'<untrusted_web_content url="{args.url}" content_type="text/markdown">\n'
                            "# " + ("T" * 250) + "\n\nWrapped body\n</untrusted_web_content>"
                        ),
                        content_type="text/markdown",
                        was_truncated=False,
                    )
                if args.url.endswith("/404"):
                    raise WebFetchError("The requested page was not found (HTTP 404).")
                if args.url.endswith("/503"):
                    raise WebFetchError("The remote server is temporarily unavailable (HTTP 503).")
                if args.url.endswith("/proxy407"):
                    raise WebFetchError("Proxy error while fetching URL: HTTP 407 Proxy Authentication Required")
                if args.url.endswith("/proxy502"):
                    raise WebFetchError("Proxy error while fetching URL: status 502 Bad Gateway")
                if args.url.endswith("/reqtimeout"):
                    raise WebFetchError("Request timed out after 30 seconds.")
                if args.url.endswith("/redir"):
                    raise WebFetchError("Redirect target rejected: InvalidURL http://secret-redir.corp/HTTP 403")
                if args.url.endswith("/ssrf"):
                    raise WebFetchError("Access to private host 10.20.30.40 is blocked by policy.")
                if args.url.endswith("/dns"):
                    raise WebFetchError("DNS resolution failed for secret-internal.corp.")
                if args.url.endswith("/net"):
                    raise httpx2.ConnectError("internal proxy 10.0.0.5 refused")
                if args.url.endswith("/timeout"):
                    raise TimeoutError("raw internal timeout detail")
                return WebFetchResult(
                    url=args.url,
                    content="# Not HTML\nplain body",
                    content_type="text/plain",
                    was_truncated=False,
                )
            finally:
                active -= 1

        agent = self._make_patched_agent(
            session,
            run_web_fetch_fn=fake_fetch,
            resolved_cfg_fn=spy_resolve_cfg,
            ssl_ctx_fn=spy_ssl_ctx,
        )
        urls = [
            "https://example.com/html",
            "https://example.com/wrapped",
            "https://example.com/plain",
            "https://example.com/404",
            "https://example.com/503",
            "https://example.com/proxy407",
            "https://example.com/proxy502",
            "https://example.com/reqtimeout",
            "https://example.com/redir",
            "https://example.com/ssrf",
        ]
        res = asyncio.run(agent.ext_method(VNC.WEB_FETCH_METHOD, {
            "sessionId": session.id,
            "urls": urls,
            "maxChars": 120,
            "timeout": 25,
        }))
        self.assertEqual(seen_overrides, [{
            "allow_loopback": False,
            "private_hosts": [],
            "allowed_ports": [80, 443],
            "timeout_seconds": 25,
        }])
        self.assertEqual(seen_ssl_calls, [((), {"include_client_cert": False})])
        self.assertLessEqual(max_active, 4)
        self.assertGreaterEqual(max_active, 2)
        self.assertTrue(all(item[5] for item in seen_args))

        by_url = {item["url"]: item for item in res["results"]}
        self.assertEqual([item["url"] for item in res["results"]], urls)
        self.assertEqual(by_url["https://example.com/html"]["title"], "Example Title")
        self.assertEqual(by_url["https://example.com/html"]["content"], "#  Example\u200b   Title  \n\nBody text here.")
        self.assertEqual(by_url["https://example.com/wrapped"]["title"], "T" * 200)
        self.assertEqual(len(by_url["https://example.com/wrapped"]["content"]), 120)
        self.assertEqual(by_url["https://example.com/plain"]["title"], "")
        self.assertEqual(by_url["https://example.com/404"]["error"], "HTTP 404 from origin")
        self.assertEqual(by_url["https://example.com/503"]["error"], "HTTP 503 from origin")
        self.assertEqual(by_url["https://example.com/proxy407"]["error"], "Web fetch network error")
        self.assertEqual(by_url["https://example.com/proxy502"]["error"], "Web fetch network error")
        self.assertEqual(by_url["https://example.com/reqtimeout"]["error"], "Web fetch timed out")
        self.assertEqual(by_url["https://example.com/redir"]["error"], "Web fetch URL host is not allowed")
        self.assertNotIn("secret-redir.corp", by_url["https://example.com/redir"]["error"])
        self.assertEqual(by_url["https://example.com/ssrf"]["error"], "Web fetch URL host is not allowed")
        self.assertNotIn("10.20.30.40", by_url["https://example.com/ssrf"]["error"])

        res_extra = asyncio.run(agent.ext_method(VNC.WEB_FETCH_METHOD, {
            "sessionId": session.id,
            "urls": [
                "https://example.com/dns",
                "https://example.com/net",
                "https://example.com/timeout",
            ],
        }))
        extra_by_url = {item["url"]: item for item in res_extra["results"]}
        self.assertEqual(extra_by_url["https://example.com/dns"]["error"], "Web fetch URL host is not allowed")
        self.assertNotIn("secret-internal.corp", extra_by_url["https://example.com/dns"]["error"])
        self.assertEqual(extra_by_url["https://example.com/net"]["error"], "Web fetch network error")
        self.assertNotIn("10.0.0.5", extra_by_url["https://example.com/net"]["error"])
        self.assertEqual(extra_by_url["https://example.com/timeout"]["error"], "Web fetch timed out")

        # Unknown session rejected.
        with self.assertRaises(InvalidRequestError):
            asyncio.run(agent.ext_method(VNC.WEB_FETCH_METHOD, {
                "sessionId": "bad-session",
                "urls": ["https://example.com/html"],
            }))

        # Batch deadline produces per-URL timed out entries without crashing worker.
        async def slow_fetch(args, *, config, dns_resolver=None, ssl_context=None, http_transport=None):
            await asyncio.sleep(5)

        agent_slow = self._make_patched_agent(session, run_web_fetch_fn=slow_fetch)
        with patch.object(VNC, "_timeout", ShortWatchdog):
            res_slow = asyncio.run(agent_slow.ext_method(VNC.WEB_FETCH_METHOD, {
                "sessionId": session.id,
                "urls": ["https://example.com/slow1", "https://example.com/slow2"],
                "timeout": 10,
            }))
        self.assertEqual(res_slow["results"], [
            {"url": "https://example.com/slow1", "title": "", "content": "", "error": "Web fetch timed out"},
            {"url": "https://example.com/slow2", "title": "", "content": "", "error": "Web fetch timed out"},
        ])


if __name__ == "__main__":
    unittest.main()
