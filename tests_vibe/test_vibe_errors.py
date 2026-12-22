"""r5: the Vibe side of the error classes on the real Vibe 3.2.7 wheel (brief criteria N5, N7, N9)."""
import asyncio
import dataclasses
import importlib
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

KEY = "KEYMARK-not-a-real-provider-key"
TOKEN = "KEYMARK-snapshot-token"
HEADER_MARK = "KEYMARK-header-workspace"
CONV_1 = "f3f3c3b210c1a3e18787d9afa5b9ec7d11030debfd046f95b1c2a9ef10a29cac"
BODY_2303 = {"object": "error", "message": "API budget exhausted", "type": "billing_api_budget_exhausted",
             "code": "2303"}
BODY_422 = {"object": "error", "message": "Unprocessable", "type": "invalid_request_error"}
BACKEND_402 = {"status": 402, "message": "API budget exhausted", "type": "billing_api_budget_exhausted",
               "code": "2303"}
BACKEND_422 = {"status": 422, "message": "Unprocessable", "type": "invalid_request_error", "code": None}
BACKEND_NETWORK = {"status": None, "message": "Network error", "type": None, "code": None}


def setUpModule():
    global VNC, VibeAcpAgent, InvalidRequestError, SessionNotFoundError, RequestError, Adapter
    global HARNESS_MODULE, ProviderStreamDelta, LocalRuntimeAdapterConfig, LocalModelRoute
    global ProviderCredentialSnapshot, RustCompletionResult, RustTokenUsage, RustTextContentBlock
    global SDKError, HTTPValidationError, HTTPValidationErrorData, httpx2
    home = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, home, True)
    os.environ["VIBE_HOME"] = home
    os.environ["VIBE_TEST_DISABLE_KEYRING"] = "1"
    VNC = importlib.import_module("vibe_native_completion")
    VibeAcpAgent = importlib.import_module("vibe.acp.agent").VibeAcpAgent
    exceptions = importlib.import_module("vibe.acp.exceptions")
    InvalidRequestError = exceptions.InvalidRequestError
    SessionNotFoundError = exceptions.SessionNotFoundError
    RequestError = importlib.import_module("acp").RequestError
    Adapter = importlib.import_module(
        "vibe.app_server._unified_harness_backend_adapter").UnifiedHarnessBackendAdapter
    HARNESS_MODULE = importlib.import_module("mistralai_vibe_local_harness.vibe.adapters.mistral")
    ProviderStreamDelta = importlib.import_module(
        "mistralai_vibe_local_harness.vibe").ProviderStreamDelta
    runtime_config = importlib.import_module("mistralai_vibe_local_harness.vibe._runtime_config")
    LocalRuntimeAdapterConfig = runtime_config.LocalRuntimeAdapterConfig
    LocalModelRoute = runtime_config.LocalModelRoute
    ProviderCredentialSnapshot = importlib.import_module(
        "mistralai_vibe_local_harness.vibe._credentials").ProviderCredentialSnapshot
    protocol = importlib.import_module("mistralai_vibe_local_harness.protocol")
    RustCompletionResult = protocol.RustCompletionResult
    RustTokenUsage = protocol.RustTokenUsage
    RustTextContentBlock = protocol.RustTextContentBlock
    errors = importlib.import_module("mistralai.client.errors")
    SDKError = errors.SDKError
    HTTPValidationError = errors.HTTPValidationError
    HTTPValidationErrorData = importlib.import_module(
        "mistralai.client.errors.httpvalidationerror").HTTPValidationErrorData
    httpx2 = importlib.import_module("httpx2")


def no_timeout(delay):
    """Stands for vibe_native_completion._timeout: never expires."""

    class Ctx:
        async def __aenter__(self):
            return self

        def reschedule(self, when):
            pass

        async def __aexit__(self, *exc):
            return False

    return Ctx()


class StubCredentials:
    """The config's credentials protocol: resolve() returns the next item, reject() records."""

    def __init__(self, items):
        self.items = list(items)
        self.calls = 0
        self.rejections = []

    async def resolve(self):
        self.calls += 1
        return self.items[min(self.calls - 1, len(self.items) - 1)]

    async def reject(self, *, observed_revision, reason):
        self.rejections.append({"observed_revision": observed_revision, "reason": reason})


class VibeErrorsTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, Adapter, "_start_mcp_discovery", Adapter._start_mcp_discovery)

        def stub_init(self, session_id, config):
            self._session = SimpleNamespace(session_id=session_id)
            self._adapter_config = config

        init_patcher = patch.object(Adapter, "__init__", stub_init)
        init_patcher.start()
        self.addCleanup(init_patcher.stop)

        self.calls = []
        self.deltas = []
        self.answers = []

        async def recorder(messages, tools, config, credential, route, *, stream=True, metadata=None,
                           on_retry=None, on_delta=None, malformed=None):
            self.calls.append({"messages": messages, "tools": tools, "config": config,
                               "credential": credential, "route": route, "stream": stream,
                               "metadata": metadata, "on_retry": on_retry, "on_delta": on_delta,
                               "malformed": malformed})
            if on_delta is not None:
                for delta in self.deltas:
                    await on_delta(delta)
            if self.answers:
                answer = self.answers.pop(0)
            else:
                answer = RustCompletionResult(
                    parts=[RustTextContentBlock(text="done")], finish_reason="stop",
                    usage=RustTokenUsage(input_tokens=5, output_tokens=2, total_tokens=7,
                                         cached_input_tokens=1))
            if isinstance(answer, Exception):
                raise answer
            return answer

        self.recorder = recorder
        harness_patcher = patch.object(HARNESS_MODULE, "execute_mistral_completion", self.recorder)
        harness_patcher.start()
        self.addCleanup(harness_patcher.stop)

        class Agent(VibeAcpAgent):
            pass

        VNC.install(Agent)

        class FakeClient:
            def __init__(self):
                self.updates = []

            async def session_update(self, **kwargs):
                self.updates.append(kwargs)

        self.agent = Agent.__new__(Agent)
        self.agent.sessions = {"s1": SimpleNamespace(id="s1")}
        self.client = FakeClient()
        self.agent.client = self.client

        self.metadata_calls = []

        def completion_metadata(purpose, count):
            self.metadata_calls.append((purpose, count))
            return {"purpose": purpose, "count": str(count)}

        snapshot = ProviderCredentialSnapshot(
            token=TOKEN,
            headers={"Authorization": "Bearer " + TOKEN, "x-external-workspace-id": HEADER_MARK},
            revision="rev1")
        self.credentials = StubCredentials([snapshot])
        self.config = LocalRuntimeAdapterConfig(
            credentials=self.credentials,
            active_model=LocalModelRoute(model="wire-model-1"),
            active_model_alias="offered-1",
            affinity_id=lambda: "s1",
            completion_metadata=completion_metadata,
            retry_max_elapsed_time_s=300.0)
        self.adapter = Adapter("s1", self.config)

        self.delays = []
        self.reschedules = []
        self.expire = False
        test = self

        def recording_timeout(delay):
            test.delays.append(delay)

            class Ctx:
                async def __aenter__(self):
                    return self

                def reschedule(self, when):
                    test.reschedules.append(when - asyncio.get_running_loop().time())

                def expired(self):
                    return test.expire

                async def __aexit__(self, *exc):
                    if test.expire and exc[0] is None:
                        raise TimeoutError()
                    return False

            return Ctx()

        self.recording_timeout = recording_timeout

    def invoke(self, timeout, params):
        """One ext_method call with the given _timeout stand-in and the full params."""
        with patch.object(VNC, "_timeout", timeout):
            return asyncio.run(self.agent.ext_method("hermes/v1/complete", params))

    def call(self, **params):
        """One hermes/v1/complete call on session s1; the watchdog never expires."""
        return self.invoke(no_timeout, {"sessionId": "s1",
                                        "messages": [{"role": "user", "content": "hi"}], **params})

    def sdk_error(self, status, body):
        request = httpx2.Request("POST", "http://127.0.0.1/v1/chat/completions")
        return SDKError("API error occurred", httpx2.Response(status, json=body, request=request))

    def validation_error(self):
        request = httpx2.Request("POST", "http://127.0.0.1/v1/chat/completions")
        return HTTPValidationError(HTTPValidationErrorData(),
                                   httpx2.Response(422, json=BODY_422, request=request))

    def network_error(self):
        request = httpx2.Request("POST", "http://127.0.0.1/v1/chat/completions")
        return httpx2.RemoteProtocolError("boom", request=request)

    def test_timeout_error_carries_its_bound(self):
        self.expire = True
        timeouts = {"firstToken": 50, "idle": 10, "total": 300}
        base = {"sessionId": "s1", "messages": [{"role": "user", "content": "hi"}]}
        cases = [
            ("non-stream total", {**base, "stream": False, "timeouts": timeouts}, [], 300.0, "total"),
            ("non-stream default total", {**base, "stream": False}, [], 120.0, "total"),
            ("stream without delta", {**base, "stream": True, "timeouts": timeouts}, [], 50.0,
             "firstToken"),
            ("stream after one text delta", {**base, "stream": True, "timeouts": timeouts},
             [ProviderStreamDelta(text="a")], 10.0, "idle"),
        ]
        self.assertEqual(len(cases), 4)
        for label, params, deltas, seconds, name in cases:
            with self.subTest(case=label):
                self.deltas = deltas
                with self.assertRaises(InvalidRequestError) as ctx:
                    self.invoke(self.recording_timeout, params)
                exc = ctx.exception
                text = f"Mistral Vibe sent no completion progress for {seconds:g} seconds"
                self.assertIs(type(exc), InvalidRequestError)
                self.assertEqual(exc.code, -32602)
                self.assertEqual(str(exc), text)
                self.assertEqual(exc.data, {"timeout": name, "seconds": seconds})
                self.assertIs(type(exc.data["seconds"]), float)
                self.assertEqual(exc.to_error_obj(), {
                    "code": -32602, "message": text, "data": {"timeout": name, "seconds": seconds}})
                self.assertIsInstance(exc.__cause__, TimeoutError)

    def test_backend_exceptions_become_internal_error(self):
        streams = [False, True]
        self.assertEqual(len(streams), 2)
        for stream in streams:
            cases = [
                ("402", [], self.sdk_error(402, BODY_2303), "Mistral API error", BACKEND_402),
                ("422", [], self.validation_error(), "Mistral API error", BACKEND_422),
                ("network", [], self.network_error(), "Network error", BACKEND_NETWORK),
            ]
            if stream:
                cases.append(("402 after one text delta", [ProviderStreamDelta(text="a")],
                              self.sdk_error(402, BODY_2303), "Mistral API error", BACKEND_402))
            self.assertEqual(len(cases), 4 if stream else 3)
            for label, deltas, error, details, backend in cases:
                with self.subTest(stream=stream, case=label):
                    self.deltas = deltas
                    self.answers = [error]
                    with self.assertRaises(RequestError) as ctx:
                        self.call(stream=stream)
                    exc = ctx.exception
                    data = {"details": details, "backend": backend}
                    self.assertIs(type(exc), RequestError)
                    self.assertEqual(exc.code, -32603)
                    self.assertEqual(str(exc), "Internal error")
                    self.assertEqual(exc.data, data)
                    self.assertEqual(exc.to_error_obj(), {
                        "code": -32603, "message": "Internal error", "data": data})
                    self.assertIs(exc.__cause__, error)
                    dumped = json.dumps(exc.to_error_obj())
                    self.assertNotIn(KEY, dumped)
                    self.assertNotIn(TOKEN, dumped)
                    self.assertNotIn(HEADER_MARK, dumped)

        for stream in streams:
            with self.subTest(stream=stream, error="ValueError"):
                error = ValueError("KEYMARK-value")
                self.deltas = []
                self.answers = [error]
                with self.assertRaises(RequestError) as ctx:
                    self.call(stream=stream)
                exc = ctx.exception
                self.assertIs(type(exc), RequestError)
                self.assertEqual(exc.code, -32603)
                self.assertEqual(exc.data, {"details": "Hermes native completion failed (ValueError)"})
                self.assertIs(exc.__cause__, error)
                self.assertNotIn("KEYMARK-value", json.dumps(exc.to_error_obj()))

    def test_request_validation_errors_unchanged(self):
        base = {"sessionId": "s1", "messages": [{"role": "user", "content": "hi"}]}

        def no_usage_answer():
            self.answers = [SimpleNamespace(parts=[RustTextContentBlock(text="done")],
                                            finish_reason="stop", usage=None)]

            def restore():
                self.answers = []

            return restore

        def openai_backend():
            self.adapter = Adapter("s1", dataclasses.replace(self.config, backend="openai"))

            def restore():
                self.adapter = Adapter("s1", self.config)

            return restore

        def session_without_adapter():
            self.agent.sessions["s9"] = SimpleNamespace(id="s9")

            def restore():
                del self.agent.sessions["s9"]

            return restore

        cases = [
            ("tool not supplied",
             {**base, "toolChoice": {"type": "function", "function": {"name": "missing"}}},
             None, "error", "Requested tool was not supplied", 0),
            ("unsupported tool choice", {**base, "toolChoice": "sometimes"},
             None, "error", "Unsupported tool choice", 0),
            ("invalid content", {"sessionId": "s1", "messages": [{"role": "user", "content": 5}]},
             None, "error", "Invalid message content", 0),
            ("no messages", {"sessionId": "s1"},
             None, "error", "'messages'", 0),
            ("image part", {"sessionId": "s1", "messages": [{"role": "user", "content": [
                 {"type": "image_url", "image_url": {"url": "data:x"}}]}]},
             None, "error", "Only base64 data:image/... URLs are supported", 0),
            ("remote image part", {"sessionId": "s1", "messages": [{"role": "user", "content": [
                 {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]}]},
             None, "error", "Only base64 data:image/... URLs are supported", 0),
            ("valid image part", {"sessionId": "s1", "messages": [{"role": "user", "content": [
                 {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]},
             None, "ok", None, 1),
            ("input audio part", {"sessionId": "s1", "messages": [{"role": "user", "content": [
                 {"type": "input_audio", "input_audio": {"data": "AAAA"}}]}]},
             None, "error", "Unsupported message content part type", 0),
            ("other model", {**base, "model": "other"},
             None, "error", "Vibe runtime did not activate the requested model", 0),
            ("offered model", {**base, "model": "offered-1"},
             None, "ok", None, 1),
            ("no model", {**base, "model": None},
             None, "ok", None, 1),
            ("no accounted completion", {**base},
             no_usage_answer, "error", "Vibe backend returned no accounted completion", 1),
            ("openai backend", {**base},
             openai_backend, "error", "Hermes native completion requires Vibe's Mistral backend", 0),
            ("session without adapter", {**base, "sessionId": "s9"},
             session_without_adapter, "error",
             "Hermes native completion requires Vibe's unified session runtime", 0),
            ("unknown session", {**base, "sessionId": "nope"},
             None, "session_not_found", "Session not found: nope", 0),
        ]
        self.assertEqual(len(cases), 15)
        for label, params, setup, kind, text, calls in cases:
            with self.subTest(case=label):
                restore = setup() if setup is not None else None
                try:
                    before = len(self.calls)
                    if kind == "ok":
                        self.invoke(no_timeout, params)
                    elif kind == "session_not_found":
                        with self.assertRaises(SessionNotFoundError) as ctx:
                            self.invoke(no_timeout, params)
                        self.assertEqual(type(ctx.exception).__name__, "SessionNotFoundError")
                        self.assertEqual(ctx.exception.code, -32602)
                        self.assertEqual(str(ctx.exception), text)
                    else:
                        with self.assertRaises(InvalidRequestError) as ctx:
                            self.invoke(no_timeout, params)
                        self.assertIs(type(ctx.exception), InvalidRequestError)
                        self.assertEqual(ctx.exception.code, -32602)
                        self.assertEqual(str(ctx.exception), text)
                        self.assertIsNone(ctx.exception.data)
                    self.assertEqual(len(self.calls), before + calls)
                finally:
                    if restore is not None:
                        restore()


if __name__ == "__main__":
    unittest.main()
