"""r5: the Vibe side of the error classes on the real Vibe 2.24.5 wheel (brief criteria 1 to 5)."""
import asyncio
import importlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

KEY = "KEYMARK-not-a-real-provider-key"
BODY_2303 = {"object": "error", "message": "API budget exhausted", "type": "billing_api_budget_exhausted",
             "code": "2303"}
BODY_422 = {"object": "error", "message": "Unprocessable", "type": "invalid_request_error"}
BACKEND_402 = {"status": 402, "message": "API budget exhausted", "type": "billing_api_budget_exhausted",
               "code": "2303"}
BACKEND_422 = {"status": 422, "message": "Unprocessable", "type": "invalid_request_error", "code": None}
BACKEND_NETWORK = {"status": None, "message": "Network error", "type": None, "code": None}


def setUpModule():
    global VNC, Controller, Registry, InvalidRequestError, RequestError, LLMChunk, LLMMessage, LLMUsage
    global BackendError, IncompleteStreamError, PayloadSummary, HTTPValidationError, HTTPValidationErrorData, httpx
    home = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, home, True)
    os.environ["VIBE_HOME"] = home
    os.environ["VIBE_TEST_DISABLE_KEYRING"] = "1"
    VNC = importlib.import_module("vibe_native_completion")
    Controller = importlib.import_module(
        "vibe.app_server._legacy_session_runtime").LegacySessionRuntimeController
    Registry = importlib.import_module("vibe.core.tools.mcp.registry").MCPRegistry
    InvalidRequestError = importlib.import_module("vibe.acp.exceptions").InvalidRequestError
    RequestError = importlib.import_module("acp").RequestError
    types = importlib.import_module("vibe.core.types")
    LLMChunk = types.LLMChunk
    LLMMessage = types.LLMMessage
    LLMUsage = types.LLMUsage
    exceptions = importlib.import_module("vibe.core.llm.exceptions")
    BackendError = exceptions.BackendError
    IncompleteStreamError = exceptions.IncompleteStreamError
    PayloadSummary = exceptions.PayloadSummary
    HTTPValidationError = importlib.import_module("mistralai.client.errors").HTTPValidationError
    HTTPValidationErrorData = importlib.import_module(
        "mistralai.client.errors.httpvalidationerror").HTTPValidationErrorData
    httpx = importlib.import_module("httpx")


class FakeBackend:
    def __init__(self):
        self.answer = None
        self.chunks = []
        self.error = None

    async def complete(self, **request):
        if self.error is not None:
            raise self.error
        return self.answer

    def complete_streaming(self, **request):
        async def generate():
            for chunk in self.chunks:
                yield chunk
            if self.error is not None:
                raise self.error

        return generate()


class FakeLoop:
    def __init__(self):
        self.session_id = "s1"
        self.backend = FakeBackend()
        self.config = SimpleNamespace(
            get_active_model=lambda: SimpleNamespace(alias="m", temperature=0.2),
            get_provider_for_model=lambda model: SimpleNamespace(
                name="mistral", api_key_env_var="MISTRAL_API_KEY"),
        )

    def _build_backend_metadata(self, kind):
        return SimpleNamespace(model_dump=lambda **kw: {})

    def _get_extra_headers(self, provider):
        return {}

    def _update_stats(self, **kw):
        pass


class VibeErrorsTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, Controller, "_open_runtime", Controller._open_runtime)
        self.addCleanup(setattr, Registry, "get_tools_async", Registry.get_tools_async)
        self.loop = FakeLoop()
        self.agent = self.install_agent()
        self.delays = []
        self.reschedules = []
        self.expire = False
        test = self

        def recorder(delay):
            test.delays.append(delay)

            class Ctx:
                async def __aenter__(self):
                    return self

                def reschedule(self, when):
                    test.reschedules.append(when - asyncio.get_running_loop().time())

                async def __aexit__(self, *exc):
                    if test.expire and exc[0] is None:
                        raise TimeoutError()
                    return False

            return Ctx()

        self.recorder = recorder

    def install_agent(self):
        """Install the extension on a fresh fake agent class whose session runtime is self.loop."""
        loop = self.loop

        async def fake_open(controller, *args, **kwargs):
            return SimpleNamespace(agent_loop=loop)

        Controller._open_runtime = fake_open

        class FakeClient:
            async def session_update(self, **kw):
                pass

        class FakeAgent:
            def __init__(self):
                self.client = FakeClient()

            def _get_session(self, session_id):
                return SimpleNamespace(id="s1")

        VNC.install(FakeAgent)
        asyncio.run(Controller._open_runtime(None))
        return FakeAgent()

    def call(self, agent=None, **params):
        with patch.object(VNC, "_timeout", self.recorder):
            return asyncio.run((agent or self.agent).ext_method("hermes/v1/complete", {
                "sessionId": "s1",
                "messages": [{"role": "user", "content": "hi"}],
                **params,
            }))

    def backend_error(self, status=402, parsed_error="API budget exhausted", body_text=json.dumps(BODY_2303)):
        summary = PayloadSummary(model="mistral-vibe-cli-latest", message_count=1, approx_chars=2,
                                 temperature=0.2, has_tools=False, tool_choice=None)
        return BackendError(provider="mistral", endpoint="http://127.0.0.1/v1", status=status,
                            reason="Payment Required",
                            headers={"authorization": "Bearer " + KEY, "x-request-id": "req-1"},
                            body_text=body_text, parsed_error=parsed_error, model="mistral-vibe-cli-latest",
                            payload_summary=summary)

    def validation_error(self):
        request = httpx.Request("POST", "http://127.0.0.1/v1/chat/completions")
        return HTTPValidationError(HTTPValidationErrorData(), httpx.Response(422, json=BODY_422, request=request))

    def useful_chunk(self):
        return LLMChunk(message=LLMMessage(role="assistant", content="a"))

    def test_timeout_error_carries_its_bound(self):
        self.expire = True
        self.loop.backend.answer = LLMChunk(
            message=LLMMessage(role="assistant", content="done"),
            usage=LLMUsage(prompt_tokens=1, completion_tokens=1),
        )
        timeouts = {"firstToken": 50, "idle": 10, "total": 300}
        cases = [
            ("non-stream total", [], dict(stream=False, timeouts=timeouts), 300.0, "total"),
            ("non-stream default total", [], dict(stream=False), 120.0, "total"),
            ("stream no chunk", [], dict(stream=True, timeouts=timeouts), 50.0, "firstToken"),
            ("stream empty chunk only", [LLMChunk(message=LLMMessage(role="assistant"))],
             dict(stream=True, timeouts=timeouts), 50.0, "firstToken"),
            ("stream one useful chunk then idle", [self.useful_chunk()],
             dict(stream=True, timeouts=timeouts), 10.0, "idle"),
        ]
        for label, chunks, params, seconds, name in cases:
            with self.subTest(case=label):
                self.loop.backend.chunks = chunks
                with self.assertRaises(InvalidRequestError) as ctx:
                    self.call(**params)
                text = f"Mistral Vibe sent no completion progress for {seconds:g} seconds"
                self.assertIs(type(ctx.exception), InvalidRequestError)
                self.assertEqual(ctx.exception.code, -32602)
                self.assertEqual(str(ctx.exception), text)
                self.assertEqual(ctx.exception.data, {"timeout": name, "seconds": seconds})
                self.assertIs(type(ctx.exception.data["seconds"]), float)
                self.assertEqual(ctx.exception.to_error_obj(), {
                    "code": -32602, "message": text, "data": {"timeout": name, "seconds": seconds}})
                self.assertIsInstance(ctx.exception.__cause__, TimeoutError)

    def test_backend_exceptions_become_internal_error(self):
        timeouts = {"firstToken": 50, "idle": 10, "total": 300}
        for stream in (False, True):
            cases = [
                ("402", [], self.backend_error(), BACKEND_402),
                ("422", [], self.validation_error(), BACKEND_422),
                ("network", [], self.backend_error(status=None, parsed_error="Network error", body_text=None),
                 BACKEND_NETWORK),
            ]
            if stream:
                cases.append(("402 after a chunk", [self.useful_chunk()], self.backend_error(), BACKEND_402))
            for label, chunks, error, backend in cases:
                with self.subTest(stream=stream, case=label):
                    self.loop.backend.chunks = chunks
                    self.loop.backend.error = error
                    with self.assertRaises(RequestError) as ctx:
                        self.call(stream=stream, timeouts=timeouts)
                    self.assertIs(type(ctx.exception), RequestError)
                    self.assertEqual(ctx.exception.code, -32603)
                    self.assertEqual(str(ctx.exception), "Internal error")
                    self.assertEqual(ctx.exception.data, {"details": str(error), "backend": backend})
                    self.assertEqual(ctx.exception.to_error_obj(), {
                        "code": -32603, "message": "Internal error",
                        "data": {"details": str(error), "backend": backend}})
                    self.assertIs(ctx.exception.__cause__, error)
                    self.assertNotIn(KEY, json.dumps(ctx.exception.data))
                    if label == "422":
                        self.assertEqual(json.loads(ctx.exception.data["details"]), BODY_422)

        for stream in (False, True):
            with self.subTest(stream=stream, error="ValueError"):
                error = ValueError("not a Mistral error")
                self.loop.backend.chunks = []
                self.loop.backend.error = error
                with self.assertRaises(ValueError) as ctx:
                    self.call(stream=stream, timeouts=timeouts)
                self.assertIs(ctx.exception, error)
                self.assertIs(type(ctx.exception), type(error))
            with self.subTest(stream=stream, error="IncompleteStreamError"):
                error = IncompleteStreamError("mistral", "mistral-vibe-cli-latest")
                self.loop.backend.chunks = []
                self.loop.backend.error = error
                with self.assertRaises(IncompleteStreamError) as ctx:
                    self.call(stream=stream, timeouts=timeouts)
                self.assertIs(ctx.exception, error)
                self.assertIs(type(ctx.exception), type(error))

    def test_missing_exception_classes_keep_todays_shape(self):
        with patch.dict(sys.modules, {"vibe.core.llm.exceptions": None}):
            agent = self.install_agent()
        error = self.backend_error()
        self.loop.backend.error = error
        with self.assertRaises(BackendError) as ctx:
            self.call(agent=agent, stream=False)
        self.assertIs(ctx.exception, error)
        error = self.validation_error()
        self.loop.backend.error = error
        with self.assertRaises(RequestError) as ctx:
            self.call(agent=agent, stream=False)
        self.assertEqual(ctx.exception.data, {"details": str(error), "backend": BACKEND_422})

        with patch.dict(sys.modules, {"mistralai.client.errors": None}):
            agent = self.install_agent()
        error = self.validation_error()
        self.loop.backend.error = error
        with self.assertRaises(HTTPValidationError) as ctx:
            self.call(agent=agent, stream=False)
        self.assertIs(ctx.exception, error)
        error = self.backend_error()
        self.loop.backend.error = error
        with self.assertRaises(RequestError) as ctx:
            self.call(agent=agent, stream=False)
        self.assertEqual(ctx.exception.data, {"details": str(error), "backend": BACKEND_402})

    def test_request_validation_errors_unchanged(self):
        with self.subTest(case="tool not supplied"):
            with self.assertRaises(InvalidRequestError) as ctx:
                self.call(stream=False, toolChoice={"type": "function", "function": {"name": "missing"}})
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)
            self.assertEqual(str(ctx.exception), "Requested tool was not supplied")
            self.assertIsNone(ctx.exception.data)

        with self.subTest(case="unsupported tool choice"):
            with self.assertRaises(InvalidRequestError) as ctx:
                self.call(stream=False, toolChoice="sometimes")
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)
            self.assertEqual(str(ctx.exception), "Unsupported tool choice")
            self.assertIsNone(ctx.exception.data)

        with self.subTest(case="invalid content"):
            with self.assertRaises(InvalidRequestError) as ctx:
                self.call(stream=False, messages=[{"role": "user", "content": 5}])
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)
            self.assertEqual(str(ctx.exception), "Invalid message content")
            self.assertIsNone(ctx.exception.data)

        with self.subTest(case="no messages"):
            with self.assertRaises(InvalidRequestError) as ctx:
                asyncio.run(self.agent.ext_method("hermes/v1/complete", {"sessionId": "s1"}))
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)
            self.assertEqual(str(ctx.exception), "'messages'")
            self.assertIsNone(ctx.exception.data)

        with self.subTest(case="other model"):
            with self.assertRaises(InvalidRequestError) as ctx:
                self.call(stream=False, model="other")
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)
            self.assertEqual(str(ctx.exception), "Vibe runtime did not activate the requested model")
            self.assertIsNone(ctx.exception.data)

        with self.subTest(case="no accounted completion"):
            self.loop.backend.answer = LLMChunk(message=LLMMessage(role="assistant", content="done"))
            with self.assertRaises(InvalidRequestError) as ctx:
                self.call(stream=False)
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)
            self.assertEqual(str(ctx.exception), "Vibe backend returned no accounted completion")
            self.assertIsNone(ctx.exception.data)

        with self.subTest(case="not the Mistral sign-in"):
            self.loop.config = SimpleNamespace(
                get_active_model=lambda: SimpleNamespace(alias="m", temperature=0.2),
                get_provider_for_model=lambda model: SimpleNamespace(
                    name="other", api_key_env_var="MISTRAL_API_KEY"))
            with self.assertRaises(InvalidRequestError) as ctx:
                self.call(stream=False)
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)
            self.assertEqual(str(ctx.exception),
                             "Hermes native completion requires Vibe's standard Mistral sign-in")
            self.assertIsNone(ctx.exception.data)

        self.loop.config = FakeLoop().config

        with self.subTest(case="no session runtime"):
            self.agent._get_session = lambda session_id: SimpleNamespace(id="other")
            with self.assertRaises(InvalidRequestError) as ctx:
                self.call(stream=False)
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)
            self.assertEqual(str(ctx.exception),
                             "Hermes native completion requires Vibe's Python session runtime")
            self.assertIsNone(ctx.exception.data)


if __name__ == "__main__":
    unittest.main()
