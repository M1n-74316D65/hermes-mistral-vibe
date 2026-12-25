"""r11 lot 3: the native mode on the real Vibe 3.2.7 wheel (brief N4 to N10).

V1 to V8 plus the adversarial extras, on the harness every tests_vibe file of r11 carries: install()
on a fresh VibeAcpAgent subclass, a stub UnifiedHarnessBackendAdapter registered through the wrapped
__init__, execute_mistral_completion replaced by a recorder, and a real LocalRuntimeAdapterConfig.
Nothing of Vibe is imported at module top; setUpModule() sets VIBE_HOME and VIBE_TEST_DISABLE_KEYRING
and imports everything.

READ_FILE_TOOL, BODIES, BACKENDS and RATE_LIMIT_BODY are copied literals: tests_contract is not
importable under the tests_vibe gate (test_contract_wire imports fake_mistral from its own directory).
"""
import asyncio
import contextlib
import dataclasses
import gc
import importlib
import inspect
import io
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import unittest
import uuid
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

KEY = "KEYMARK-not-a-real-provider-key"
TOKEN = "KEYMARK-snapshot-token"
HEADER_MARK = "KEYMARK-header-workspace"
CONV_1 = "f3f3c3b210c1a3e18787d9afa5b9ec7d11030debfd046f95b1c2a9ef10a29cac"
CONV_2 = "a" * 64
METHOD = "hermes/v1/complete"
STEP1_TEXT = "Hermes native completion requires Vibe's unified session runtime"
PROMPT_TEXT = "The Vibe agent loop is disabled: Hermes owns the tool loop"
AUTH_DETAILS = "Mistral Vibe sign-in required"
API_DETAILS = "Mistral API error"
NETWORK_DETAILS = "Network error"
RATE_LIMIT_BODY = {"object": "error", "message": "Requests rate limit exceeded", "type": "rate_limited",
                   "code": "1300"}
BODIES = {
    401: {"detail": "Unauthorized"},
    402: {"object": "error", "message": "API budget exhausted", "type": "billing_api_budget_exhausted",
          "code": "2303"},
    422: {"object": "error", "message": "Unprocessable", "type": "invalid_request_error"},
    500: {"object": "error", "message": "Internal server error", "type": "internal_error"},
}
BACKENDS = {
    401: {"status": 401, "message": "Unauthorized", "type": None, "code": None},
    402: {"status": 402, "message": "API budget exhausted", "type": "billing_api_budget_exhausted",
          "code": "2303"},
    422: {"status": 422, "message": "Unprocessable", "type": "invalid_request_error", "code": None},
    429: {"status": 429, "message": "Requests rate limit exceeded", "type": "rate_limited", "code": "1300"},
    500: {"status": 500, "message": "Internal server error", "type": "internal_error", "code": None},
}
NETWORK = {"status": None, "message": "Network error", "type": None, "code": None}
READ_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
}
TOOL_LAST = [
    {"role": "user", "content": "Read a.txt."},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function",
         "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "hello"},
]


def setUpModule():
    global VNC, VibeAcpAgent, Adapter, InvalidRequestError, RequestError, VIBE_HOME_DIR
    global HARNESS_MODULE, HARNESS_VIBE, RUNTIME_CONFIG, CREDENTIALS, PROTOCOL, ERRORS, HTTP_VALIDATION
    global httpx2, LocalRuntimeAdapterConfig, LocalModelRoute, ProviderCredentialSnapshot
    global ProviderAuthRequired, ProviderStreamDelta, RustCompletionResult, RustTokenUsage
    global RustTextContentBlock, RustReasoningPart, RustReasoningTextContent
    global RustCompletionResultToolCallPart, RustToolDefinition, SDKError, HTTPValidationError
    global HTTPValidationErrorData
    home = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, home, True)
    os.environ["VIBE_HOME"] = home
    os.environ["VIBE_TEST_DISABLE_KEYRING"] = "1"
    VIBE_HOME_DIR = Path(home)
    VNC = importlib.import_module("vibe_native_completion")
    VibeAcpAgent = importlib.import_module("vibe.acp.agent").VibeAcpAgent
    InvalidRequestError = importlib.import_module("vibe.acp.exceptions").InvalidRequestError
    RequestError = importlib.import_module("acp").RequestError
    Adapter = importlib.import_module(
        "vibe.app_server._unified_harness_backend_adapter").UnifiedHarnessBackendAdapter
    HARNESS_MODULE = importlib.import_module("mistralai_vibe_local_harness.vibe.adapters.mistral")
    HARNESS_VIBE = importlib.import_module("mistralai_vibe_local_harness.vibe")
    RUNTIME_CONFIG = importlib.import_module("mistralai_vibe_local_harness.vibe._runtime_config")
    CREDENTIALS = importlib.import_module("mistralai_vibe_local_harness.vibe._credentials")
    PROTOCOL = importlib.import_module("mistralai_vibe_local_harness.protocol")
    ERRORS = importlib.import_module("mistralai.client.errors")
    HTTP_VALIDATION = importlib.import_module("mistralai.client.errors.httpvalidationerror")
    httpx2 = importlib.import_module("httpx2")
    LocalRuntimeAdapterConfig = RUNTIME_CONFIG.LocalRuntimeAdapterConfig
    LocalModelRoute = getattr(RUNTIME_CONFIG, "LocalModelRoute", None)
    if LocalModelRoute is None:
        LocalModelRoute = HARNESS_VIBE.LocalModelRoute
    ProviderCredentialSnapshot = CREDENTIALS.ProviderCredentialSnapshot
    ProviderAuthRequired = CREDENTIALS.ProviderAuthRequired
    ProviderStreamDelta = getattr(HARNESS_VIBE, "ProviderStreamDelta", None)
    if ProviderStreamDelta is None:
        ProviderStreamDelta = CREDENTIALS.ProviderStreamDelta
    RustCompletionResult = PROTOCOL.RustCompletionResult
    RustTokenUsage = PROTOCOL.RustTokenUsage
    RustTextContentBlock = PROTOCOL.RustTextContentBlock
    RustReasoningPart = PROTOCOL.RustReasoningPart
    RustReasoningTextContent = PROTOCOL.RustReasoningTextContent
    RustCompletionResultToolCallPart = PROTOCOL.RustCompletionResultToolCallPart
    RustToolDefinition = PROTOCOL.RustToolDefinition
    SDKError = ERRORS.SDKError
    HTTPValidationError = getattr(ERRORS, "HTTPValidationError", None)
    if HTTPValidationError is None:
        HTTPValidationError = HTTP_VALIDATION.HTTPValidationError
    HTTPValidationErrorData = HTTP_VALIDATION.HTTPValidationErrorData


def no_timeout(delay):
    """Stands for vibe_native_completion._timeout: an async context manager that never expires."""

    class Ctx:
        async def __aenter__(self):
            return self

        def reschedule(self, when):
            pass

        async def __aexit__(self, *exc):
            return False

    return Ctx()


class CredentialsStub:
    """config.credentials: resolve() returns the next item (the last one repeated) and counts calls."""

    def __init__(self, items):
        self.items = list(items)
        self.calls = 0
        self.rejects = []

    async def resolve(self):
        item = self.items[min(self.calls, len(self.items) - 1)]
        self.calls += 1
        return item

    async def reject(self, *, observed_revision, reason):
        self.rejects.append({"observed_revision": observed_revision, "reason": reason})


class VibeNative3Test(unittest.TestCase):
    def setUp(self):
        # Remembered before install: restored in cleanup and compared in test_registry_and_mcp_patch.
        self.pre_install_mcp_discovery = Adapter.__dict__["_start_mcp_discovery"]
        self.addCleanup(setattr, Adapter, "_start_mcp_discovery", self.pre_install_mcp_discovery)

        def stub_init(adapter_self, session_id, config):
            adapter_self._session = SimpleNamespace(session_id=session_id)
            adapter_self._adapter_config = config

        init_patcher = patch.object(Adapter, "__init__", stub_init)
        init_patcher.start()
        self.addCleanup(init_patcher.stop)

        self.calls = []
        self.answers = []
        self.deltas = []
        # Started before install so the import inside install() sees the recorder.
        recorder_patcher = patch.object(HARNESS_MODULE, "execute_mistral_completion", self.recorder)
        recorder_patcher.start()
        self.addCleanup(recorder_patcher.stop)

        # Snapshots before install, for test_registry_and_mcp_patch.
        self.before_agent_base = dict(VibeAcpAgent.__dict__)
        self.before_adapter = dict(Adapter.__dict__)
        self.before_config_class = dict(LocalRuntimeAdapterConfig.__dict__)
        self.before_harness_module = dict(vars(HARNESS_MODULE))
        self.before_errors_module = dict(vars(ERRORS))
        self.before_httpx2 = dict(vars(httpx2))

        class Agent(VibeAcpAgent):
            pass

        self.agent_class = Agent
        self.before_agent_class = dict(Agent.__dict__)
        VNC.install(Agent)

        self.updates = []
        updates = self.updates

        class Client:
            async def session_update(self, **kwargs):
                updates.append(kwargs)

        self.agent = Agent.__new__(Agent)
        self.agent.sessions = {"s1": SimpleNamespace(id="s1")}
        self.agent.client = Client()

        self.credentials = CredentialsStub([self.make_snapshot("rev1")])
        self.metadata_calls = []

        def completion_metadata(purpose, count):
            self.metadata_calls.append((purpose, count))
            return {"purpose": purpose, "count": str(count)}

        self.config = LocalRuntimeAdapterConfig(
            credentials=self.credentials,
            active_model=LocalModelRoute(model="wire-model-1"),
            active_model_alias="offered-1",
            affinity_id=lambda: "s1",
            completion_metadata=completion_metadata,
            retry_max_elapsed_time_s=300.0,
        )
        self.adapter = Adapter("s1", self.config)

    async def recorder(self, messages, tools, config, credential, route, *, stream=True, metadata=None,
                       on_retry=None, on_delta=None, malformed=None):
        """Stands for execute_mistral_completion: records the call, sends the deltas, answers."""
        self.calls.append({
            "messages": messages, "tools": tools, "config": config, "credential": credential,
            "route": route, "stream": stream, "metadata": metadata, "on_retry": on_retry,
            "on_delta": on_delta, "malformed": malformed,
        })
        if on_delta is not None:
            for delta in self.deltas:
                await on_delta(delta)
        if self.answers:
            item = self.answers.pop(0)
        else:
            item = self.default_result()
        if isinstance(item, BaseException):
            raise item
        return item

    def default_result(self):
        return RustCompletionResult(
            parts=[RustTextContentBlock(text="done")],
            finish_reason="stop",
            usage=RustTokenUsage(input_tokens=5, output_tokens=2, total_tokens=7, cached_input_tokens=1),
        )

    def call(self, agent=None, **params):
        """One hermes/v1/complete call through the installed extension, watchdog disabled."""
        target = agent if agent is not None else self.agent
        with patch.object(VNC, "_timeout", no_timeout):
            return asyncio.run(target.ext_method(METHOD, {
                "sessionId": "s1",
                "messages": [{"role": "user", "content": "hi"}],
                **params,
            }))

    def reset(self, answers=(), items=None, deltas=()):
        """Clear the recorder and credential state between cases."""
        self.calls.clear()
        self.answers = list(answers)
        self.deltas = list(deltas)
        if items is not None:
            self.credentials.items = list(items)
        self.credentials.calls = 0
        self.credentials.rejects.clear()

    def make_snapshot(self, revision):
        return ProviderCredentialSnapshot(
            token=TOKEN,
            headers={"Authorization": "Bearer " + TOKEN, "x-external-workspace-id": HEADER_MARK},
            revision=revision,
        )

    def sdk_error(self, status, body, headers=None):
        request = httpx2.Request("POST", "http://127.0.0.1/v1/chat/completions")
        return SDKError("API error occurred",
                        httpx2.Response(status, json=body, headers=headers, request=request))

    def validation_error(self, body):
        request = httpx2.Request("POST", "http://127.0.0.1/v1/chat/completions")
        return HTTPValidationError(HTTPValidationErrorData(),
                                   httpx2.Response(422, json=body, request=request))

    def test_registry_and_mcp_patch(self):
        """V1 (N4): the registry, the MCP patch, and nothing else patched."""
        with self.subTest(case="a completion for a registered session"):
            self.reset()
            result = self.call()
            self.assertEqual(len(self.calls), 1)
            recorded = self.calls[0]
            self.assertIsNot(recorded["config"], self.config)
            self.assertIs(recorded["config"].active_model, self.config.active_model)
            self.assertIs(recorded["route"], self.config.active_model)
            self.assertEqual(result["message"], {"content": "done"})

        with self.subTest(case="install patches nothing else"):
            after = dict(VibeAcpAgent.__dict__)
            self.assertEqual(set(after), set(self.before_agent_base))
            for key, value in self.before_agent_base.items():
                self.assertIs(after[key], value, key)
            after = dict(Adapter.__dict__)
            self.assertEqual(set(after), set(self.before_adapter))
            changed = {key for key, value in after.items() if value is not self.before_adapter[key]}
            self.assertEqual(changed, {"__init__", "_start_mcp_discovery"})
            pairs = [
                ("config class", self.before_config_class, dict(LocalRuntimeAdapterConfig.__dict__)),
                ("harness module", self.before_harness_module, dict(vars(HARNESS_MODULE))),
                ("mistralai errors", self.before_errors_module, dict(vars(ERRORS))),
                ("httpx2", self.before_httpx2, dict(vars(httpx2))),
            ]
            for label, before, current in pairs:
                self.assertEqual(set(current), set(before), label)
                for key, value in before.items():
                    self.assertIs(current[key], value, f"{label}:{key}")
            after = dict(self.agent_class.__dict__)
            for key, value in self.before_agent_class.items():
                self.assertIs(after[key], value, key)
            new_callables = {key for key, value in after.items()
                             if key not in self.before_agent_class and callable(value)}
            self.assertEqual(new_callables, {"ext_method", "prompt", "close_session"})

        with self.subTest(case="mcp discovery is disabled"):
            self.assertIsNot(Adapter._start_mcp_discovery, self.pre_install_mcp_discovery)
            self.assertIsNone(Adapter._start_mcp_discovery(self.adapter))

            async def count_tasks():
                before = asyncio.all_tasks()
                Adapter._start_mcp_discovery(self.adapter)
                return before, asyncio.all_tasks()

            before, after = asyncio.run(count_tasks())
            self.assertEqual(before, after)

        with self.subTest(case="a released adapter leaves the registry"):
            self.agent.sessions["gone"] = SimpleNamespace(id="gone")
            adapter = Adapter("gone", self.config)
            ref = weakref.ref(adapter)
            del adapter
            gc.collect()
            self.assertIsNone(ref())
            self.reset()
            with self.assertRaises(InvalidRequestError) as ctx:
                self.call(sessionId="gone")
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)
            self.assertEqual(str(ctx.exception), STEP1_TEXT)
            self.assertEqual(self.calls, [])

        with self.subTest(case="an init exception propagates and stores nothing"):
            error = RuntimeError("KEYMARK-init")

            def raising_init(adapter_self, session_id, config):
                if session_id == "boom":
                    raise error
                adapter_self._session = SimpleNamespace(session_id=session_id)
                adapter_self._adapter_config = config

            # A fresh install inside the re-patch wraps raising_init, so the wrapper itself
            # must let the exception through and store nothing.
            with patch.object(Adapter, "__init__", raising_init):
                class BoomAgent(VibeAcpAgent):
                    pass

                VNC.install(BoomAgent)
                with self.assertRaises(RuntimeError) as ctx:
                    Adapter("boom", self.config)
                self.assertIs(ctx.exception, error)
            self.agent.sessions["boom"] = SimpleNamespace(id="boom")
            self.reset()
            with self.assertRaises(InvalidRequestError) as ctx:
                self.call(sessionId="boom")
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)
            self.assertEqual(str(ctx.exception), STEP1_TEXT)
            self.assertEqual(self.calls, [])

        with self.subTest(case="prompt is refused"):
            self.reset()
            with self.assertRaises(InvalidRequestError) as ctx:
                asyncio.run(self.agent.prompt("s1", []))
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)
            self.assertEqual(str(ctx.exception), PROMPT_TEXT)
            self.assertEqual(self.calls, [])

        with self.subTest(case="other extension methods are untouched"):
            received = []

            class Second(VibeAcpAgent):
                async def ext_method(self, method, params):
                    received.append((method, params))
                    return {"orig": method}

            VNC.install(Second)
            agent2 = Second.__new__(Second)
            agent2.sessions = {"s1": SimpleNamespace(id="s1")}

            class Client:
                async def session_update(self, **kwargs):
                    pass

            agent2.client = Client()
            params = {"key": "value"}
            result = asyncio.run(agent2.ext_method("other/x", params))
            self.assertEqual(result, {"orig": "other/x"})
            self.assertEqual(len(received), 1)
            self.assertEqual(received[0][0], "other/x")
            self.assertIs(received[0][1], params)
            result = asyncio.run(agent2.ext_method("_hermes/v1/complete", params))
            self.assertEqual(result, {"orig": "_hermes/v1/complete"})
            self.assertEqual(len(received), 2)
            self.assertIs(received[1][1], params)

    def test_resolve_not_credential_wait(self):
        """V2 (N6): resolve() once per attempt, no _credential_wait import, the auth error."""
        with self.subTest(case="resolve is called once per call"):
            self.reset()
            result = self.call()
            self.assertEqual(result["message"], {"content": "done"})
            self.assertEqual(self.credentials.calls, 1)
            self.assertEqual(len(self.calls), 1)

        with self.subTest(case="the credential wait module is never imported"):
            class Third(VibeAcpAgent):
                pass

            agent3 = Third.__new__(Third)
            agent3.sessions = {"s1": SimpleNamespace(id="s1")}

            class Client:
                async def session_update(self, **kwargs):
                    pass

            agent3.client = Client()
            # The harness package holds the submodule as an attribute: removed too, so that no import form finds it.
            package = sys.modules["mistralai_vibe_local_harness.vibe"]
            saved = package.__dict__.pop("_credential_wait", None)
            if saved is not None:
                self.addCleanup(setattr, package, "_credential_wait", saved)
            with patch.dict(sys.modules, {"mistralai_vibe_local_harness.vibe._credential_wait": None}):
                VNC.install(Third)
                result = self.call(agent=agent3)
            if saved is not None:
                setattr(package, "_credential_wait", saved)
            self.assertEqual(result["message"], {"content": "done"})

        def auth_data(code):
            return {"details": AUTH_DETAILS,
                    "backend": {"status": 401, "message": AUTH_DETAILS, "type": "vibe_auth_required",
                                "code": code}}

        cases = [
            ("signed_out", "signed_out", "signed_out"),
            ("a reason cut to 200 characters", "x" * 250, "x" * 200),
            ("no reason", None, None),
        ]
        self.assertEqual(len(cases), 3)
        for label, reason, code in cases:
            with self.subTest(case=label):
                self.reset(items=[ProviderAuthRequired(reason=reason, provider="mistral",
                                                       message="KEYMARK-auth-message")])
                with self.assertRaises(RequestError) as ctx:
                    self.call()
                self.assertIs(type(ctx.exception), RequestError)
                self.assertEqual(ctx.exception.code, -32603)
                self.assertEqual(ctx.exception.data, auth_data(code))
                self.assertEqual(self.credentials.calls, 1)
                self.assertEqual(self.calls, [])
                self.assertNotIn("KEYMARK-auth-message", json.dumps(ctx.exception.to_error_obj()))

        with self.subTest(case="unavailable is answered at once, never waited on"):
            required = ProviderAuthRequired(reason="unavailable", provider="mistral", message="KEYMARK-auth-message")
            self.reset(items=[required, self.make_snapshot("rev1")])
            with self.assertRaises(RequestError) as ctx:
                self.call()
            self.assertIs(type(ctx.exception), RequestError)
            self.assertEqual(ctx.exception.code, -32603)
            self.assertEqual(ctx.exception.data, auth_data("unavailable"))
            self.assertEqual(self.credentials.calls, 1)
            self.assertEqual(self.calls, [])

    def test_401_replay_once(self):
        """V3 (N6): a 401 is replayed once, only against a different revision."""
        seen = []
        rev1 = self.make_snapshot("rev1")
        rev2 = self.make_snapshot("rev2")
        rev3 = self.make_snapshot("rev3")
        unauthorized = self.sdk_error(401, BODIES[401])
        answer_401 = {"details": API_DETAILS, "backend": BACKENDS[401]}

        with self.subTest(case="a new revision after reject replays once"):
            self.reset(answers=[unauthorized], items=[rev1, rev2])
            result = self.call()
            self.assertEqual(len(self.calls), 2)
            self.assertIs(self.calls[1]["credential"], rev2)
            self.assertEqual(self.credentials.rejects,
                             [{"observed_revision": "rev1", "reason": "http_unauthorized"}])
            self.assertEqual(result["message"], {"content": "done"})
            seen.append(result)

        with self.subTest(case="the same revision after reject answers the 401"):
            self.reset(answers=[unauthorized], items=[rev1])
            with self.assertRaises(RequestError) as ctx:
                self.call()
            self.assertIs(type(ctx.exception), RequestError)
            self.assertEqual(ctx.exception.code, -32603)
            self.assertEqual(ctx.exception.data, answer_401)
            self.assertEqual(len(self.calls), 1)
            self.assertEqual(self.credentials.rejects,
                             [{"observed_revision": "rev1", "reason": "http_unauthorized"}])
            seen.append(ctx.exception.to_error_obj())

        with self.subTest(case="an auth required after reject answers the 401"):
            required = ProviderAuthRequired(reason="rejected", provider="mistral",
                                            message="KEYMARK-auth-message")
            self.reset(answers=[unauthorized], items=[rev1, required])
            with self.assertRaises(RequestError) as ctx:
                self.call()
            self.assertIs(type(ctx.exception), RequestError)
            self.assertEqual(ctx.exception.code, -32603)
            self.assertEqual(ctx.exception.data, answer_401)
            self.assertEqual(len(self.calls), 1)
            seen.append(ctx.exception.to_error_obj())

        with self.subTest(case="a 401 on every attempt stops after the replay"):
            self.reset(answers=[unauthorized, unauthorized, unauthorized], items=[rev1, rev2, rev3])
            with self.assertRaises(RequestError) as ctx:
                self.call()
            self.assertEqual(len(self.calls), 2)
            self.assertIs(self.calls[1]["credential"], rev2)
            self.assertEqual(self.credentials.rejects,
                             [{"observed_revision": "rev1", "reason": "http_unauthorized"}])
            self.assertEqual(self.credentials.calls, 2)
            self.assertEqual(ctx.exception.data, answer_401)
            seen.append(ctx.exception.to_error_obj())

        cases = [(403, {"detail": "Forbidden"}), (429, RATE_LIMIT_BODY)]
        self.assertEqual(len(cases), 2)
        for status, body in cases:
            with self.subTest(case=f"status {status} is not replayed"):
                self.reset(answers=[self.sdk_error(status, body)], items=[rev1])
                with self.assertRaises(RequestError) as ctx:
                    self.call()
                self.assertEqual(len(self.calls), 1)
                self.assertEqual(self.credentials.rejects, [])
                self.assertEqual(ctx.exception.data["details"], API_DETAILS)
                self.assertEqual(ctx.exception.data["backend"]["status"], status)
                seen.append(ctx.exception.to_error_obj())

        for answer in seen:
            text = json.dumps(answer)
            for marker in (KEY, TOKEN, HEADER_MARK):
                self.assertNotIn(marker, text)

    def test_error_classes(self):
        """V4 (N7): every error class leaves as an ACP RequestError, streamed and not."""
        seen = []
        request = httpx2.Request("POST", "http://127.0.0.1/v1/chat/completions")
        for stream in (False, True):
            cases = [
                ("401", self.sdk_error(401, BODIES[401]), API_DETAILS, BACKENDS[401]),
                ("402", self.sdk_error(402, BODIES[402]), API_DETAILS, BACKENDS[402]),
                ("422", self.validation_error(BODIES[422]), API_DETAILS, BACKENDS[422]),
                ("429", self.sdk_error(429, RATE_LIMIT_BODY), API_DETAILS, BACKENDS[429]),
                ("500", self.sdk_error(500, BODIES[500]), API_DETAILS, BACKENDS[500]),
                ("remote protocol", httpx2.RemoteProtocolError("boom", request=request),
                 NETWORK_DETAILS, NETWORK),
                ("connect error", httpx2.ConnectError("boom", request=request), NETWORK_DETAILS, NETWORK),
                ("read timeout", httpx2.ReadTimeout("boom", request=request), NETWORK_DETAILS, NETWORK),
            ]
            self.assertEqual(len(cases), 8)
            for label, error, details, backend in cases:
                with self.subTest(stream=stream, case=label):
                    self.reset(answers=[error], items=[self.make_snapshot("rev1")])
                    with self.assertRaises(RequestError) as ctx:
                        self.call(stream=stream)
                    self.assertIs(type(ctx.exception), RequestError)
                    self.assertEqual(ctx.exception.code, -32603)
                    self.assertEqual(ctx.exception.data, {"details": details, "backend": backend})
                    self.assertEqual(len(self.calls), 1)
                    seen.append(ctx.exception.to_error_obj())
            with self.subTest(stream=stream, case="a raw RuntimeError"):
                error = RuntimeError("KEYMARK-raw " + TOKEN)
                self.reset(answers=[error])
                with self.assertRaises(RequestError) as ctx:
                    self.call(stream=stream)
                self.assertIs(type(ctx.exception), RequestError)
                self.assertEqual(ctx.exception.code, -32603)
                self.assertEqual(ctx.exception.data,
                                 {"details": "Hermes native completion failed (RuntimeError)"})
                self.assertIs(ctx.exception.__cause__, error)
                text = json.dumps(ctx.exception.to_error_obj())
                self.assertNotIn("KEYMARK-raw", text)
                self.assertNotIn(TOKEN, text)
                seen.append(ctx.exception.to_error_obj())
            with self.subTest(stream=stream, case="a CancelledError propagates"):
                self.reset(answers=[asyncio.CancelledError()])
                with self.assertRaises(asyncio.CancelledError):
                    self.call(stream=stream)
            with self.subTest(stream=stream, case="an ACP RequestError passes unchanged"):
                error = RequestError(-32000, "KEYMARK-acp")
                self.reset(answers=[error])
                with self.assertRaises(RequestError) as ctx:
                    self.call(stream=stream)
                self.assertIs(ctx.exception, error)
        for answer in seen:
            text = json.dumps(answer)
            for marker in (KEY, TOKEN, HEADER_MARK):
                self.assertNotIn(marker, text)

    def test_conversion_table(self):
        """V5 (N5 step 4, F8): the 17 conversion cases give the measured protocol messages."""
        cases = [
            ("user_text",
             [{"role": "user", "content": "Reply with OK."}],
             [{"role": "user", "content": [{"type": "text", "text": "Reply with OK."}]}]),
            ("system_user",
             [{"role": "system", "content": "KEYMARK-system"}, {"role": "user", "content": "hi"}],
             [{"role": "system", "content": [{"type": "text", "text": "KEYMARK-system"}]},
              {"role": "user", "content": [{"type": "text", "text": "hi"}]}]),
            ("developer_role",
             [{"role": "developer", "content": "dev rules"}, {"role": "user", "content": "hi"}],
             [{"role": "system", "content": [{"type": "text", "text": "dev rules"}]},
              {"role": "user", "content": [{"type": "text", "text": "hi"}]}]),
            ("user_list_parts",
             [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}],
             [{"role": "user", "content": [{"type": "text", "text": "a\nb"}]}]),
            ("user_null",
             [{"role": "user", "content": None}],
             [{"role": "user", "content": [{"type": "text", "text": ""}]}]),
            ("empty_system",
             [{"role": "system", "content": ""}, {"role": "user", "content": "hi"}],
             [{"role": "system", "content": [{"type": "text", "text": ""}]},
              {"role": "user", "content": [{"type": "text", "text": "hi"}]}]),
            ("assistant_null_no_calls",
             [{"role": "user", "content": "hi"}, {"role": "assistant", "content": None},
              {"role": "user", "content": "again"}],
             [{"role": "user", "content": [{"type": "text", "text": "hi"}]},
              {"role": "assistant", "content": [{"type": "text", "text": ""}]},
              {"role": "user", "content": [{"type": "text", "text": "again"}]}]),
            ("assistant_reasoning",
             [{"role": "user", "content": "hi"},
              {"role": "assistant", "content": "answer", "reasoning_content": "KEYMARK-thought"},
              {"role": "user", "content": "again"}],
             [{"role": "user", "content": [{"type": "text", "text": "hi"}]},
              {"role": "assistant", "content": [
                  {"type": "reasoning", "content": [{"type": "text", "text": "KEYMARK-thought"}]},
                  {"type": "text", "text": "answer"}]},
              {"role": "user", "content": [{"type": "text", "text": "again"}]}]),
            ("two_tool_calls_two_results",
             [{"role": "user", "content": "read two"},
              {"role": "assistant", "content": None, "tool_calls": [
                  {"id": "call_a", "type": "function",
                   "function": {"name": "read_file", "arguments": '{"path": "a"}'}},
                  {"id": "call_b", "type": "function",
                   "function": {"name": "read_file", "arguments": '{"path": "b"}'}}]},
              {"role": "tool", "tool_call_id": "call_a", "content": "AAA"},
              {"role": "tool", "tool_call_id": "call_b", "content": [{"type": "text", "text": "BBB"}]}],
             [{"role": "user", "content": [{"type": "text", "text": "read two"}]},
              {"role": "assistant", "content": [
                  {"type": "tool_call", "id": "call_a", "name": "read_file",
                   "arguments": {"type": "json", "raw": '{"path": "a"}', "value": {"path": "a"}}},
                  {"type": "tool_call", "id": "call_b", "name": "read_file",
                   "arguments": {"type": "json", "raw": '{"path": "b"}', "value": {"path": "b"}}}]},
              {"role": "tool", "tool_call_id": "call_a", "name": "read_file", "outcome": "success",
               "content": [{"type": "text", "text": "AAA"}]},
              {"role": "tool", "tool_call_id": "call_b", "name": "read_file", "outcome": "success",
               "content": [{"type": "text", "text": "BBB"}]}]),
            ("tool_empty_result",
             [{"role": "user", "content": "x"},
              {"role": "assistant", "content": "", "tool_calls": [
                  {"id": "call_e", "type": "function",
                   "function": {"name": "read_file", "arguments": "{}"}}]},
              {"role": "tool", "tool_call_id": "call_e", "content": ""}],
             [{"role": "user", "content": [{"type": "text", "text": "x"}]},
              {"role": "assistant", "content": [
                  {"type": "tool_call", "id": "call_e", "name": "read_file",
                   "arguments": {"type": "json", "raw": "{}", "value": {}}}]},
              {"role": "tool", "tool_call_id": "call_e", "name": "read_file", "outcome": "success",
               "content": []}]),
            ("invalid_arguments",
             [{"role": "user", "content": "x"},
              {"role": "assistant", "content": None, "tool_calls": [
                  {"id": "call_i", "type": "function",
                   "function": {"name": "read_file", "arguments": "{not json"}}]},
              {"role": "tool", "tool_call_id": "call_i", "content": "err"}],
             [{"role": "user", "content": [{"type": "text", "text": "x"}]},
              {"role": "assistant", "content": [
                  {"type": "tool_call", "id": "call_i", "name": "read_file",
                   "arguments": {"type": "invalid_json", "raw": "{not json",
                                 "error": "Expecting property name enclosed in double quotes: "
                                          "line 1 column 2 (char 1)"}}]},
              {"role": "tool", "tool_call_id": "call_i", "name": "read_file", "outcome": "success",
               "content": [{"type": "text", "text": "err"}]}]),
            ("tool_name_on_row",
             [{"role": "user", "content": "x"},
              {"role": "tool", "tool_call_id": "orphan", "name": "lookup", "content": "res"}],
             [{"role": "user", "content": [{"type": "text", "text": "x"}]},
              {"role": "tool", "tool_call_id": "orphan", "name": "lookup", "outcome": "success",
               "content": [{"type": "text", "text": "res"}]}]),
            ("image_part",
             [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}]}],
             None),
            ("user_image_png",
             [{"role": "user", "content": [
                 {"type": "text", "text": "see"},
                 {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}],
             [{"role": "user", "content": [
                 {"type": "text", "text": "see"},
                 {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"}]}]),
            ("tool_image_png",
             [{"role": "user", "content": "shot"},
              {"role": "tool", "tool_call_id": "c1", "name": "take_shot", "content": [
                  {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}],
             [{"role": "user", "content": [{"type": "text", "text": "shot"}]},
              {"role": "tool", "tool_call_id": "c1", "name": "take_shot", "outcome": "success",
               "content": [{"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"}]}]),
            ("remote_image_rejected",
             [{"role": "user", "content": [
                 {"type": "image_url", "image_url": {"url": "https://example.com/secret.png"}}]}],
             None),
            ("input_audio_rejected",
             [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAAA"}}]}],
             None),
        ]
        self.assertEqual(len(cases), 17)
        for label, messages, expected in cases:
            with self.subTest(case=label):
                self.reset()
                if expected is None:
                    with self.assertRaises(InvalidRequestError) as ctx:
                        self.call(messages=messages, stream=False)
                    self.assertIs(type(ctx.exception), InvalidRequestError)
                    self.assertEqual(ctx.exception.code, -32602)
                    self.assertNotIn("secret.png", str(ctx.exception))
                    self.assertNotIn("AAAA", str(ctx.exception))
                    self.assertEqual(self.calls, [])
                    continue
                self.call(messages=messages, stream=False)
                self.assertEqual(len(self.calls), 1)
                dumped = [m.model_dump(mode="json", by_alias=True, exclude_none=True)
                          for m in self.calls[0]["messages"]]
                if label == "invalid_arguments":
                    actual = dumped[1]["content"][0]["arguments"]
                    wanted = expected[1]["content"][0]["arguments"]
                    error_text = actual.pop("error")
                    wanted.pop("error")
                    self.assertIsInstance(error_text, str)
                    self.assertTrue(error_text)
                self.assertEqual(dumped, expected)

    def test_result_mapping(self):
        """V6 (N8): parts, usage and finish reasons map to the contract answer."""
        usage = RustTokenUsage(input_tokens=50, output_tokens=7, total_tokens=57, cached_input_tokens=30)
        small = RustTokenUsage(input_tokens=5, output_tokens=2, total_tokens=7, cached_input_tokens=1)

        def completion(parts, finish, use):
            return RustCompletionResult(parts=parts, finish_reason=finish, usage=use)

        cases = [
            ("text, reasoning and two tool calls",
             completion([RustReasoningPart(content=[RustReasoningTextContent(text="r1")]),
                         RustTextContentBlock(text="answer"),
                         RustCompletionResultToolCallPart(id="c1", name="read_file",
                                                          arguments_json='{"path": "a"}'),
                         RustCompletionResultToolCallPart(id="c2", name="lookup", arguments_json="{}")],
                        "tool_call", usage),
             {"message": {"content": "answer", "reasoning_content": "r1",
                          "tool_calls": [
                              {"id": "c1", "type": "function",
                               "function": {"name": "read_file", "arguments": '{"path": "a"}'}},
                              {"id": "c2", "type": "function",
                               "function": {"name": "lookup", "arguments": "{}"}}]},
              "model": "offered-1",
              "usage": {"prompt_tokens": 50, "completion_tokens": 7, "cached_tokens": 30},
              "finishReason": "tool_calls"}),
            ("tool calls only",
             completion([RustCompletionResultToolCallPart(id="c1", name="read_file",
                                                          arguments_json='{"path": "a"}')],
                        "tool_call", small),
             {"message": {"tool_calls": [
                 {"id": "c1", "type": "function",
                  "function": {"name": "read_file", "arguments": '{"path": "a"}'}}]},
              "model": "offered-1",
              "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cached_tokens": 1},
              "finishReason": "tool_calls"}),
            ("an empty text part only",
             completion([RustTextContentBlock(text="")], "stop", small),
             {"message": {},
              "model": "offered-1",
              "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cached_tokens": 1},
              "finishReason": "stop"}),
        ]
        self.assertEqual(len(cases), 3)
        for label, answer, expected in cases:
            with self.subTest(case=label):
                self.reset(answers=[answer])
                self.assertEqual(self.call(), expected)

        finishes = [("stop", "stop"), ("length", "length"), ("content_filter", "content_filter"),
                    ("tool_call", "tool_calls"), ("other", None)]
        self.assertEqual(len(finishes), 5)
        for finish, expected in finishes:
            with self.subTest(case=f"finish reason {finish}"):
                self.reset(answers=[completion([RustTextContentBlock(text="done")], finish, small)])
                answer = self.call()
                self.assertIn("finishReason", answer)
                self.assertEqual(answer["finishReason"], expected)

    def test_per_call_config(self):
        """V7 (N5 step 5, N10): the per-call copy carries affinity, maxTokens and the retry bound."""
        fields_before = {f.name: getattr(self.config, f.name)
                         for f in dataclasses.fields(self.config)}

        valid = [1, 4096, 1_000_000]
        invalid = [0, True, 1.5, 1_000_001, -1, "100", None]
        cases = [(value, value) for value in valid] + [(value, None) for value in invalid]
        self.assertEqual(len(cases), 10)
        for value, expected in cases:
            with self.subTest(case=f"maxTokens {value!r}"):
                self.reset()
                self.call(maxTokens=value)
                self.assertEqual(len(self.calls), 1)
                self.assertEqual(self.calls[0]["config"].max_tokens, expected)

        bad_affinities = [CONV_1.upper(), "a" * 63, "a" * 65, "x\ny", CONV_1 + "\n",
                          CONV_1 + "\r\nx-injected: 1", chr(0xe9) * 64, "conv-1", 42, None, True,
                          [CONV_1], {"value": CONV_1}]
        self.assertEqual(len(bad_affinities), 13)
        affinity_cases = [(f"invalid affinity {index}", {"affinity": value})
                          for index, value in enumerate(bad_affinities)]
        affinity_cases.append(("no affinity key", {}))
        self.assertEqual(len(affinity_cases), 14)
        with self.subTest(case="valid affinity reaches the per-call config"):
            self.reset()
            result = self.call(affinity=CONV_1)
            self.assertEqual(result["message"], {"content": "done"})
            recorded = self.calls[-1]
            self.assertIs(recorded["stream"], False)
            config = recorded["config"]
            self.assertIsNot(config, self.config)
            self.assertEqual(config.affinity_id(), CONV_1)
            self.assertEqual(config.request_headers()["x-affinity"], CONV_1)
            self.assertIs(self.adapter._adapter_config, self.config)
            self.assertEqual(self.config.affinity_id(), "s1")
            metadata = recorded["metadata"]
            self.assertNotIn(CONV_1, json.dumps(metadata))
            self.assertEqual(sorted(metadata), ["count", "message_id", "purpose"])
            self.assertEqual(metadata["purpose"], "agent")
            self.assertEqual(metadata["count"], "0")
            self.assertEqual(uuid.UUID(metadata["message_id"]).version, 4)
        for label, extra in affinity_cases:
            with self.subTest(case=label):
                self.reset()
                self.call(**extra)
                self.assertEqual(len(self.calls), 1)
                config = self.calls[-1]["config"]
                self.assertEqual(config.affinity_id(), "s1")
                self.assertEqual(config.request_headers()["x-affinity"], "s1")
                self.assertIs(self.adapter._adapter_config, self.config)
                self.assertEqual(self.config.affinity_id(), "s1")
        with self.subTest(case="tool result last counts a secondary call"):
            self.reset()
            self.call(messages=TOOL_LAST)
            self.assertEqual(self.calls[-1]["metadata"]["count"], "1")
        with self.subTest(case="user message last counts a main call"):
            self.reset()
            self.call()
            self.assertEqual(self.calls[-1]["metadata"]["count"], "0")

        retry_cases = [
            ("stream firstToken 120", {"stream": True, "timeouts": {"firstToken": 120}}, 110.0),
            ("stream firstToken 5", {"stream": True, "timeouts": {"firstToken": 5}}, 0.0),
            ("stream firstToken 3600", {"stream": True, "timeouts": {"firstToken": 3600}}, 300.0),
            ("non-stream total 120", {"stream": False, "timeouts": {"total": 120}}, 110.0),
            ("non-stream total 5", {"stream": False, "timeouts": {"total": 5}}, 0.0),
        ]
        self.assertEqual(len(retry_cases), 5)
        for label, params, expected in retry_cases:
            with self.subTest(case=label):
                deltas = ([ProviderStreamDelta(text="do", reasoning="", tool_call=False)]
                          if params["stream"] else [])
                self.reset(deltas=deltas)
                self.call(**params)
                bound = self.calls[0]["config"].retry_max_elapsed_time_s
                self.assertEqual(bound, expected)
                self.assertGreaterEqual(bound, 0.0)

        with self.subTest(case="a lower session retry budget wins"):
            low = dataclasses.replace(self.config, retry_max_elapsed_time_s=2.0)
            self.agent.sessions["s2"] = SimpleNamespace(id="s2")
            adapter_low = Adapter("s2", low)
            self.assertIs(adapter_low._adapter_config, low)
            self.reset()
            self.call(sessionId="s2", stream=True, timeouts={"firstToken": 120})
            self.assertEqual(self.calls[0]["config"].retry_max_elapsed_time_s, 2.0)

        with self.subTest(case="two sessions concurrently keep their own config"):
            cfg2 = dataclasses.replace(self.config, active_model=LocalModelRoute(model="wire-model-2"))
            fields2_before = {f.name: getattr(cfg2, f.name) for f in dataclasses.fields(cfg2)}
            self.agent.sessions["s2"] = SimpleNamespace(id="s2")
            adapter2 = Adapter("s2", cfg2)
            recorded = []

            async def main():
                entered = 0
                both = asyncio.Event()

                async def waiting_recorder(messages, tools, config, credential, route, *, stream=True,
                                           metadata=None, on_retry=None, on_delta=None, malformed=None):
                    nonlocal entered
                    recorded.append({"config": config, "route": route, "credential": credential})
                    entered += 1
                    if entered == 2:
                        both.set()
                    await both.wait()
                    return self.default_result()

                with patch.object(HARNESS_MODULE, "execute_mistral_completion", waiting_recorder):
                    class Fourth(VibeAcpAgent):
                        pass

                    VNC.install(Fourth)
                    agent4 = Fourth.__new__(Fourth)
                    agent4.sessions = {"s1": SimpleNamespace(id="s1"), "s2": SimpleNamespace(id="s2")}

                    class Client:
                        async def session_update(self, **kwargs):
                            pass

                    agent4.client = Client()
                    with patch.object(VNC, "_timeout", no_timeout):
                        results = await asyncio.wait_for(asyncio.gather(
                            agent4.ext_method(METHOD, {
                                "sessionId": "s1", "messages": [{"role": "user", "content": "hi"}],
                                "affinity": CONV_1, "maxTokens": 11}),
                            agent4.ext_method(METHOD, {
                                "sessionId": "s2", "messages": [{"role": "user", "content": "hi"}],
                                "affinity": CONV_2, "maxTokens": 22}),
                        ), 10.0)
                return results

            results = asyncio.run(main())
            self.assertEqual(len(results), 2)
            for answer in results:
                self.assertEqual(answer["message"], {"content": "done"})
            self.assertEqual(len(recorded), 2)
            by_affinity = {entry["config"].affinity_id(): entry for entry in recorded}
            self.assertEqual(set(by_affinity), {CONV_1, CONV_2})
            first = by_affinity[CONV_1]
            self.assertIs(first["route"], self.config.active_model)
            self.assertEqual(first["config"].max_tokens, 11)
            second = by_affinity[CONV_2]
            self.assertIs(second["route"], cfg2.active_model)
            self.assertEqual(second["config"].max_tokens, 22)
            self.assertIs(adapter2._adapter_config, cfg2)
            for name, value in fields2_before.items():
                self.assertIs(getattr(cfg2, name), value, name)

        with self.subTest(case="the session config is never modified"):
            for name, value in fields_before.items():
                self.assertIs(getattr(self.config, name), value, name)
            self.assertIs(self.adapter._adapter_config, self.config)

    def test_tool_choice(self):
        """V8 (N5 step 4): toolChoice None/auto/forced send tools, none sends none, invalid raises."""
        chat_mod = importlib.import_module("mistralai.client.chat")
        chat_cls = chat_mod.Chat
        seen_kwargs = []

        async def fake_complete(chat_self, *args, **kwargs):
            seen_kwargs.append(("complete", dict(kwargs)))
            return self.default_result()

        async def fake_stream(chat_self, *args, **kwargs):
            seen_kwargs.append(("stream", dict(kwargs)))
            return self.default_result()

        chat_stub = chat_cls.__new__(chat_cls)

        async def chat_recorder(messages, tools, config, credential, route, *, stream=True,
                                metadata=None, on_retry=None, on_delta=None, malformed=None):
            self.calls.append({
                "messages": messages, "tools": tools, "config": config, "credential": credential,
                "route": route, "stream": stream, "metadata": metadata,
            })
            base_kwargs = {"model": route.model, "messages": messages}
            if tools:
                base_kwargs["tools"] = tools
                base_kwargs["parallel_tool_calls"] = True
            if stream:
                return await chat_stub.stream_async(**base_kwargs)
            return await chat_stub.complete_async(**base_kwargs)

        with (
            patch.object(chat_cls, "complete_async", fake_complete),
            patch.object(chat_cls, "stream_async", fake_stream),
            patch.object(HARNESS_MODULE, "execute_mistral_completion", chat_recorder),
        ):
            class ToolAgent(VibeAcpAgent):
                pass

            VNC.install(ToolAgent)
            tool_agent = ToolAgent.__new__(ToolAgent)
            tool_agent.sessions = {"s1": SimpleNamespace(id="s1")}
            tool_agent.client = self.agent.client

            forced_fn = {"type": "function", "function": {"name": "read_file"}}
            cases = [
                ("toolChoice None", None, "sent", None),
                ("auto", "auto", "sent", "auto"),
                ("none", "none", "empty", None),
                ("required", "required", "sent", "required"),
                ("any", "any", "sent", "any"),
                ("a named function that is supplied", forced_fn, "sent", forced_fn),
                ("a named function without type", {"function": {"name": "read_file"}}, "sent", forced_fn),
                ("a named function that is missing",
                 {"type": "function", "function": {"name": "missing"}}, "not_supplied", None),
                ("sometimes", "sometimes", "unsupported", None),
            ]
            texts = {"not_supplied": "Requested tool was not supplied",
                     "unsupported": "Unsupported tool choice"}
            for stream in (False, True):
                expected_kind = "stream" if stream else "complete"
                for label, choice, outcome, expected_wire in cases:
                    with self.subTest(stream=stream, case=label):
                        self.reset()
                        seen_kwargs.clear()
                        params = {"tools": [READ_FILE_TOOL], "stream": stream, "toolChoice": choice}
                        if outcome in ("sent", "empty"):
                            self.call(agent=tool_agent, **params)
                            self.assertEqual(len(self.calls), 1)
                            self.assertEqual(len(seen_kwargs), 1)
                            kind, kw = seen_kwargs[0]
                            self.assertEqual(kind, expected_kind)
                            tools = self.calls[0]["tools"]
                            if outcome == "sent":
                                self.assertEqual(len(tools), 1)
                                self.assertIsInstance(tools[0], RustToolDefinition)
                                self.assertEqual(tools[0].name, "read_file")
                                self.assertEqual(tools[0].parameters, READ_FILE_TOOL["function"]["parameters"])
                                self.assertTrue(tools[0].description.startswith("Read a file."))
                                self.assertIn("first_content_line", tools[0].description)
                            else:
                                self.assertEqual(tools, [])
                            if expected_wire is None:
                                self.assertNotIn("tool_choice", kw)
                            else:
                                self.assertEqual(kw["tool_choice"], expected_wire)
                        else:
                            with self.assertRaises(InvalidRequestError) as ctx:
                                self.call(agent=tool_agent, **params)
                            self.assertIs(type(ctx.exception), InvalidRequestError)
                            self.assertEqual(ctx.exception.code, -32602)
                            self.assertEqual(str(ctx.exception), texts[outcome])
                            self.assertEqual(self.calls, [])
                            self.assertEqual(seen_kwargs, [])
            with self.subTest(case="no tools parameter"):
                self.reset()
                seen_kwargs.clear()
                self.call(agent=tool_agent, stream=False)
                self.assertEqual(len(self.calls), 1)
                self.assertEqual(self.calls[0]["tools"], [])
                self.assertNotIn("tool_choice", seen_kwargs[0][1])
            with self.subTest(case="auto without tools omits tool_choice"):
                self.reset()
                seen_kwargs.clear()
                self.call(agent=tool_agent, stream=False, toolChoice="auto")
                self.assertEqual(len(self.calls), 1)
                self.assertNotIn("tool_choice", seen_kwargs[0][1])

    def test_tool_choice_response_format_and_sampling_validation_errors(self):
        """Task 3: invalid toolChoice, responseFormat, topP, stop, parallelToolCalls fail safely."""
        secret = "SECRET-PAYLOAD-MARKER-98765"
        self.assertTrue(callable(VNC.validate_tool_choice))
        self.assertTrue(callable(VNC.validate_response_format))
        self.assertTrue(callable(VNC.validate_extra_sampling))

        # Sampling-locked route still rejects invalid topP.
        locked_cfg = dataclasses.replace(
            self.config, active_model=LocalModelRoute(model="locked-model", picks_own_sampling=True)
        )
        self.agent.sessions["locked"] = SimpleNamespace(id="locked")
        locked_adapter = Adapter("locked", locked_cfg)
        self.assertIs(locked_adapter._adapter_config, locked_cfg)

        cases = [
            ("required with no tools", {"toolChoice": "required"},
             "Forced tool choice requires at least one tool", "s1"),
            ("any with no tools", {"toolChoice": "any"},
             "Forced tool choice requires at least one tool", "s1"),
            ("missing named tool", {"tools": [READ_FILE_TOOL],
                                    "toolChoice": {"type": "function", "function": {"name": secret}}},
             "Requested tool was not supplied", "s1"),
            ("bad toolChoice str", {"toolChoice": secret}, "Unsupported tool choice", "s1"),
            ("bad toolChoice int", {"toolChoice": 123}, "Unsupported tool choice", "s1"),
            ("bad toolChoice bool", {"toolChoice": True}, "Unsupported tool choice", "s1"),
            ("bad toolChoice type", {"tools": [READ_FILE_TOOL],
                                     "toolChoice": {"type": secret, "function": {"name": "read_file"}}},
             "Unsupported tool choice", "s1"),
            ("bad toolChoice fn shape", {"tools": [READ_FILE_TOOL],
                                         "toolChoice": {"type": "function", "function": secret}},
             "Unsupported tool choice", "s1"),
            ("bad toolChoice empty name", {"tools": [READ_FILE_TOOL],
                                           "toolChoice": {"type": "function", "function": {"name": ""}}},
             "Unsupported tool choice", "s1"),
            ("bad toolChoice int name", {"tools": [READ_FILE_TOOL],
                                         "toolChoice": {"type": "function", "function": {"name": 7}}},
             "Unsupported tool choice", "s1"),
            ("rf non-dict", {"responseFormat": secret}, "Unsupported response format", "s1"),
            ("rf unknown type", {"responseFormat": {"type": secret}}, "Unsupported response format", "s1"),
            ("rf missing json_schema", {"responseFormat": {"type": "json_schema"}},
             "Unsupported response format", "s1"),
            ("rf non-dict json_schema", {"responseFormat": {"type": "json_schema", "json_schema": secret}},
             "Unsupported response format", "s1"),
            ("rf empty name", {"responseFormat": {"type": "json_schema", "json_schema": {
                "name": "", "schema": {}}}}, "Unsupported response format", "s1"),
            ("rf whitespace name", {"responseFormat": {"type": "json_schema", "json_schema": {
                "name": "   ", "schema": {}}}}, "Unsupported response format", "s1"),
            ("rf long name", {"responseFormat": {"type": "json_schema", "json_schema": {
                "name": "a" * 81, "schema": {}}}}, "Unsupported response format", "s1"),
            ("rf Cc name", {"responseFormat": {"type": "json_schema", "json_schema": {
                "name": "ok\x00" + secret, "schema": {}}}}, "Unsupported response format", "s1"),
            ("rf Cf name", {"responseFormat": {"type": "json_schema", "json_schema": {
                "name": "ok\u200b" + secret, "schema": {}}}}, "Unsupported response format", "s1"),
            ("rf non-dict schema", {"responseFormat": {"type": "json_schema", "json_schema": {
                "name": "out", "schema": secret}}}, "Unsupported response format", "s1"),
            ("rf bad description", {"responseFormat": {"type": "json_schema", "json_schema": {
                "name": "out", "schema": {}, "description": 123}}}, "Unsupported response format", "s1"),
            ("rf bad strict", {"responseFormat": {"type": "json_schema", "json_schema": {
                "name": "out", "schema": {}, "strict": "yes"}}}, "Unsupported response format", "s1"),
            ("topP bool true", {"topP": True}, "Invalid topP", "s1"),
            ("topP bool false", {"topP": False}, "Invalid topP", "s1"),
            ("topP nan", {"topP": math.nan}, "Invalid topP", "s1"),
            ("topP inf", {"topP": math.inf}, "Invalid topP", "s1"),
            ("topP neg inf", {"topP": -math.inf}, "Invalid topP", "s1"),
            ("topP > 1", {"topP": 1.5}, "Invalid topP", "s1"),
            ("topP < 0", {"topP": -0.1}, "Invalid topP", "s1"),
            ("topP str", {"topP": secret}, "Invalid topP", "s1"),
            ("topP huge int", {"topP": 10 ** 400}, "Invalid topP", "s1"),
            ("topP invalid on locked route", {"topP": 1.5}, "Invalid topP", "locked"),
            ("stop empty str", {"stop": ""}, "Invalid stop sequence", "s1"),
            ("stop too long str", {"stop": secret * 20}, "Invalid stop sequence", "s1"),
            ("stop nul str", {"stop": "a\x00" + secret}, "Invalid stop sequence", "s1"),
            ("stop empty list", {"stop": []}, "Invalid stop sequence", "s1"),
            ("stop too many", {"stop": [secret] * 17}, "Invalid stop sequence", "s1"),
            ("stop list empty item", {"stop": [""]}, "Invalid stop sequence", "s1"),
            ("stop list too long item", {"stop": ["x" * 257]}, "Invalid stop sequence", "s1"),
            ("stop list nul item", {"stop": ["x\x00" + secret]}, "Invalid stop sequence", "s1"),
            ("stop list non-str", {"stop": [42]}, "Invalid stop sequence", "s1"),
            ("stop int", {"stop": 42}, "Invalid stop sequence", "s1"),
            ("ptc str", {"parallelToolCalls": secret}, "Invalid parallelToolCalls", "s1"),
            ("ptc int", {"parallelToolCalls": 1}, "Invalid parallelToolCalls", "s1"),
            ("ptc list", {"parallelToolCalls": []}, "Invalid parallelToolCalls", "s1"),
        ]
        for label, params, expected_msg, sid in cases:
            with self.subTest(case=label):
                self.reset()
                meta_before = len(self.metadata_calls)
                with self.assertRaises(InvalidRequestError) as ctx:
                    self.call(sessionId=sid, stream=False, **params)
                self.assertIs(type(ctx.exception), InvalidRequestError)
                self.assertEqual(ctx.exception.code, -32602)
                self.assertEqual(str(ctx.exception), expected_msg)
                self.assertNotIn(secret, str(ctx.exception))
                self.assertEqual(self.calls, [])
                self.assertEqual(self.credentials.calls, 0)
                self.assertEqual(len(self.metadata_calls), meta_before)

    def test_chat_kwarg_wrapper_forwards_options_and_idempotency(self):
        """Task 3: response_format, top_p, stop, parallel_tool_calls reach Chat; install is idempotent."""
        chat_mod = importlib.import_module("mistralai.client.chat")
        chat_cls = chat_mod.Chat
        seen = []
        fail_next = False

        async def fake_complete(chat_self, *args, **kwargs):
            seen.append(("complete", dict(kwargs)))
            if fail_next:
                raise RuntimeError("boom")
            return self.default_result()

        async def fake_stream(chat_self, *args, **kwargs):
            seen.append(("stream", dict(kwargs)))
            if fail_next:
                raise RuntimeError("boom")
            return self.default_result()

        chat_stub = chat_cls.__new__(chat_cls)

        async def chat_recorder(messages, tools, config, credential, route, *, stream=True,
                                metadata=None, on_retry=None, on_delta=None, malformed=None):
            base_kwargs = {"model": route.model, "messages": messages}
            if tools:
                base_kwargs["tools"] = tools
                base_kwargs["parallel_tool_calls"] = True
            if stream:
                return await chat_stub.stream_async(**base_kwargs)
            return await chat_stub.complete_async(**base_kwargs)

        locked_cfg = dataclasses.replace(
            self.config, active_model=LocalModelRoute(model="locked-model", picks_own_sampling=True)
        )
        self.agent.sessions["locked"] = SimpleNamespace(id="locked")
        locked_adapter = Adapter("locked", locked_cfg)
        self.assertIs(locked_adapter._adapter_config, locked_cfg)

        with (
            patch.object(chat_cls, "complete_async", fake_complete),
            patch.object(chat_cls, "stream_async", fake_stream),
            patch.object(HARNESS_MODULE, "execute_mistral_completion", chat_recorder),
        ):
            class WrapAgent(VibeAcpAgent):
                pass

            VNC.install(WrapAgent)
            first_complete = chat_cls.complete_async
            first_stream = chat_cls.stream_async
            self.assertTrue(getattr(first_complete, "_hermes_wrapped", False))
            self.assertTrue(getattr(first_stream, "_hermes_wrapped", False))
            self.assertTrue(inspect.iscoroutinefunction(first_complete))
            self.assertTrue(inspect.iscoroutinefunction(first_stream))

            # Calling install() twice must not double-wrap.
            VNC.install(WrapAgent)
            self.assertIs(chat_cls.complete_async, first_complete)
            self.assertIs(chat_cls.stream_async, first_stream)

            wrap_agent = WrapAgent.__new__(WrapAgent)
            wrap_agent.sessions = {"s1": SimpleNamespace(id="s1"), "locked": SimpleNamespace(id="locked")}
            wrap_agent.client = self.agent.client

            schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
            rf_schema = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema, "description": "desc", "strict": True},
            }

            async def call_and_check_reset(params, *, expect_exc=None):
                with patch.object(VNC, "_timeout", no_timeout):
                    if expect_exc is None:
                        await wrap_agent.ext_method(METHOD, {
                            "sessionId": "s1",
                            "messages": [{"role": "user", "content": "hi"}],
                            **params,
                        })
                    else:
                        with self.assertRaises(expect_exc):
                            await wrap_agent.ext_method(METHOD, {
                                "sessionId": "s1",
                                "messages": [{"role": "user", "content": "hi"}],
                                **params,
                            })
                    self.assertIsNone(VNC._CHAT_EXTRA_KWARGS.get())

            for stream in (False, True):
                with self.subTest(stream=stream, case="all options forwarded"):
                    seen.clear()
                    stop_list = ["END", "STOP"]
                    asyncio.run(call_and_check_reset({
                        "stream": stream,
                        "tools": [READ_FILE_TOOL],
                        "toolChoice": "required",
                        "responseFormat": rf_schema,
                        "topP": 0.5,
                        "stop": stop_list,
                        "parallelToolCalls": False,
                    }))
                    self.assertEqual(len(seen), 1)
                    kind, kw = seen[0]
                    self.assertEqual(kind, "stream" if stream else "complete")
                    self.assertEqual(kw["tool_choice"], "required")
                    self.assertEqual(kw["response_format"], rf_schema)
                    self.assertEqual(kw["top_p"], 0.5)
                    self.assertEqual(kw["stop"], ["END", "STOP"])
                    self.assertIsNot(kw["stop"], stop_list)
                    self.assertIs(kw["parallel_tool_calls"], False)

                with self.subTest(stream=stream, case="json_object and string stop"):
                    seen.clear()
                    self.call(
                        agent=wrap_agent,
                        stream=stream,
                        responseFormat={"type": "json_object"},
                        stop="DONE",
                        parallelToolCalls=False,  # omitted because tools=[]
                    )
                    _, kw = seen[0]
                    self.assertEqual(kw["response_format"], {"type": "json_object"})
                    self.assertEqual(kw["stop"], "DONE")
                    self.assertNotIn("parallel_tool_calls", kw)

                with self.subTest(stream=stream, case="json_schema strips None optional fields"):
                    seen.clear()
                    self.call(
                        agent=wrap_agent,
                        stream=stream,
                        responseFormat={"type": "json_schema", "json_schema": {
                            "name": "s", "schema": schema, "description": None, "strict": None,
                        }},
                    )
                    self.assertEqual(seen[0][1]["response_format"], {
                        "type": "json_schema", "json_schema": {"name": "s", "schema": schema},
                    })

            with self.subTest(case="text response format and sampling-locked route omits top_p"):
                seen.clear()
                self.call(
                    agent=wrap_agent,
                    sessionId="locked",
                    stream=False,
                    responseFormat={"type": "text"},
                    topP=0.5,
                    stop="HALT",
                )
                _, kw = seen[0]
                self.assertEqual(kw["response_format"], {"type": "text"})
                self.assertEqual(kw["stop"], "HALT")
                self.assertNotIn("top_p", kw)

            with self.subTest(case="ContextVar resets on exception"):
                seen.clear()
                fail_next = True
                try:
                    asyncio.run(call_and_check_reset(
                        {"stream": False, "responseFormat": {"type": "json_object"}},
                        expect_exc=RequestError,
                    ))
                finally:
                    fail_next = False

            with self.subTest(case="ContextVar resets on cancellation"):
                seen.clear()

                async def cancel_complete(chat_self, *args, **kwargs):
                    raise asyncio.CancelledError()

                async def run_cancel():
                    with patch.object(chat_cls, "complete_async", cancel_complete):
                        VNC.install(WrapAgent)
                        await call_and_check_reset(
                            {"stream": False, "responseFormat": {"type": "json_object"}},
                            expect_exc=asyncio.CancelledError,
                        )

                asyncio.run(run_cancel())

    def test_chat_kwarg_wrapper_concurrent_isolation(self):
        """Task 3: concurrent asyncio.gather calls keep _CHAT_EXTRA_KWARGS isolated per task."""
        chat_mod = importlib.import_module("mistralai.client.chat")
        chat_cls = chat_mod.Chat
        observed = []

        async def fake_complete(chat_self, *args, **kwargs):
            observed.append(dict(kwargs))
            return self.default_result()

        chat_stub = chat_cls.__new__(chat_cls)

        async def main():
            entered = 0
            both = asyncio.Event()

            async def barrier_recorder(messages, tools, config, credential, route, *, stream=True,
                                       metadata=None, on_retry=None, on_delta=None, malformed=None):
                nonlocal entered
                entered += 1
                if entered == 2:
                    both.set()
                await both.wait()
                return await chat_stub.complete_async(
                    model=route.model, messages=messages, tools=tools, parallel_tool_calls=True
                )

            with (
                patch.object(chat_cls, "complete_async", fake_complete),
                patch.object(HARNESS_MODULE, "execute_mistral_completion", barrier_recorder),
            ):
                class ConcAgent(VibeAcpAgent):
                    pass

                VNC.install(ConcAgent)
                conc_agent = ConcAgent.__new__(ConcAgent)
                conc_agent.sessions = {"s1": SimpleNamespace(id="s1")}
                conc_agent.client = self.agent.client
                rf_b = {"type": "json_schema", "json_schema": {"name": "b", "schema": {"type": "object"}}}

                async def run_one(params):
                    await conc_agent.ext_method(METHOD, params)
                    self.assertIsNone(VNC._CHAT_EXTRA_KWARGS.get())

                with patch.object(VNC, "_timeout", no_timeout):
                    await asyncio.wait_for(asyncio.gather(
                        run_one({
                            "sessionId": "s1",
                            "messages": [{"role": "user", "content": "one"}],
                            "tools": [READ_FILE_TOOL],
                            "toolChoice": "required",
                            "responseFormat": {"type": "json_object"},
                            "topP": 0.2,
                            "stop": ["A"],
                            "parallelToolCalls": True,
                        }),
                        run_one({
                            "sessionId": "s1",
                            "messages": [{"role": "user", "content": "two"}],
                            "tools": [READ_FILE_TOOL],
                            "toolChoice": {"type": "function", "function": {"name": "read_file"}},
                            "responseFormat": rf_b,
                            "topP": 0.9,
                            "stop": ["B"],
                            "parallelToolCalls": False,
                        }),
                    ), 10.0)
                self.assertIsNone(VNC._CHAT_EXTRA_KWARGS.get())

        asyncio.run(main())
        self.assertEqual(len(observed), 2)
        by_stop = {tuple(kw["stop"]): kw for kw in observed}
        self.assertEqual(set(by_stop), {("A",), ("B",)})
        self.assertEqual(by_stop[("A",)]["tool_choice"], "required")
        self.assertEqual(by_stop[("A",)]["response_format"], {"type": "json_object"})
        self.assertEqual(by_stop[("A",)]["top_p"], 0.2)
        self.assertIs(by_stop[("A",)]["parallel_tool_calls"], True)
        self.assertEqual(by_stop[("B",)]["tool_choice"],
                         {"type": "function", "function": {"name": "read_file"}})
        self.assertEqual(by_stop[("B",)]["response_format"],
                         {"type": "json_schema", "json_schema": {"name": "b", "schema": {"type": "object"}}})
        self.assertEqual(by_stop[("B",)]["top_p"], 0.9)
        self.assertIs(by_stop[("B",)]["parallel_tool_calls"], False)

    def test_secrets_never_leave(self):
        """N6 threat model: no marker reaches an answer, stderr, a log record or VIBE_HOME."""
        stderr = io.StringIO()
        records = []

        class Keeper(logging.Handler):
            def emit(self, record):
                records.append(self.format(record))

        handler = Keeper()
        handler.setLevel(logging.DEBUG)
        root = logging.getLogger()
        old_level = root.level
        root.addHandler(handler)
        root.setLevel(logging.DEBUG)
        self.addCleanup(root.removeHandler, handler)
        self.addCleanup(root.setLevel, old_level)
        answers = []
        with contextlib.redirect_stderr(stderr):
            self.reset()
            answers.append(self.call())

            body = {"object": "error", "message": "API budget exhausted",
                    "type": "billing_api_budget_exhausted", "code": "2303", "debug_echo": TOKEN}
            self.reset(answers=[self.sdk_error(402, body, headers={"x-echo": TOKEN})])
            with self.assertRaises(RequestError) as ctx:
                self.call()
            answers.append(ctx.exception.to_error_obj())

            self.reset(answers=[RuntimeError(TOKEN)])
            with self.assertRaises(RequestError) as ctx:
                self.call()
            answers.append(ctx.exception.to_error_obj())

            rev1 = self.make_snapshot("rev1")
            rev2 = self.make_snapshot("rev2")
            self.reset(answers=[self.sdk_error(401, BODIES[401])], items=[rev1, rev2])
            answers.append(self.call())

            self.reset(items=[ProviderAuthRequired(reason="signed_out", provider="mistral",
                                                   message="KEYMARK-auth-message")])
            with self.assertRaises(RequestError) as ctx:
                self.call()
            answers.append(ctx.exception.to_error_obj())
        for answer in answers:
            text = json.dumps(answer)
            for marker in (KEY, TOKEN, HEADER_MARK):
                self.assertNotIn(marker, text)
        stderr_text = stderr.getvalue()
        for marker in (KEY, TOKEN, HEADER_MARK):
            self.assertNotIn(marker, stderr_text)
        self.assertNotIn("Traceback", stderr_text)
        for record in records:
            for marker in (KEY, TOKEN, HEADER_MARK):
                self.assertNotIn(marker, record)
        for path in sorted(VIBE_HOME_DIR.rglob("*")):
            if path.is_file():
                data = path.read_bytes()
                for marker in (KEY, TOKEN, HEADER_MARK):
                    self.assertNotIn(marker.encode(), data)

    def test_missing_attributes_are_invalid_request(self):
        """N2: attributes read at call time answer InvalidRequestError, never AttributeError."""
        with self.subTest(case="an adapter without _adapter_config"):
            def bare_init(adapter_self, session_id, config):
                adapter_self._session = SimpleNamespace(session_id=session_id)

            # A fresh install inside the re-patch registers an adapter that bare_init left
            # without _adapter_config.
            with patch.object(Adapter, "__init__", bare_init):
                class Fifth(VibeAcpAgent):
                    pass

                VNC.install(Fifth)
                adapter5 = Adapter("s5", self.config)
            self.assertIsNone(getattr(adapter5, "_adapter_config", None))
            self.agent.sessions["s5"] = SimpleNamespace(id="s5")
            self.reset()
            with self.assertRaises(InvalidRequestError) as ctx:
                self.call(sessionId="s5")
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)
            self.assertEqual(str(ctx.exception), STEP1_TEXT)
            self.assertEqual(self.calls, [])

        with self.subTest(case="a config without the required fields"):
            odd = SimpleNamespace(backend="mistral", active_model_alias="offered-1")
            self.agent.sessions["odd"] = SimpleNamespace(id="odd")
            adapter_odd = Adapter("odd", odd)
            self.assertIs(adapter_odd._adapter_config, odd)
            self.reset()
            with self.assertRaises(InvalidRequestError) as ctx:
                self.call(sessionId="odd")
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)
            self.assertEqual(self.calls, [])

        with self.subTest(case="a result without parts"):
            broken = SimpleNamespace(
                finish_reason="stop",
                usage=RustTokenUsage(input_tokens=5, output_tokens=2, total_tokens=7,
                                     cached_input_tokens=1))
            self.reset(answers=[broken])
            with self.assertRaises(InvalidRequestError) as ctx:
                self.call()
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)

        with self.subTest(case="a delta without text"):
            self.reset(deltas=[SimpleNamespace(reasoning="", tool_call=False)])
            with self.assertRaises(InvalidRequestError) as ctx:
                self.call(stream=True)
            self.assertIs(type(ctx.exception), InvalidRequestError)
            self.assertEqual(ctx.exception.code, -32602)

    def test_cancellation_leaves_nothing(self):
        """N7: a cancelled call propagates CancelledError and leaves no task, reject or update."""
        async def main():
            entered = asyncio.Event()
            never = asyncio.Event()
            updates = []

            async def blocking_recorder(messages, tools, config, credential, route, *, stream=True,
                                        metadata=None, on_retry=None, on_delta=None, malformed=None):
                entered.set()
                await never.wait()
                return self.default_result()

            with patch.object(HARNESS_MODULE, "execute_mistral_completion", blocking_recorder):
                class Sixth(VibeAcpAgent):
                    pass

                VNC.install(Sixth)
                agent6 = Sixth.__new__(Sixth)
                agent6.sessions = {"s1": SimpleNamespace(id="s1")}

                class Client:
                    async def session_update(self, **kwargs):
                        updates.append(kwargs)

                agent6.client = Client()
                with patch.object(VNC, "_timeout", no_timeout):
                    task = asyncio.create_task(agent6.ext_method(METHOD, {
                        "sessionId": "s1", "messages": [{"role": "user", "content": "hi"}]}))
                    await asyncio.wait_for(entered.wait(), 10.0)
                    task.cancel()
                    try:
                        pending = (await asyncio.wait({task}, timeout=10.0))[1]
                        self.assertEqual(pending, set())
                        with self.assertRaises(asyncio.CancelledError):
                            await task
                    finally:
                        never.set()
                    self.assertEqual(asyncio.all_tasks(), {asyncio.current_task()})
            return updates

        updates = asyncio.run(main())
        self.assertEqual(updates, [])
        self.assertEqual(self.credentials.rejects, [])

    def test_models_extension_returns_effective_context_and_vision(self):
        self.assertEqual(VNC.MODELS_METHOD, "hermes/v1/models")
        self.assertEqual(VNC.effective_context_length(1_048_576, 400_000), 400_000)
        self.assertEqual(VNC.effective_context_length(262_144, None), 262_144)
        self.assertIsNone(VNC.effective_context_length(None, None))
        self.assertIsNone(VNC.effective_context_length(True, False))
        self.assertEqual(VNC.effective_context_length(0, 400_000), 400_000)
        models = [
            SimpleNamespace(alias="m-capped", max_context_length=1_048_576,
                            auto_compact_threshold=400_000, supports_images=True, requires=None),
            SimpleNamespace(alias="m-raw", max_context_length=262_144,
                            auto_compact_threshold=None, supports_images=False, requires=None),
            SimpleNamespace(alias="m-none", max_context_length=None,
                            auto_compact_threshold=None, supports_images=0, requires=None),
            SimpleNamespace(alias="m-locked", max_context_length=128_000,
                            auto_compact_threshold=None, supports_images=True, requires="pro"),
            SimpleNamespace(alias="", max_context_length=128_000,
                            auto_compact_threshold=None, supports_images=False, requires=None),
        ]
        self.agent.sessions["s1"] = SimpleNamespace(
            id="s1",
            app_server=SimpleNamespace(
                resources=SimpleNamespace(
                    config=SimpleNamespace(current=SimpleNamespace(models=models)))),
        )
        result = asyncio.run(self.agent.ext_method(VNC.MODELS_METHOD, {"sessionId": "s1"}))
        self.assertEqual(result, {
            "models": [
                {"id": "m-capped", "contextLength": 400_000, "supportsImages": True},
                {"id": "m-raw", "contextLength": 262_144, "supportsImages": False},
                {"id": "m-none", "contextLength": None, "supportsImages": False},
            ],
            "aliases": {},
        })

    def test_models_extension_aliases_dedup_collision_and_cap(self):
        alias_mod = importlib.import_module("vibe.core.config._model_aliases")
        many_aliases = [f"m-many-{i:03d}" for i in range(70)]
        models = [
            SimpleNamespace(alias="m-alpha", max_context_length=128_000, auto_compact_threshold=None,
                            supports_images=True, requires=None,
                            aliases=["alpha-short", "m-beta", "shared", "bad alias!", "x" * 81, 42, "m-alpha",
                                     "alpha-short"]),
            SimpleNamespace(alias="m-beta", max_context_length=128_000, auto_compact_threshold=None,
                            supports_images=False, requires=None,
                            aliases=("beta-short", "shared", *many_aliases)),
            SimpleNamespace(alias="m-locked", max_context_length=128_000, auto_compact_threshold=None,
                            supports_images=True, requires="pro", aliases=["locked-alias"]),
        ]
        self.agent.sessions["s1"] = SimpleNamespace(
            id="s1",
            app_server=SimpleNamespace(
                resources=SimpleNamespace(
                    config=SimpleNamespace(current=SimpleNamespace(models=models)))),
        )
        result = asyncio.run(self.agent.ext_method(VNC.MODELS_METHOD, {"sessionId": "s1"}))
        self.assertEqual([row["id"] for row in result["models"]], ["m-alpha", "m-beta"])
        aliases = result["aliases"]
        self.assertEqual(aliases["alpha-short"], "m-alpha")
        self.assertEqual(aliases["beta-short"], "m-beta")
        self.assertNotIn("m-beta", aliases)
        self.assertNotIn("shared", aliases)
        self.assertNotIn("locked-alias", aliases)
        self.assertNotIn("bad alias!", aliases)
        self.assertEqual(len(aliases), 64)

        # Fallback path when build_alias_index raises or returns unexpected shape.
        for side_effect in (RuntimeError("boom"), object()):
            with self.subTest(side_effect=type(side_effect).__name__):
                with patch.object(alias_mod, "build_alias_index",
                                  side_effect=side_effect if isinstance(side_effect, Exception) else None,
                                  return_value=None if isinstance(side_effect, Exception) else side_effect):
                    fb = asyncio.run(self.agent.ext_method(VNC.MODELS_METHOD, {"sessionId": "s1"}))
                self.assertEqual(fb["aliases"]["alpha-short"], "m-alpha")
                self.assertEqual(fb["aliases"]["beta-short"], "m-beta")
                self.assertNotIn("m-beta", fb["aliases"])
                self.assertNotIn("shared", fb["aliases"])
                self.assertEqual(len(fb["aliases"]), 64)


    def test_parse_image_url_checks_raw_b64_length_before_stripping_whitespace(self):
        padded = (" " * (VNC.MAX_IMAGE_B64_BYTES + 1)) + "iVBORw0KGgo="
        part = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{padded}"}}
        with self.assertRaises(ValueError) as ctx:
            VNC.parse_image_url(part)
        self.assertEqual(str(ctx.exception), "Image data exceeds maximum size")


if __name__ == "__main__":
    unittest.main()
