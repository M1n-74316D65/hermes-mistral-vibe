"""r13b unit tests T1 to T6, S1 to S6 and R1 to R6 (brief B1 to B3 and B10): Hermes' temperature and reasoning
word on a per-call route copy, and the status of an error Mistral reports inside a started stream, on the real
wheel's classes.

The watchdog is the real asyncio.timeout. The harness is a scripted stand-in that records the route it is given
and raises the wheel's own ProviderStreamError.
"""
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
TIMEOUTS = {"firstToken": 60, "idle": 35, "total": 60}


def setUpModule():
    global VNC, VibeAcpAgent, InvalidRequestError, RequestError, Adapter, HARNESS_MODULE, ProviderStreamDelta
    global LocalRuntimeAdapterConfig, LocalModelRoute, ProviderCredentialSnapshot, RustCompletionResult
    global RustTokenUsage, RustTextContentBlock, SDKError, httpx2, ProviderStreamError
    home = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, home, True)
    os.environ["VIBE_HOME"] = home
    os.environ["VIBE_TEST_DISABLE_KEYRING"] = "1"
    VNC = importlib.import_module("vibe_native_completion")
    VibeAcpAgent = importlib.import_module("vibe.acp.agent").VibeAcpAgent
    InvalidRequestError = importlib.import_module("vibe.acp.exceptions").InvalidRequestError
    RequestError = importlib.import_module("acp").RequestError
    Adapter = importlib.import_module(
        "vibe.app_server._unified_harness_backend_adapter").UnifiedHarnessBackendAdapter
    HARNESS_MODULE = importlib.import_module("mistralai_vibe_local_harness.vibe.adapters.mistral")
    ProviderStreamDelta = importlib.import_module("mistralai_vibe_local_harness.vibe").ProviderStreamDelta
    runtime_config = importlib.import_module("mistralai_vibe_local_harness.vibe._runtime_config")
    LocalRuntimeAdapterConfig = runtime_config.LocalRuntimeAdapterConfig
    LocalModelRoute = runtime_config.LocalModelRoute
    ProviderCredentialSnapshot = importlib.import_module(
        "mistralai_vibe_local_harness.vibe._credentials").ProviderCredentialSnapshot
    protocol = importlib.import_module("mistralai_vibe_local_harness.protocol")
    RustCompletionResult = protocol.RustCompletionResult
    RustTokenUsage = protocol.RustTokenUsage
    RustTextContentBlock = protocol.RustTextContentBlock
    SDKError = importlib.import_module("mistralai.client.errors").SDKError
    httpx2 = importlib.import_module("httpx2")
    ProviderStreamError = importlib.import_module(
        "mistralai_vibe_local_harness.vibe.adapters._provider_failure").ProviderStreamError


def text_result(text):
    return RustCompletionResult(parts=[RustTextContentBlock(text=text)], finish_reason="stop",
                                usage=RustTokenUsage(input_tokens=5, output_tokens=2, total_tokens=7,
                                                     cached_input_tokens=1))


def sdk_401():
    request = httpx2.Request("POST", "http://127.0.0.1/v1/chat/completions")
    return SDKError("API error occurred", httpx2.Response(401, json={"message": "Unauthorized"}, request=request))


class Credentials:
    def __init__(self, items):
        self.items = list(items)
        self.calls = 0
        self.rejections = []

    async def resolve(self):
        self.calls += 1
        return self.items[min(self.calls - 1, len(self.items) - 1)]

    async def reject(self, *, observed_revision, reason):
        self.rejections.append((observed_revision, reason))


class FakeClient:
    def __init__(self):
        self.updates = []

    async def session_update(self, **kwargs):
        self.updates.append(kwargs)


class Base(unittest.TestCase):
    ROUTE = None  # set in setUp: the session's route

    def setUp(self):
        self.addCleanup(setattr, Adapter, "_start_mcp_discovery", Adapter._start_mcp_discovery)

        def stub_init(adapter, session_id, config):
            adapter._session = SimpleNamespace(session_id=session_id)
            adapter._adapter_config = config

        init_patcher = patch.object(Adapter, "__init__", stub_init)
        init_patcher.start()
        self.addCleanup(init_patcher.stop)
        self.calls = []
        self.steps = []
        harness_patcher = patch.object(HARNESS_MODULE, "execute_mistral_completion", self.harness)
        harness_patcher.start()
        self.addCleanup(harness_patcher.stop)

        class Agent(VibeAcpAgent):
            pass

        VNC.install(Agent)
        self.agent = Agent.__new__(Agent)
        self.agent.sessions = {"s1": SimpleNamespace(id="s1")}
        self.client = FakeClient()
        self.agent.client = self.client
        rev1 = ProviderCredentialSnapshot(token=TOKEN, headers={"Authorization": "Bearer " + TOKEN},
                                          revision="rev1")
        rev2 = ProviderCredentialSnapshot(token=TOKEN, headers={"Authorization": "Bearer " + TOKEN},
                                          revision="rev2")
        self.credentials = Credentials([rev1, rev2])
        self.route = LocalModelRoute(model="mistral-5-0-flash", temperature=0.7, thinking="high")
        self.use_route(self.route)

    def use_route(self, route):
        self.config = LocalRuntimeAdapterConfig(
            credentials=self.credentials, active_model=route, active_model_alias="offered-1",
            affinity_id=lambda: "s1", completion_metadata=lambda purpose, count: {},
            retry_max_elapsed_time_s=300.0)
        self.adapter = Adapter("s1", self.config)

    async def harness(self, messages, tools, config, credential, route, *, stream=True, metadata=None,
                      on_retry=None, on_delta=None, malformed=None):
        self.calls.append({"config": config, "route": route, "stream": stream})
        step = self.steps.pop(0)
        return await step(on_delta, on_retry)

    def step_returning(self, result):
        async def step(on_delta, on_retry):
            return result
        return step

    def step_raising(self, exc, deltas=()):
        async def step(on_delta, on_retry):
            for delta in deltas:
                await on_delta(delta)
            raise exc
        return step

    def step_retry_after_delta(self, exc):
        """A text delta, then the harness announces a retry of exc (Decision 5 ends the call there)."""
        async def step(on_delta, on_retry):
            await on_delta(ProviderStreamDelta(text="a"))
            try:
                raise exc
            except ProviderStreamError:
                await on_retry(object())
            raise AssertionError("the harness ran past an announced retry after a delta")
        return step

    def params(self, stream, **extra):
        return {"sessionId": "s1", "messages": [{"role": "user", "content": "hi"}], "stream": stream,
                "timeouts": TIMEOUTS, **extra}

    def call(self, params, steps):
        self.calls = []
        self.client.updates = []
        self.credentials.calls = 0
        self.credentials.rejections = []
        self.steps = list(steps)
        self.assertIs(VNC._timeout, asyncio.timeout)
        try:
            return asyncio.run(self.agent.ext_method("hermes/v1/complete", params))
        except RequestError as exc:
            return exc


class TemperatureTest(Base):
    def test_applied_on_a_copy(self):
        cases = [(stream, value) for stream in (True, False) for value in (0.2, 0, 1, 1.5, 0.0)]
        self.assertEqual(len(cases), 10)
        for stream, value in cases:
            with self.subTest(stream=stream, value=value):
                answer = self.call(self.params(stream, temperature=value), [self.step_returning(text_result("ok"))])
                self.assertEqual(answer["message"], {"content": "ok"})
                self.assertEqual(len(self.calls), 1)
                sent = self.calls[0]["route"]
                self.assertEqual(sent, dataclasses.replace(self.route, temperature=float(value)))
                self.assertIs(type(sent.temperature), float)
                self.assertIsNot(sent, self.route)
                self.assertIs(self.config.active_model, self.route)
                self.assertEqual(self.route.temperature, 0.7)
                self.assertIs(self.calls[0]["config"].active_model, self.route)

    def test_other_values_leave_the_route(self):
        values = [None, -0.1, 1.5000001, 2, 2.0, float("nan"), float("inf"), float("-inf"), True, False, "0.2",
                  10 ** 400, -(10 ** 400), [0.2], {"value": 0.2}]
        self.assertEqual(len(values), 15)
        for value in values:
            with self.subTest(value=repr(value)[:20]):
                answer = self.call(self.params(True, temperature=value), [self.step_returning(text_result("ok"))])
                self.assertEqual(answer["message"], {"content": "ok"})
                self.assertIs(self.calls[0]["route"], self.route)
        answer = self.call(self.params(True), [self.step_returning(text_result("ok"))])
        self.assertIs(self.calls[0]["route"], self.route)

    def test_replay_keeps_the_copy(self):
        answer = self.call(self.params(True, temperature=0.3),
                           [self.step_raising(sdk_401()), self.step_returning(text_result("done"))])
        self.assertEqual(answer["message"], {"content": "done"})
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[0]["route"].temperature, 0.3)
        self.assertEqual(self.calls[1]["route"], self.calls[0]["route"])
        self.assertEqual(self.credentials.rejections, [("rev1", "http_unauthorized")])

    def test_model_that_picks_its_own_sampling_sends_none(self):
        own = LocalModelRoute(model="mistral-large-4-0", temperature=1.0, thinking="high", picks_own_sampling=True)
        self.use_route(own)
        self.call(self.params(True, temperature=0.2), [self.step_returning(text_result("ok"))])
        self.assertEqual(self.calls[0]["route"].temperature, 0.2)
        self.assertEqual(HARNESS_MODULE._sampling(self.calls[0]["route"]), {})
        self.assertEqual(HARNESS_MODULE._sampling(self.route), {"temperature": 0.7})
        self.assertEqual(HARNESS_MODULE._sampling(dataclasses.replace(self.route, temperature=0.2)),
                         {"temperature": 0.2})

    def test_route_that_is_not_the_runtime_route(self):
        @dataclasses.dataclass(frozen=True)
        class NoTemperatureField:
            model: str = "m"
            thinking: str = "high"
            temperature: float = dataclasses.field(default=1.0, init=False)

        cases = [SimpleNamespace(model="m", temperature=1.0, thinking="high"), NoTemperatureField()]
        self.assertEqual(len(cases), 2)
        for route in cases:
            with self.subTest(route=repr(route)[:30]):
                self.use_route(route)
                answer = self.call(self.params(True, temperature=0.2), [self.step_returning(text_result("ok"))])
                self.assertIs(type(answer), InvalidRequestError)
                self.assertEqual(str(answer), "Hermes native completion requires Vibe's unified session runtime")
                self.assertEqual(self.calls, [])


    def test_route_refuses_the_copy(self):
        @dataclasses.dataclass(frozen=True)
        class RefusesCopies:
            model: str = "m"
            temperature: float = 1.0
            thinking: str = "high"
            request_thinking: str = None
            error: type = TypeError

            def __post_init__(self):
                if self.temperature != 1.0 or self.request_thinking is not None:
                    raise self.error("no copy")

        extras = ({"temperature": 0.2}, {"reasoning": "low"}, {"temperature": 0.2, "reasoning": "low"})
        cases = [(error, extra) for error in (TypeError, AttributeError) for extra in extras]
        self.assertEqual(len(cases), 6)
        for error, extra in cases:
            with self.subTest(error=error.__name__, extra=extra):
                self.use_route(RefusesCopies(error=error))
                answer = self.call(self.params(True, **extra), [self.step_returning(text_result("ok"))])
                self.assertIs(type(answer), InvalidRequestError)
                self.assertEqual(str(answer), "Hermes native completion requires Vibe's unified session runtime")
                self.assertIsNone(answer.__cause__)
                self.assertTrue(answer.__suppress_context__)
                self.assertEqual(self.calls, [])

class StreamErrorTest(Base):
    BODY = json.dumps({"error": {"message": "Rate limit", "type": "rate_limited", "code": 1300,
                                 "raw_status_code": 429}})

    def expected(self, status, message="Rate limit", kind="rate_limited", code="1300"):
        return {"details": "Mistral API error",
                "backend": {"status": status, "message": message, "type": kind, "code": code}}

    def assert_backend(self, answer, error, data):
        self.assertIs(type(answer), RequestError)
        self.assertEqual(answer.code, -32603)
        self.assertEqual(answer.data, data)
        self.assertIs(answer.__cause__, error)
        self.assertNotIn("KEYMARK", json.dumps(answer.to_error_obj()))

    def test_status_reaches_hermes_on_every_path(self):
        statuses = (400, 422, 429, 500, 502, 503, 504, 100, 599)
        paths = ("before any delta", "after a text delta", "retry announced after a delta", "non-streamed")
        cases = [(status, path) for status in statuses for path in paths]
        self.assertEqual(len(cases), 36)
        for status, path in cases:
            with self.subTest(status=status, path=path):
                error = ProviderStreamError("KEYMARK-stream-message", status, body=self.BODY)
                if path == "before any delta":
                    steps, stream = [self.step_raising(error)], True
                elif path == "after a text delta":
                    steps, stream = [self.step_raising(error, [ProviderStreamDelta(text="a")])], True
                elif path == "retry announced after a delta":
                    steps, stream = [self.step_retry_after_delta(error)], True
                else:
                    steps, stream = [self.step_raising(error)], False
                answer = self.call(self.params(stream), steps)
                self.assert_backend(answer, error, self.expected(status))
                self.assertEqual(len(self.calls), 1)

    def test_bodies(self):
        long = "m" * 300
        cases = [
            (None, self.expected(502, None, None, None)),
            ("not json", self.expected(502, None, None, None)),
            ("[1]", self.expected(502, None, None, None)),
            (json.dumps({"error": {"message": long, "type": "t", "code": "c"}}), self.expected(502, "m" * 200, "t", "c")),
            (json.dumps({"error": "plain"}), self.expected(502, None, None, None)),
            (json.dumps({"message": "top", "type": "tt", "code": 7}), self.expected(502, "top", "tt", "7")),
        ]
        self.assertEqual(len(cases), 6)
        for body, data in cases:
            with self.subTest(body=repr(body)[:30]):
                error = ProviderStreamError("KEYMARK-stream-message", 502, body=body)
                self.assert_backend(self.call(self.params(True), [self.step_raising(error)]), error, data)

    def test_without_a_usable_status_stays_generic(self):
        statuses = (None, 0, 99, 600, 1000, True, "429", 429.0)
        self.assertEqual(len(statuses), 8)
        for status in statuses:
            with self.subTest(status=repr(status)):
                error = ProviderStreamError("KEYMARK-stream-message", status, body=self.BODY)
                answer = self.call(self.params(True), [self.step_raising(error)])
                self.assertIs(type(answer), RequestError)
                self.assertEqual(answer.code, -32603)
                self.assertEqual(answer.data, {"details": "Hermes native completion failed (ProviderStreamError)"})
                self.assertIs(answer.__cause__, error)

    def test_401_inside_a_stream_is_not_replayed(self):
        cases = [(True, ()), (True, (ProviderStreamDelta(text="a"),)), (False, ())]
        self.assertEqual(len(cases), 3)
        for stream, deltas in cases:
            with self.subTest(stream=stream, deltas=len(deltas)):
                error = ProviderStreamError("KEYMARK-stream-message", 401, body=self.BODY)
                answer = self.call(self.params(stream), [self.step_raising(error, deltas),
                                                         self.step_returning(text_result("replayed"))])
                self.assert_backend(answer, error, self.expected(401))
                self.assertEqual(len(self.calls), 1)
                self.assertEqual(self.credentials.rejections, [])
                self.assertEqual(self.credentials.calls, 1)

    def test_stream_failure_reads_its_class_only(self):
        self.assertIsNone(VNC.stream_failure(RuntimeError("x"), ProviderStreamError))
        self.assertIsNone(VNC.stream_failure(ProviderStreamError("x", 429), None))
        self.assertEqual(VNC.stream_failure(ProviderStreamError("KEYMARK", 429, body=self.BODY), ProviderStreamError),
                         self.expected(429)["backend"])


    def test_message_never_comes_from_the_text(self):
        text = json.dumps({"error": {"message": "KEYMARK-text", "type": "t", "code": "c"}})
        bodies = (None, "", "not json")
        self.assertEqual(len(bodies), 3)
        for body in bodies:
            with self.subTest(body=repr(body)):
                error = ProviderStreamError(text, 502, body=body)
                answer = self.call(self.params(True), [self.step_raising(error)])
                self.assert_backend(answer, error, self.expected(502, None, None, None))
        self.assertEqual(VNC.stream_failure(ProviderStreamError(text, 429), ProviderStreamError),
                         self.expected(429, None, None, None)["backend"])

class ReasoningTest(Base):
    WORDS = {"none": "lowest", "minimal": "low", "low": "low", "medium": "medium", "high": "high",
             "xhigh": "xhigh", "max": "max"}

    def test_words_on_a_copy(self):
        cases = [(stream, word) for word in self.WORDS for stream in (True, False)]
        self.assertEqual(len(self.WORDS), 7)
        self.assertEqual(len(cases), 14)
        for stream, word in cases:
            with self.subTest(stream=stream, word=word):
                answer = self.call(self.params(stream, reasoning=word), [self.step_returning(text_result("ok"))])
                self.assertEqual(answer["message"], {"content": "ok"})
                self.assertEqual(len(self.calls), 1)
                sent = self.calls[0]["route"]
                self.assertEqual(sent, dataclasses.replace(self.route, request_thinking=self.WORDS[word]))
                self.assertIsNot(sent, self.route)
                self.assertIs(self.config.active_model, self.route)
                self.assertIsNone(self.route.request_thinking)
                self.assertIs(self.calls[0]["config"].active_model, self.route)

    def test_temperature_and_reasoning_in_one_copy(self):
        answer = self.call(self.params(True, temperature=0.2, reasoning="medium"),
                           [self.step_returning(text_result("ok"))])
        self.assertEqual(answer["message"], {"content": "ok"})
        self.assertEqual(self.calls[0]["route"],
                         dataclasses.replace(self.route, temperature=0.2, request_thinking="medium"))
        answer = self.call(self.params(True, temperature=1.8, reasoning="max"),
                           [self.step_returning(text_result("ok"))])
        self.assertEqual(self.calls[0]["route"], dataclasses.replace(self.route, request_thinking="max"))
        answer = self.call(self.params(True, temperature=0.4, reasoning="ultra"),
                           [self.step_returning(text_result("ok"))])
        self.assertEqual(self.calls[0]["route"], dataclasses.replace(self.route, temperature=0.4))
        self.assertEqual(self.route.temperature, 0.7)
        self.assertIsNone(self.route.request_thinking)

    def test_other_values_leave_the_route(self):
        values = ["off", "ultra", "hgih", "", None, 1, True, ["low"], "LOW", " low", "lowest", {"low": 1}]
        self.assertEqual(len(values), 12)
        for value in values:
            with self.subTest(value=repr(value)):
                answer = self.call(self.params(True, reasoning=value), [self.step_returning(text_result("ok"))])
                self.assertEqual(answer["message"], {"content": "ok"})
                self.assertIs(self.calls[0]["route"], self.route)

    def test_replay_keeps_the_copy(self):
        answer = self.call(self.params(True, temperature=0.3, reasoning="low"),
                           [self.step_raising(sdk_401()), self.step_returning(text_result("done"))])
        self.assertEqual(answer["message"], {"content": "done"})
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[0]["route"],
                         dataclasses.replace(self.route, temperature=0.3, request_thinking="low"))
        self.assertEqual(self.calls[1]["route"], self.calls[0]["route"])
        self.assertEqual(self.credentials.rejections, [("rev1", "http_unauthorized")])

    def test_route_that_is_not_the_runtime_route(self):
        @dataclasses.dataclass(frozen=True)
        class NoThinkingField:
            model: str = "m"
            temperature: float = 1.0
            thinking: str = "high"
            request_thinking: str = dataclasses.field(default=None, init=False)

        @dataclasses.dataclass(frozen=True)
        class WithoutThinking:
            model: str = "m"
            temperature: float = 1.0
            thinking: str = "high"

        cases = [(SimpleNamespace(model="m", temperature=1.0, thinking="high", request_thinking=None), {}),
                 (NoThinkingField(), {}), (WithoutThinking(), {}), (WithoutThinking(), {"temperature": 0.2})]
        self.assertEqual(len(cases), 4)
        for route, extra in cases:
            with self.subTest(route=type(route).__name__, extra=extra):
                self.use_route(route)
                answer = self.call(self.params(True, reasoning="low", **extra),
                                   [self.step_returning(text_result("ok"))])
                self.assertIs(type(answer), InvalidRequestError)
                self.assertEqual(str(answer), "Hermes native completion requires Vibe's unified session runtime")
                self.assertEqual(self.calls, [])
        self.use_route(WithoutThinking())
        answer = self.call(self.params(True, temperature=0.2), [self.step_returning(text_result("ok"))])
        self.assertEqual(answer["message"], {"content": "ok"})
        self.assertEqual(self.calls[0]["route"], WithoutThinking(temperature=0.2))

    def test_wheel_fits_each_word_to_the_model(self):
        support = importlib.import_module("mistralai_vibe_local_harness.vibe.completion_profile.types")
        mistral = support.WireFormat.MISTRAL
        flash = support.ReasoningSupport(levels=("low", "high", "max"), can_turn_off=False)
        large = support.ReasoningSupport(levels=("low", "medium", "high"), can_turn_off=False)
        medium = support.ReasoningSupport(levels=("high",), can_turn_off=True)
        expected = {
            "none": ("low", "low", "off"), "minimal": ("low", "low", "high"), "low": ("low", "low", "high"),
            "medium": ("low", "medium", "high"), "high": ("high", "high", "high"),
            "xhigh": ("high", "high", "high"), "max": ("max", "high", "high"),
        }
        self.assertEqual(sorted(expected), sorted(self.WORDS))
        for word, levels in expected.items():
            for model_support, level in zip((flash, large, medium), levels):
                with self.subTest(word=word, levels=model_support.levels):
                    route = LocalModelRoute(model="m", thinking="high", reasoning=model_support,
                                            request_thinking=self.WORDS[word])
                    self.assertEqual(route.reasoning_setting(mistral), level)


if __name__ == "__main__":
    unittest.main()
