"""r11 decision 5 (Codex pass 4): after a delta of any kind, a failure is not replayed (brief N10)."""
import asyncio
import importlib
import os
import shutil
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

KEY = "KEYMARK-not-a-real-provider-key"
TOKEN = "KEYMARK-snapshot-token"
HEADER_MARK = "KEYMARK-header-workspace"
NETWORK = {"status": None, "message": "Network error", "type": None, "code": None}
SERVER_BODY = {"object": "error", "message": "Internal failure", "type": "server_error", "code": "5000"}
SERVER_BACKEND = {"status": 500, "message": "Internal failure", "type": "server_error", "code": "5000"}
RATE_BODY = {"object": "error", "message": "Requests rate limit exceeded", "type": "rate_limited", "code": "1300"}
RATE_BACKEND = {"status": 429, "message": "Requests rate limit exceeded", "type": "rate_limited", "code": "1300"}
NETWORK_ANSWER = {"details": "Network error", "backend": NETWORK}
SERVER_ANSWER = {"details": "Mistral API error", "backend": SERVER_BACKEND}
RATE_ANSWER = {"details": "Mistral API error", "backend": RATE_BACKEND}
THINKING = "inference in progress"
# The extension's real watchdog: a short idle window after a delta, a first-token window whose N10 retry bound
# (window - 10 s) is 20 s here, far longer than the idle window.
WATCHED = {"firstToken": 30, "idle": 2, "total": 120}
# Before any delta: the N10 bound is 12 - 10 = 2 s; the 1 s idle window must not apply yet.
EARLY = {"firstToken": 12, "idle": 1, "total": 120}


def setUpModule():
    global VNC, VibeAcpAgent, ACP, AgentMessageChunk, AgentThoughtChunk
    global Adapter, HARNESS_MODULE, HARNESS_VIBE, ProviderStreamDelta
    global RUNTIME_CONFIG, CREDENTIALS, PROTOCOL, LocalRuntimeAdapterConfig, LocalModelRoute
    global ProviderCredentialSnapshot, RETRY, httpx2, SDKError, live_stream
    home = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, home, True)
    os.environ["VIBE_HOME"] = home
    os.environ["VIBE_TEST_DISABLE_KEYRING"] = "1"
    VNC = importlib.import_module("vibe_native_completion")
    VibeAcpAgent = importlib.import_module("vibe.acp.agent").VibeAcpAgent
    ACP = importlib.import_module("acp")
    schema = importlib.import_module("acp.schema")
    AgentMessageChunk = schema.AgentMessageChunk
    AgentThoughtChunk = schema.AgentThoughtChunk
    Adapter = importlib.import_module(
        "vibe.app_server._unified_harness_backend_adapter").UnifiedHarnessBackendAdapter
    HARNESS_MODULE = importlib.import_module("mistralai_vibe_local_harness.vibe.adapters.mistral")
    HARNESS_VIBE = importlib.import_module("mistralai_vibe_local_harness.vibe")
    ProviderStreamDelta = HARNESS_VIBE.ProviderStreamDelta
    RUNTIME_CONFIG = importlib.import_module("mistralai_vibe_local_harness.vibe._runtime_config")
    CREDENTIALS = importlib.import_module("mistralai_vibe_local_harness.vibe._credentials")
    PROTOCOL = importlib.import_module("mistralai_vibe_local_harness.protocol")
    LocalRuntimeAdapterConfig = RUNTIME_CONFIG.LocalRuntimeAdapterConfig
    LocalModelRoute = getattr(RUNTIME_CONFIG, "LocalModelRoute", None)
    if LocalModelRoute is None:
        # The route class may be re-exported by the harness package instead of the config module.
        LocalModelRoute = HARNESS_VIBE.LocalModelRoute
    ProviderCredentialSnapshot = CREDENTIALS.ProviderCredentialSnapshot
    RETRY = importlib.import_module("mistralai_vibe_local_harness.vibe.adapters._retry")
    httpx2 = importlib.import_module("httpx2")
    SDKError = importlib.import_module("mistralai.client.errors").SDKError
    live_stream = importlib.import_module("live_stream")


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


def stub_init(self, session_id, config):
    """Stands for UnifiedHarnessBackendAdapter.__init__: sets only what the extension reads."""
    self._session = SimpleNamespace(session_id=session_id)
    self._adapter_config = config


def text_result(text):
    """A harness answer: one text part, finish stop, usage 5/2/7 with 1 cached input token."""
    return PROTOCOL.RustCompletionResult(
        parts=[PROTOCOL.RustTextContentBlock(text=text)],
        finish_reason="stop",
        usage=PROTOCOL.RustTokenUsage(input_tokens=5, output_tokens=2, total_tokens=7,
                                      cached_input_tokens=1))


class CredentialsStub:
    """config.credentials: resolve() hands out the next item (the last one repeated); reject() records."""

    def __init__(self, items):
        self.items = list(items)
        self.position = 0
        self.calls = 0
        self.rejections = []

    async def resolve(self):
        self.calls += 1
        item = self.items[min(self.position, len(self.items) - 1)]
        self.position += 1
        return item

    async def reject(self, *, observed_revision, reason):
        self.rejections.append({"observed_revision": observed_revision, "reason": reason})


class FakeClient:
    """Stands for the ACP client: records every session_update notification."""

    def __init__(self):
        self.updates = []

    async def session_update(self, **kwargs):
        self.updates.append(kwargs)


class VibeDeltaRetryTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, Adapter, "_start_mcp_discovery", Adapter._start_mcp_discovery)
        self.calls = []
        self.attempts = []
        self.notices = []
        self.plans = []
        init_patcher = patch.object(Adapter, "__init__", stub_init)
        init_patcher.start()
        self.addCleanup(init_patcher.stop)
        # Started before install so the import inside install() sees the stand-in.
        completion_patcher = patch.object(HARNESS_MODULE, "execute_mistral_completion", self.harness)
        completion_patcher.start()
        self.addCleanup(completion_patcher.stop)
        jitter_patcher = patch.object(RETRY.random, "uniform", return_value=0.0)
        jitter_patcher.start()
        self.addCleanup(jitter_patcher.stop)

        class Agent(VibeAcpAgent):
            pass

        VNC.install(Agent)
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
        self.credentials = CredentialsStub([snapshot])
        self.config = LocalRuntimeAdapterConfig(
            credentials=self.credentials,
            active_model=LocalModelRoute(model="wire-model-1"),
            active_model_alias="offered-1",
            affinity_id=lambda: "s1",
            completion_metadata=completion_metadata,
            retry_max_elapsed_time_s=300.0)
        self.adapter = Adapter("s1", self.config)

    async def harness(self, messages, tools, config, credential, route, *, stream=True, metadata=None,
                      on_retry=None, on_delta=None, malformed=None):
        """Stands for execute_mistral_completion with the wheel's own retry loop (mistral.py:141, 144, 271-277)."""
        self.calls.append({"stream": stream, "on_retry": on_retry, "on_delta": on_delta})

        async def observer(retry):
            self.notices.append(retry)
            if on_retry is not None:
                await on_retry(retry)

        notices = RETRY.RetryNotices(observer)

        async def attempt(provider_attempt):
            index = len(self.attempts)
            self.attempts.append(index)
            deltas, outcome = self.plans[index]
            # The response hook runs for every response; after an announced retry it clears the notice.
            await notices.clear_on_success(httpx2.Response(200))
            if on_delta is not None:
                for delta in deltas:
                    await on_delta(delta)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        return await RETRY.call_with_retries(attempt, max_elapsed_time_s=config.retry_max_elapsed_time_s,
                                             max_time_with_sleep_s=config.retry_max_time_with_sleep_s,
                                             notices=notices)

    def drop(self):
        request = httpx2.Request("POST", "http://127.0.0.1/v1/chat/completions")
        return httpx2.RemoteProtocolError("peer closed connection", request=request)

    def server_error(self):
        request = httpx2.Request("POST", "http://127.0.0.1/v1/chat/completions")
        return SDKError("API error occurred", httpx2.Response(500, json=SERVER_BODY, request=request))

    def rate_limited(self):
        request = httpx2.Request("POST", "http://127.0.0.1/v1/chat/completions")
        return SDKError("API error occurred", httpx2.Response(429, json=RATE_BODY, request=request))

    def thoughts(self):
        """The texts of the agent_thought_chunk updates sent so far."""
        return [kwargs["update"].content.text for kwargs in self.client.updates
                if type(kwargs["update"]) is AgentThoughtChunk]

    def reset(self, plans):
        self.calls = []
        self.attempts = []
        self.notices = []
        self.client.updates = []
        self.plans = plans

    def call_watched(self, timeouts):
        """One streamed call with the extension's REAL watchdog (vibe_native_completion._timeout is not replaced).

        Returns (the result, or the RequestError the call raised, and the seconds it took)."""
        self.assertIs(VNC._timeout, asyncio.timeout)
        params = {"sessionId": "s1", "messages": [{"role": "user", "content": "hi"}], "stream": True,
                  "timeouts": timeouts}
        started = time.monotonic()
        try:
            outcome = asyncio.run(self.agent.ext_method("hermes/v1/complete", params))
        except ACP.RequestError as exc:
            outcome = exc
        return outcome, time.monotonic() - started

    def call(self, stream):
        """One hermes/v1/complete call on session s1; the watchdog never expires."""
        with patch.object(VNC, "_timeout", no_timeout):
            return asyncio.run(self.agent.ext_method("hermes/v1/complete", {
                "sessionId": "s1", "messages": [{"role": "user", "content": "hi"}], "stream": stream}))

    def texts(self):
        """The texts of the agent_message_chunk updates sent so far."""
        return [kwargs["update"].content.text for kwargs in self.client.updates
                if type(kwargs["update"]) is AgentMessageChunk]

    def hermes_reads(self, outcome):
        """What Hermes' LiveStream yields for the chunks sent and the call's outcome (a result dict or an exception)."""
        texts = self.texts()

        def produce(stream):
            for text in texts:
                stream.text(text)
            if isinstance(outcome, Exception):
                raise outcome
            final = SimpleNamespace(content=outcome["message"].get("content"))
            return [SimpleNamespace(model="m", usage=None, choices=[SimpleNamespace(
                index=0, delta=final, finish_reason="stop")])]

        items = []
        stream = live_stream.LiveStream(produce, "m", structured=True)
        try:
            for item in stream:
                items.append(item.choices[0].delta.content)
        except Exception as exc:
            return items, exc
        return items, None

    def test_reasoning_or_tool_call_then_failure_is_not_replayed(self):
        """Part A: after a reasoning or tool-call delta, the failure that caused the retry is the answer (no watchdog)."""
        kinds = [
            ("reasoning", [ProviderStreamDelta(reasoning="thinking")], ["thinking"]),
            ("tool call", [ProviderStreamDelta(tool_call=True)], [THINKING]),
            ("reasoning and tool call in one delta", [ProviderStreamDelta(reasoning="thinking", tool_call=True)],
             ["thinking", THINKING]),
        ]
        failures = [("drop", self.drop, NETWORK_ANSWER), ("server error", self.server_error, SERVER_ANSWER)]
        self.assertEqual(len(kinds) * len(failures), 6)
        for kind, deltas, thoughts in kinds:
            for name, failure, expected in failures:
                with self.subTest(case=f"{name} after {kind}"):
                    self.reset([
                        (deltas, failure()),
                        ([ProviderStreamDelta(text="O"), ProviderStreamDelta(text="K")], text_result("OK")),
                    ])
                    with self.assertRaises(ACP.RequestError) as ctx:
                        self.call(True)
                    self.assertIs(type(ctx.exception), ACP.RequestError)
                    self.assertEqual(ctx.exception.code, -32603)
                    self.assertEqual(ctx.exception.data, expected)
                    self.assertEqual(self.attempts, [0])
                    self.assertEqual(self.texts(), [])
                    self.assertEqual(self.thoughts(), thoughts)
                    self.assertEqual(len(self.notices), 1)
                    self.assertIsNotNone(self.notices[0])
                    self.assertIsNotNone(self.calls[0]["on_retry"])
                    items, error = self.hermes_reads(ctx.exception)
                    self.assertEqual(items, [])
                    self.assertIs(error, ctx.exception)

    def test_replay_after_401_stops_after_reasoning(self):
        """Part B: the 401 replay's own retries stop after a reasoning delta too."""
        rev2 = ProviderCredentialSnapshot(
            token=TOKEN,
            headers={"Authorization": "Bearer " + TOKEN, "x-external-workspace-id": HEADER_MARK},
            revision="rev2")
        self.credentials.items = [self.credentials.items[0], rev2]
        request = httpx2.Request("POST", "http://127.0.0.1/v1/chat/completions")
        unauthorized = SDKError("API error occurred", httpx2.Response(
            401, json={"object": "error", "message": "Unauthorized", "type": "invalid_api_key", "code": "1001"},
            request=request))
        self.reset([
            ([], unauthorized),
            ([ProviderStreamDelta(reasoning="thinking")], self.drop()),
            ([ProviderStreamDelta(text="O"), ProviderStreamDelta(text="K")], text_result("OK")),
        ])
        with self.assertRaises(ACP.RequestError) as ctx:
            self.call(True)
        self.assertIs(type(ctx.exception), ACP.RequestError)
        self.assertEqual(ctx.exception.code, -32603)
        self.assertEqual(ctx.exception.data, NETWORK_ANSWER)
        self.assertEqual(len(self.calls), 2)
        self.assertIsNotNone(self.calls[1]["on_retry"])
        self.assertEqual(self.attempts, [0, 1])
        self.assertEqual(self.texts(), [])
        self.assertEqual(self.thoughts(), ["thinking"])
        self.assertEqual(self.credentials.rejections,
                         [{"observed_revision": "rev1", "reason": "http_unauthorized"}])

    def test_idle_window_never_hides_the_backend_failure(self):
        """Part C (Codex pass 4): with the real watchdog, a failure after a reasoning or tool-call delta, followed by
        persistent 429 or 5xx answers, reaches Hermes as N7's answer to that failure, at once: never an idle timeout."""
        kinds = [
            ("reasoning", [ProviderStreamDelta(reasoning="thinking")]),
            ("tool call", [ProviderStreamDelta(tool_call=True)]),
        ]
        failures = [
            ("drop, then persistent 429", self.drop, self.rate_limited, NETWORK_ANSWER),
            ("drop, then persistent 500", self.drop, self.server_error, NETWORK_ANSWER),
            ("429, then persistent 429", self.rate_limited, self.rate_limited, RATE_ANSWER),
            ("500, then persistent 500", self.server_error, self.server_error, SERVER_ANSWER),
        ]
        self.assertEqual(len(kinds) * len(failures), 8)
        for kind, deltas in kinds:
            for name, first, later, expected in failures:
                with self.subTest(case=f"{kind}, {name}"):
                    self.reset([(deltas, first())] + [([], later()) for _ in range(20)])
                    outcome, seconds = self.call_watched(WATCHED)
                    self.assertIs(type(outcome), ACP.RequestError)
                    self.assertEqual(outcome.code, -32603)
                    self.assertEqual(outcome.data, expected)
                    self.assertNotIn("timeout", outcome.data)
                    self.assertEqual(self.attempts, [0])
                    self.assertLess(seconds, WATCHED["idle"])

    def test_before_any_delta_retries_stay_within_the_bound(self):
        """Part D: with the real watchdog and before any delta, the harness's retries go on within the N10 bound
        (12 - 10 = 2 s: attempts at 0, 0.5 and 1.25 s, then the next wait would pass the bound) and the last failure
        is the answer; the 1 s idle window does not apply before a delta."""
        failures = [
            ("drop, then persistent 429", self.rate_limited, RATE_ANSWER),
            ("drop, then persistent 500", self.server_error, SERVER_ANSWER),
        ]
        self.assertEqual(len(failures), 2)
        for name, later, expected in failures:
            with self.subTest(case=name):
                self.reset([([], self.drop())] + [([], later()) for _ in range(20)])
                outcome, seconds = self.call_watched(EARLY)
                self.assertIs(type(outcome), ACP.RequestError)
                self.assertEqual(outcome.code, -32603)
                self.assertEqual(outcome.data, expected)
                self.assertEqual(self.attempts, [0, 1, 2])
                self.assertEqual(len([notice for notice in self.notices if notice is not None]), 2)
                self.assertIsNotNone(self.calls[0]["on_retry"])
                self.assertGreaterEqual(seconds, 1.2)
                self.assertLess(seconds, EARLY["firstToken"])
                self.assertEqual(self.client.updates, [])


if __name__ == "__main__":
    unittest.main()
